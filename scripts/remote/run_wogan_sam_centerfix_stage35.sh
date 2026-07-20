#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
ROLE=${1:-2gallery}
METHOD_SET=${METHOD_SET:-all}  # all, sam, ra
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_sam_centerfix_stage35_${ROLE}_${METHOD_SET}}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
RAW_MASK_ROOT=${RAW_MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b}
MASK_ROOT=${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
SEEDS_STR=${SEEDS:-"1234 2027 777"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

configure_protocol() {
  if [ "$ROLE" = "selfremoval" ] || [ "$ROLE" = "self" ]; then
    PROTOCOL=selfremoval
    TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
    TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
    EVAL_KIND=selfremoval
  else
    PROTOCOL=2gallery
    TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
    TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
    EVAL_KIND=normal
  fi
}

build_manifest_if_needed() {
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    echo "===== SKIP $PROTOCOL manifest existing ====="
    return 0
  fi
  cd "$REPO" || return 1
  if [ "$PROTOCOL" = "selfremoval" ]; then
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21
  else
    python scripts/build_wogan_open_set_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 \
      --gallery-shots 2 \
      --derange-gallery
  fi
}

ensure_centerfix_masks() {
  local MANIFEST=$MASK_ROOT/mask_manifest.json
  if [ -f "$MANIFEST" ]; then
    cd "$REPO" || return 1
    MASK_MANIFEST="$MANIFEST" python - <<'PY'
import json
import os
from pathlib import Path

p = Path(os.environ["MASK_MANIFEST"])
try:
    d = json.loads(p.read_text(encoding="utf-8"))
    ok = d.get("foreground_convention") == "white_is_fruit_foreground" and int(d.get("count", 0)) > 0
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
    if [ $? -eq 0 ]; then
      echo "===== SKIP centerfix SAM masks existing $MANIFEST ====="
      return 0
    fi
  fi
  cd "$REPO" || return 1
  echo "===== GENERATE CENTERFIX SAM MASKS START $(date '+%F %T') ====="
  python scripts/fix_wogan_sam_mask_polarity.py \
    --src-dir "$RAW_MASK_ROOT" \
    --dst-dir "$MASK_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --force \
    2>&1 | tee -a "$BASE_OUT/centerfix_mask_generation.log"
  local status=${PIPESTATUS[0]}
  echo "===== GENERATE CENTERFIX SAM MASKS END status=$status $(date '+%F %T') ====="
  return "$status"
}

common_train_opts=()
set_common_train_opts() {
  local SEED="$1"
  common_train_opts=(
    DATASETS.NAMES apple_manifest_reid
    DATASETS.ROOT_DIR "$REPO/data"
    DATASETS.SPLIT_FILE "$TRAIN_MANIFEST"
    DATASETS.EVAL_SPLIT normal
    MODEL.PRETRAIN_PATH "$PRETRAIN"
    MODEL.DEVICE_ID "'0'"
    SOLVER.SEED "$SEED"
    SOLVER.MAX_EPOCHS "$MAX_EPOCHS"
    SOLVER.BASE_LR 0.002
    SOLVER.IMS_PER_BATCH "$TRAIN_BATCH"
    DATALOADER.NUM_INSTANCE 4
    DATALOADER.NUM_WORKERS 4
    SOLVER.LOG_PERIOD 50
    SOLVER.EVAL_PERIOD 5
    SOLVER.CHECKPOINT_PERIOD 5
    TEST.IMS_PER_BATCH "$EVAL_BATCH"
  )
}

hf_base_opts=(
  MODEL.HF_BRANCH True
  MODEL.HF_MASK_BRANCH True
  MODEL.HF_ATTENTION_MASK_BRANCH False
  MODEL.HF_MASK_STRATEGY frequency
  MODEL.HF_MASK_RATIO 0.50
  MODEL.HF_MASK_GRID "[21, 21]"
  MODEL.HF_ID_WEIGHT 0.05
  MODEL.HF_TRIPLET_WEIGHT 0.05
  MODEL.HF_EXTRA_WEIGHT 0.05
  MODEL.HF_CONSISTENCY_WEIGHT 0.03
  MODEL.HF_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_IDENTITY_RELIABILITY_MODE off
  MODEL.HF_RELIABILITY_PERSISTENCE_MODE off
)

object_opts=(
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_OBJECT_INNER_ERODE 1
)

train_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  shift 2
  local OUT="$BASE_OUT/${NAME}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN STAGE35 $NAME seed=$SEED protocol=$PROTOCOL START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local status=${PIPESTATUS[0]}
  echo "===== TRAIN STAGE35 $NAME seed=$SEED protocol=$PROTOCOL END status=$status $(date '+%F %T') ====="
  return "$status"
}

eval_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  local OUT_JSON="$BASE_OUT/${NAME}__seed${SEED}_${PROTOCOL}_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $NAME seed=$SEED existing ====="
    return 0
  fi
  local WEIGHT="$BASE_OUT/${NAME}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT =====" >&2
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL STAGE35 $NAME seed=$SEED protocol=$PROTOCOL START $(date '+%F %T') ====="
  if [ "$EVAL_KIND" = "selfremoval" ]; then
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
      --manifest "$TEST_MANIFEST" \
      --split normal \
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size "$EVAL_BATCH" \
      --device-id 0 \
      --out "$OUT_JSON" \
      DATASETS.NAMES apple_manifest_reid \
      DATASETS.ROOT_DIR "$REPO/data" \
      DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
      DATASETS.EVAL_SPLIT normal \
      MODEL.DEVICE_ID "'0'" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      2>&1 | tee -a "${OUT_JSON%.json}.log"
  else
    python scripts/eval_transformer_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
      --manifest "$TEST_MANIFEST" \
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size "$EVAL_BATCH" \
      --device-id 0 \
      --out "$OUT_JSON" \
      DATASETS.NAMES apple_manifest_reid \
      DATASETS.ROOT_DIR "$REPO/data" \
      DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
      DATASETS.EVAL_SPLIT normal \
      MODEL.DEVICE_ID "'0'" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      2>&1 | tee -a "${OUT_JSON%.json}.log"
  fi
  local status=${PIPESTATUS[0]}
  echo "===== EVAL STAGE35 $NAME seed=$SEED protocol=$PROTOCOL END status=$status $(date '+%F %T') ====="
  return "$status"
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_PROTOCOL="$PROTOCOL" SUMMARY_SEEDS="$SEEDS_STR" SUMMARY_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
protocol = os.environ["SUMMARY_PROTOCOL"]
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
epoch = os.environ["SUMMARY_EPOCH"]
methods = [
    ("SAM + old reliability", "sam_old_reliability"),
    ("SAM + region-aware reliability", "sam_region_aware"),
    ("RA-v1 outside penalty", "ra_v1_outside_penalty"),
    ("RA-v2 inner+0.5edge", "ra_v2_inner_edge05"),
    ("RA-v3 inner+0.7edge+0.5outside", "ra_v3_inner_edge07_outside05"),
]
rows = []
for label, key in methods:
    for seed in seeds:
        path = base / f"{key}__seed{seed}_{protocol}_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("results", {}).get("normal") or payload.get("metrics", {})
            row.update({
                "mAP": float(metrics["mAP"]) * 100.0,
                "rank1": float(metrics["rank1"]) * 100.0,
                "mINP": float(metrics["mINP"]) * 100.0,
                "rank5": float(metrics.get("rank5", 0.0)) * 100.0,
                "rank10": float(metrics.get("rank10", 0.0)) * 100.0,
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "source", "missing"]
seed_path = base / f"wogan_stage35_{protocol}_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["key"])].append(row)

def mean(values):
    values = list(values)
    return sum(values) / len(values)

def std(values):
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5

summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / f"wogan_stage35_{protocol}_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for label, key in methods:
        items = groups.get((label, key), [])
        if not items:
            continue
        out = {
            "method": label,
            "key": key,
            "n": len(items),
            "seeds": ",".join(str(item["seed"]) for item in items),
            "mAP_mean": mean(item["mAP"] for item in items),
            "mAP_std": std(item["mAP"] for item in items),
            "rank1_mean": mean(item["rank1"] for item in items),
            "rank1_std": std(item["rank1"] for item in items),
            "mINP_mean": mean(item["mINP"] for item in items),
            "mINP_std": std(item["mINP"] for item in items),
        }
        f.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

run_variant() {
  local SEED="$1"
  local NAME="$2"
  shift 2
  train_variant_if_needed "$SEED" "$NAME" "$@" || return 1
  eval_variant_if_needed "$SEED" "$NAME" || return 1
  write_summary || true
}

configure_protocol
echo "===== WOGAN STAGE35 SAM CENTERFIX role=$ROLE method_set=$METHOD_SET protocol=$PROTOCOL START $(date '+%F %T') ====="
ensure_centerfix_masks || exit 1
build_manifest_if_needed || exit 1
write_summary || true

for SEED in $SEEDS_STR; do
  echo "===== STAGE35 SEED=$SEED protocol=$PROTOCOL START $(date '+%F %T') ====="

  if [ "$METHOD_SET" = "all" ] || [ "$METHOD_SET" = "sam" ]; then
    run_variant "$SEED" sam_old_reliability \
      MODEL.HF_RELIABILITY_WEIGHTING True \
      MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
      MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
      MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_OBJECT_MASK_MODE old_reliability \
      MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
      MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00 \
      "${object_opts[@]}" || exit 1

    run_variant "$SEED" sam_region_aware \
      MODEL.HF_RELIABILITY_WEIGHTING True \
      MODEL.HF_RELIABILITY_SCORE_MODE object_region_aware \
      MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
      MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_OBJECT_MASK_MODE region_aware \
      MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
      MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00 \
      "${object_opts[@]}" || exit 1
  fi

  if [ "$METHOD_SET" = "all" ] || [ "$METHOD_SET" = "ra" ]; then
    run_variant "$SEED" ra_v1_outside_penalty \
      MODEL.HF_RELIABILITY_WEIGHTING True \
      MODEL.HF_RELIABILITY_SCORE_MODE object_outside_only \
      MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
      MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_OBJECT_MASK_MODE region_aware \
      MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
      MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00 \
      "${object_opts[@]}" || exit 1

    run_variant "$SEED" ra_v2_inner_edge05 \
      MODEL.HF_RELIABILITY_WEIGHTING True \
      MODEL.HF_RELIABILITY_SCORE_MODE object_region_aware \
      MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
      MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_OBJECT_MASK_MODE region_aware \
      MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
      MODEL.HF_OBJECT_OUTSIDE_PENALTY 0.00 \
      "${object_opts[@]}" || exit 1

    run_variant "$SEED" ra_v3_inner_edge07_outside05 \
      MODEL.HF_RELIABILITY_WEIGHTING True \
      MODEL.HF_RELIABILITY_SCORE_MODE object_region_aware \
      MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
      MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_OBJECT_MASK_MODE region_aware \
      MODEL.HF_OBJECT_EDGE_WEIGHT 0.70 \
      MODEL.HF_OBJECT_OUTSIDE_PENALTY 0.50 \
      "${object_opts[@]}" || exit 1
  fi

  echo "===== STAGE35 SEED=$SEED protocol=$PROTOCOL END $(date '+%F %T') ====="
done

write_summary || true
echo "===== WOGAN STAGE35 SAM CENTERFIX role=$ROLE method_set=$METHOD_SET protocol=$PROTOCOL END $(date '+%F %T') ====="

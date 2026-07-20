#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
ROLE=${ROLE:-2gallery} # 2gallery or selfremoval
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_boundary_stage41_ra_v1_dilated_${ROLE}}
SEEDS_STR=${SEEDS:-"2027 1234 777"}
RADII_STR=${RADII:-"3 5 7 10"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-12}
EVAL_BATCH=${EVAL_BATCH:-64}

PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT_BASE=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits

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

mkdir -p "$BASE_OUT"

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

ensure_dilated_masks() {
  local RADIUS="$1"
  local MASK_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix_dilate${RADIUS}
  if [ -f "$MASK_DIR/mask_manifest.json" ]; then
    echo "$MASK_DIR"
    return 0
  fi
  cd "$REPO" || return 1
  python3 scripts/create_dilated_sam_masks.py \
    --src-dir "$MASK_ROOT_BASE" \
    --dst-dir "$MASK_DIR" \
    --radius "$RADIUS" \
    --force \
    1>&2
  echo "$MASK_DIR"
}

train_one() {
  local SEED="$1"
  local RADIUS="$2"
  local MASK_DIR="$3"
  local NAME="ra_v1_dilate${RADIUS}_seed${SEED}"
  local OUT="$BASE_OUT/$NAME"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN stage41 RA-v1 dilate=$RADIUS seed=$SEED protocol=$PROTOCOL START $(date '+%F %T') ====="
  python3 train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_SCORE_MODE object_outside_only \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_OBJECT_MASK_MODE region_aware \
    MODEL.HF_OBJECT_MASK_DIR "$MASK_DIR" \
    MODEL.HF_OBJECT_MASK_MISSING_POLICY error \
    MODEL.HF_OBJECT_INNER_ERODE 1 \
    MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
    MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN stage41 RA-v1 dilate=$RADIUS seed=$SEED protocol=$PROTOCOL END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_one() {
  local SEED="$1"
  local RADIUS="$2"
  local WEIGHT="$BASE_OUT/ra_v1_dilate${RADIUS}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  local OUT_JSON="$BASE_OUT/ra_v1_dilate${RADIUS}__seed${SEED}_${PROTOCOL}_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL dilate=$RADIUS seed=$SEED existing ====="
    return 0
  fi
  cd "$REPO" || return 1
  if [ "$EVAL_KIND" = "selfremoval" ]; then
    python3 scripts/eval_transformer_self_removal_manifest.py \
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
    python3 scripts/eval_transformer_manifest.py \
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
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_PROTOCOL="$PROTOCOL" SUMMARY_SEEDS="$SEEDS_STR" SUMMARY_RADII="$RADII_STR" SUMMARY_EPOCH="$MAX_EPOCHS" python3 - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
protocol = os.environ["SUMMARY_PROTOCOL"]
seeds = os.environ["SUMMARY_SEEDS"].split()
radii = os.environ["SUMMARY_RADII"].split()
epoch = os.environ["SUMMARY_EPOCH"]
rows = []
for radius in radii:
    for seed in seeds:
        path = base / f"ra_v1_dilate{radius}__seed{seed}_{protocol}_e{epoch}.json"
        row = {"method": f"RA-v1 dilate{radius}", "radius": radius, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("results", {}).get("normal") or payload.get("metrics", {})
            row.update({
                "mAP": float(metrics["mAP"]) * 100.0,
                "rank1": float(metrics["rank1"]) * 100.0,
                "mINP": float(metrics["mINP"]) * 100.0,
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

seed_path = base / f"wogan_stage41_ra_v1_dilated_{protocol}_seed_rows.tsv"
fields = ["method", "radius", "seed", "mAP", "rank1", "mINP", "source", "missing"]
with seed_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[row["radius"]].append(row)

def mean(values):
    values = list(values)
    return sum(values) / len(values)

def std(values):
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5

summary_path = base / f"wogan_stage41_ra_v1_dilated_{protocol}_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("method\tradius\tn\tseeds\tmAP_mean\tmAP_std\trank1_mean\trank1_std\tmINP_mean\tmINP_std\n")
    for radius in radii:
        items = groups.get(radius, [])
        if not items:
            continue
        f.write(
            "\t".join(
                [
                    f"RA-v1 dilate{radius}",
                    radius,
                    str(len(items)),
                    ",".join(str(item["seed"]) for item in items),
                    str(mean(item["mAP"] for item in items)),
                    str(std(item["mAP"] for item in items)),
                    str(mean(item["rank1"] for item in items)),
                    str(std(item["rank1"] for item in items)),
                    str(mean(item["mINP"] for item in items)),
                    str(std(item["mINP"] for item in items)),
                ]
            )
            + "\n"
        )
print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN STAGE41 RA-v1 DILATED TRAIN role=$ROLE protocol=$PROTOCOL START $(date '+%F %T') ====="
for RADIUS in $RADII_STR; do
  MASK_DIR=$(ensure_dilated_masks "$RADIUS") || exit 1
  for SEED in $SEEDS_STR; do
    train_one "$SEED" "$RADIUS" "$MASK_DIR" || exit 1
    eval_one "$SEED" "$RADIUS" || exit 1
    write_summary || true
  done
done
write_summary || true
echo "===== WOGAN STAGE41 RA-v1 DILATED TRAIN role=$ROLE protocol=$PROTOCOL END $(date '+%F %T') ====="

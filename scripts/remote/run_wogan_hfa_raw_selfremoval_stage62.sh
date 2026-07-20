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
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_hfa_raw_selfremoval_stage62_4090}
SEEDS_STR=${SEEDS:-"222 333 999 2026"}
METHODS_STR=${METHODS:-"hfa_norw hfa_rw"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

build_manifests_if_needed() {
  local TRAIN_OK=0
  local TEST_OK=0
  [ -f "$TRAIN_MANIFEST" ] && TRAIN_OK=1
  [ -f "$TEST_MANIFEST" ] && TEST_OK=1
  cd "$REPO" || return 1
  if [ "$TRAIN_OK" -eq 0 ]; then
    python scripts/build_wogan_open_set_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$SPLIT_DIR/stage62_tmp_2gallery_test.json" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 \
      --gallery-shots 2 \
      --derange-gallery
  fi
  if [ "$TEST_OK" -eq 0 ]; then
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$SPLIT_DIR/stage62_tmp_self_trainval.json" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21
  fi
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
)

hf_no_region_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

hf_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

train_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  shift 2
  local OUT="$BASE_OUT/${NAME}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN raw $NAME seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN Wogan raw $NAME seed=$SEED START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan raw $NAME seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  shift 2
  local OUT_JSON="$BASE_OUT/${NAME}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL raw $NAME seed=$SEED existing ====="
    return 0
  fi
  local WEIGHT="$BASE_OUT/${NAME}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT raw $NAME seed=$SEED: $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL Wogan raw $NAME seed=$SEED START $(date '+%F %T') ====="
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
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL Wogan raw $NAME seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_EPOCH="$MAX_EPOCHS" SUMMARY_SEEDS="$SEEDS_STR" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
epoch = os.environ["SUMMARY_EPOCH"]
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
methods = [("HFA-NoRW", "hfa_norw"), ("HFA-RW", "hfa_rw")]
rows = []
for seed in seeds:
    for label, key in methods:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics") or payload["results"]["normal"]
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
                "rank5": metrics.get("rank5", 0.0) * 100.0,
                "rank10": metrics.get("rank10", 0.0) * 100.0,
                "num_query": metrics.get("valid_queries", metrics.get("num_query", "")),
                "num_gallery": max(0, int(payload.get("num_images", 1)) - 1) if "metrics" in payload else metrics.get("num_gallery", ""),
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "num_query", "num_gallery", "source", "missing"]
seed_path = base / "wogan_hfa_raw_selfremoval_stage62_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["key"])].append(row)

def mean(vals):
    return sum(vals) / len(vals)

def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / "wogan_hfa_raw_selfremoval_stage62_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for label, key in methods:
        items = groups.get((label, key), [])
        if not items:
            continue
        out = {
            "method": label,
            "key": key,
            "n": len(items),
            "seeds": ",".join(str(item["seed"]) for item in items),
            "mAP_mean": mean([item["mAP"] for item in items]),
            "mAP_std": std([item["mAP"] for item in items]),
            "rank1_mean": mean([item["rank1"] for item in items]),
            "rank1_std": std([item["rank1"] for item in items]),
            "mINP_mean": mean([item["mINP"] for item in items]),
            "mINP_std": std([item["mINP"] for item in items]),
        }
        handle.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")

print(seed_path)
print(summary_path)
PY
}

run_method() {
  local SEED="$1"
  local METHOD="$2"
  case "$METHOD" in
    hfa_norw)
      train_variant_if_needed "$SEED" hfa_norw "${hf_no_region_opts[@]}" || return 1
      eval_variant_if_needed "$SEED" hfa_norw || return 1
      ;;
    hfa_rw)
      train_variant_if_needed "$SEED" hfa_rw "${hf_reliability_opts[@]}" || return 1
      eval_variant_if_needed "$SEED" hfa_rw || return 1
      ;;
    *)
      echo "Unknown method: $METHOD"
      return 2
      ;;
  esac
  write_summary
}

main() {
  build_manifests_if_needed || exit 1
  for SEED in $SEEDS_STR; do
    for METHOD in $METHODS_STR; do
      echo "===== Wogan raw stage62 seed=$SEED method=$METHOD START $(date '+%F %T') ====="
      run_method "$SEED" "$METHOD" || exit 1
      echo "===== Wogan raw stage62 seed=$SEED method=$METHOD END $(date '+%F %T') ====="
    done
  done
  write_summary
}

main "$@"

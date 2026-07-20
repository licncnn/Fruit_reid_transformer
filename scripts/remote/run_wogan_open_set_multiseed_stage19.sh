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
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_open_set_stage19_multiseed}
SEEDS_STR=${SEEDS:-"1234 2027 3407 42 777"}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

common_train_opts() {
  local MANIFEST="$1"
  local SEED="$2"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 64
}

common_eval_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$TEST_MANIFEST"
  DATASETS.EVAL_SPLIT normal
)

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

build_manifest_if_needed() {
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    echo "===== SKIP open-set manifests existing ====="
    return 0
  fi
  cd "$REPO"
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
}

train_rottrans_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/rottrans_seed${SEED}"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN RotTrans seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN RotTrans seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_CONFIG" \
    $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_adafreq_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/adafreq_seed${SEED}"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN AdaFreq seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN AdaFreq seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    DATALOADER.SAMPLER softmax_triplet \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_hf_variant_if_needed() {
  local LABEL="$1"
  local SEED="$2"
  local OUT="$3"
  shift 3
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN $LABEL seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN $LABEL seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_method_if_needed() {
  local LABEL="$1"
  local SEED="$2"
  local FRAMEWORK="$3"
  local CONFIG="$4"
  local WEIGHT="$5"
  local OUT_JSON="$6"
  shift 6
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $LABEL seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$(dirname "$OUT_JSON")"
  cd "$REPO"
  echo "===== TEST EVAL $LABEL seed=$SEED START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
    --manifest "$TEST_MANIFEST" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size 96 \
    --device-id 0 \
    --out "$OUT_JSON" \
    "${common_eval_opts[@]}" \
    "$@" \
    2>&1 | tee "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TEST EVAL $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

copy_seed2027_from_stage18_if_available() {
  local STAGE18=$REPO/outputs/RotTrans/wogan_open_set_stage18_4090
  if [ ! -d "$STAGE18" ]; then
    return 0
  fi
  for item in \
    rottrans_seed2027 \
    adafreq_seed2027 \
    hf_no_region_seed2027 \
    hf_reliability_seed2027; do
    if [ -e "$STAGE18/$item" ] && [ ! -e "$BASE_OUT/$item" ]; then
      cp -a "$STAGE18/$item" "$BASE_OUT/$item"
    fi
  done
  for item in \
    RotTrans__seed2027_test_e20.json \
    AdaFreq__seed2027_test_e20.json \
    HF_no_region__seed2027_test_e20.json \
    HF_reliability_only__seed2027_test_e20.json; do
    if [ -f "$STAGE18/$item" ] && [ ! -f "$BASE_OUT/$item" ]; then
      cp "$STAGE18/$item" "$BASE_OUT/$item"
      if [ -f "${STAGE18}/${item%.json}.log" ]; then
        cp "${STAGE18}/${item%.json}.log" "$BASE_OUT/${item%.json}.log"
      fi
    fi
  done
}

run_seed() {
  local SEED="$1"
  train_rottrans_if_needed "$SEED" || exit 1
  eval_method_if_needed \
    RotTrans "$SEED" rottrans "$ROT_CONFIG" \
    "$BASE_OUT/rottrans_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/RotTrans__seed${SEED}_test_e20.json" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False || exit 1

  train_adafreq_if_needed "$SEED" || exit 1
  eval_method_if_needed \
    AdaFreq "$SEED" adafreq "$ADAFREQ_CONFIG" \
    "$BASE_OUT/adafreq_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/AdaFreq__seed${SEED}_test_e20.json" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False || exit 1

  train_hf_variant_if_needed \
    "HF no region" "$SEED" "$BASE_OUT/hf_no_region_seed${SEED}" \
    "${hf_no_region_opts[@]}" || exit 1
  eval_method_if_needed \
    "HF no region" "$SEED" rottrans "$HF_CONFIG" \
    "$BASE_OUT/hf_no_region_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/HF_no_region__seed${SEED}_test_e20.json" \
    "${hf_base_opts[@]}" \
    "${hf_no_region_opts[@]}" || exit 1

  train_hf_variant_if_needed \
    "HF reliability only" "$SEED" "$BASE_OUT/hf_reliability_seed${SEED}" \
    "${hf_reliability_opts[@]}" || exit 1
  eval_method_if_needed \
    "HF reliability only" "$SEED" rottrans "$HF_CONFIG" \
    "$BASE_OUT/hf_reliability_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/HF_reliability_only__seed${SEED}_test_e20.json" \
    "${hf_base_opts[@]}" \
    "${hf_reliability_opts[@]}" || exit 1
}

write_summary() {
  cd "$REPO"
  OPEN_SET_OUT="$BASE_OUT" OPEN_SET_SEEDS="$SEEDS_STR" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["OPEN_SET_OUT"])
seeds = [item for item in os.environ["OPEN_SET_SEEDS"].split() if item.strip()]
methods = [
    ("RotTrans", "baseline", "RotTrans__seed{seed}_test_e20.json"),
    ("AdaFreq", "baseline", "AdaFreq__seed{seed}_test_e20.json"),
    ("HF no region", "component", "HF_no_region__seed{seed}_test_e20.json"),
    ("HF reliability only", "main", "HF_reliability_only__seed{seed}_test_e20.json"),
]

rows = []
for seed in seeds:
    for method, group, pattern in methods:
        path = base / pattern.format(seed=seed)
        row = {"method": method, "group": group, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload["results"]["normal"]
            row.update(
                {
                    "mAP": metrics["mAP"] * 100.0,
                    "rank1": metrics["rank1"] * 100.0,
                    "mINP": metrics["mINP"] * 100.0,
                    "num_query": metrics.get("num_query", ""),
                    "num_gallery": metrics.get("num_gallery", ""),
                }
            )
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "group", "seed", "mAP", "rank1", "mINP", "num_query", "num_gallery", "source", "missing"]
seed_path = base / "wogan_open_set_stage19_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["group"])].append(row)

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

summary_fields = [
    "method",
    "group",
    "n",
    "seeds",
    "mAP_mean",
    "mAP_std",
    "rank1_mean",
    "rank1_std",
    "mINP_mean",
    "mINP_std",
]
summary_path = base / "wogan_open_set_stage19_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for (method, group), items in groups.items():
        out = {
            "method": method,
            "group": group,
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

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

main() {
  build_manifest_if_needed || exit 1
  copy_seed2027_from_stage18_if_available
  for SEED in $SEEDS_STR; do
    echo "===== OPEN SET MULTISEED seed=$SEED START $(date '+%F %T') ====="
    copy_seed2027_from_stage18_if_available
    run_seed "$SEED"
    write_summary
    echo "===== OPEN SET MULTISEED seed=$SEED END $(date '+%F %T') ====="
  done
  write_summary
}

main "$@"

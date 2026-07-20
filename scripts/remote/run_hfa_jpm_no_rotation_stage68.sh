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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/hfa_jpm_no_rotation_stage68_4090}
DATASET_KEYS_STR=${DATASET_KEYS:-"corn_yolobox corn_yoloseg wogan_raw wogan_sam_white"}
SEEDS_STR=${SEEDS:-"222 333 777 999 2026"}
METHODS_STR=${METHODS:-"hfa_norw hfa_rw"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
HF_MASK_RATIO=${HF_MASK_RATIO:-0.50}
SPLIT_SEED=${SPLIT_SEED:-42}
TRAIN_IDS_CORN=${TRAIN_IDS_CORN:-63}
VAL_IDS_CORN=${VAL_IDS_CORN:-14}
TEST_IDS_CORN=${TEST_IDS_CORN:-14}
TRAIN_IDS_WOGAN=${TRAIN_IDS_WOGAN:-97}
VAL_IDS_WOGAN=${VAL_IDS_WOGAN:-21}
TEST_IDS_WOGAN=${TEST_IDS_WOGAN:-21}
WOGAN_SAM_VARIANT=${WOGAN_SAM_VARIANT:-foreground-white}

mkdir -p "$BASE_OUT"

method_enabled() {
  local needle="$1"
  case " $METHODS_STR " in
    *" $needle "*) return 0 ;;
    *) return 1 ;;
  esac
}

common_train_opts=()
set_common_train_opts() {
  local seed="$1"
  common_train_opts=(
    DATASETS.NAMES apple_manifest_reid
    DATASETS.ROOT_DIR "$REPO/data"
    DATASETS.SPLIT_FILE "$TRAIN_MANIFEST"
    DATASETS.EVAL_SPLIT normal
    MODEL.PRETRAIN_PATH "$PRETRAIN"
    MODEL.DEVICE_ID "'0'"
    SOLVER.SEED "$seed"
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

hfa_jpm_no_rotation_opts=(
  MODEL.JPM True
  MODEL.JPM_ROTATION False
  MODEL.RE_ARRANGE True
  MODEL.DEVIDE_LENGTH 4
  MODEL.HF_BRANCH True
  MODEL.HF_MASK_BRANCH True
  MODEL.HF_ATTENTION_MASK_BRANCH False
  MODEL.HF_MASK_STRATEGY frequency
  MODEL.HF_MASK_RATIO "$HF_MASK_RATIO"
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
  MODEL.HF_AUX_MAP_MODE high_frequency
  MODEL.HF_OBJECT_MASK_MODE off
)

hfa_norw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
)

hfa_rw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
)

eval_jpm_no_rotation_opts=(
  MODEL.JPM True
  MODEL.JPM_ROTATION False
  MODEL.RE_ARRANGE True
  MODEL.DEVIDE_LENGTH 4
  MODEL.HF_BRANCH False
  MODEL.HF_MASK_BRANCH False
)

build_corn_manifest_if_needed() {
  mkdir -p "$SPLIT_DIR"
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    echo "===== SKIP manifests existing dataset=$DATASET_KEY ====="
    return 0
  fi
  cd "$REPO" || return 1
  python scripts/build_corn_open_set_self_removal_manifest.py \
    --root "$IMAGE_ROOT" \
    --out-train "$TRAIN_MANIFEST" \
    --out-test "$TEST_MANIFEST" \
    --remote-root "$IMAGE_ROOT" \
    --seed "$SPLIT_SEED" \
    --train-ids "$TRAIN_IDS_CORN" \
    --val-ids "$VAL_IDS_CORN" \
    --test-ids "$TEST_IDS_CORN"
}

build_wogan_self_manifest_if_needed() {
  mkdir -p "$SPLIT_DIR"
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    echo "===== SKIP manifests existing dataset=$DATASET_KEY ====="
    return 0
  fi
  cd "$REPO" || return 1
  python scripts/build_wogan_open_set_self_removal_manifest.py \
    --root "$IMAGE_ROOT" \
    --out-train "$TRAIN_MANIFEST" \
    --out-test "$TEST_MANIFEST" \
    --remote-root "$IMAGE_ROOT" \
    --seed "$SPLIT_SEED" \
    --train-ids "$TRAIN_IDS_WOGAN" \
    --val-ids "$VAL_IDS_WOGAN" \
    --test-ids "$TEST_IDS_WOGAN"
}

build_wogan_sam_white_if_needed() {
  local raw_image_root="$REPO/data/wogan_merged_yolo_bbox_v1/images"
  local raw_split_dir="$REPO/data/wogan_merged_yolo_bbox_v1/splits"
  local raw_train="$raw_split_dir/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json"
  local raw_test="$raw_split_dir/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_test_linux.json"
  local mask_root="${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}"
  if [ ! -d "$mask_root" ]; then
    mask_root="$REPO/data/wogan_merged_yolo_bbox_v1/object_masks"
  fi

  IMAGE_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1_sam_white_stage52/$WOGAN_SAM_VARIANT/images"
  SPLIT_DIR="$REPO/data/wogan_merged_yolo_bbox_v1/splits_sam_white_stage52/$WOGAN_SAM_VARIANT"
  TRAIN_MANIFEST="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_trainval_sam_${WOGAN_SAM_VARIANT}.json"
  TEST_MANIFEST="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_test_sam_${WOGAN_SAM_VARIANT}.json"
  mkdir -p "$SPLIT_DIR" "$IMAGE_ROOT" "$raw_split_dir"

  if [ ! -f "$raw_train" ] || [ ! -f "$raw_test" ]; then
    cd "$REPO" || return 1
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$raw_image_root" \
      --out-train "$raw_train" \
      --out-test "$raw_test" \
      --remote-root "$raw_image_root" \
      --seed "$SPLIT_SEED" \
      --train-ids "$TRAIN_IDS_WOGAN" \
      --val-ids "$VAL_IDS_WOGAN" \
      --test-ids "$TEST_IDS_WOGAN"
  fi

  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ] && [ -d "$IMAGE_ROOT" ] && find "$IMAGE_ROOT" -type f | head -n 1 | grep -q .; then
    echo "===== SKIP Wogan SAM-white data existing variant=$WOGAN_SAM_VARIANT ====="
    return 0
  fi

  if [ ! -d "$mask_root" ]; then
    echo "Missing Wogan SAM mask root: $mask_root"
    return 2
  fi

  cd "$REPO" || return 1
  echo "===== BUILD Wogan SAM-white variant=$WOGAN_SAM_VARIANT START $(date '+%F %T') ====="
  python scripts/build_wogan_sam_preprocessed_dataset.py \
    --image-root "$raw_image_root" \
    --mask-root "$mask_root" \
    --out-root "$IMAGE_ROOT" \
    --remote-out-root "$IMAGE_ROOT" \
    --variant "$WOGAN_SAM_VARIANT" \
    --skip-existing \
    --manifest-pair "$raw_train" "$TRAIN_MANIFEST" \
    --manifest-pair "$raw_test" "$TEST_MANIFEST" \
    2>&1 | tee -a "$BASE_OUT/wogan_sam_white_build.log"
  local status=${PIPESTATUS[0]}
  echo "===== BUILD Wogan SAM-white variant=$WOGAN_SAM_VARIANT END status=$status $(date '+%F %T') ====="
  return "$status"
}

setup_dataset() {
  DATASET_KEY="$1"
  case "$DATASET_KEY" in
    corn_yolobox)
      DATASET_LABEL="Corn YOLO-box crop"
      DATASET_ROOT="$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960"
      IMAGE_ROOT="$DATASET_ROOT/box_crops"
      SPLIT_DIR="$DATASET_ROOT/splits_stage56_yolobox"
      TRAIN_MANIFEST="$SPLIT_DIR/corn_yolobox_open_set_${TRAIN_IDS_CORN}train_${VAL_IDS_CORN}val_${TEST_IDS_CORN}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json"
      TEST_MANIFEST="$SPLIT_DIR/corn_yolobox_open_set_${TRAIN_IDS_CORN}train_${VAL_IDS_CORN}val_${TEST_IDS_CORN}test_selfremoval_seed${SPLIT_SEED}_test_linux.json"
      build_corn_manifest_if_needed || return $?
      ;;
    corn_yoloseg)
      DATASET_LABEL="Corn YOLO-seg white"
      DATASET_ROOT="$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960"
      IMAGE_ROOT="$DATASET_ROOT/corn_visible_white/images"
      SPLIT_DIR="$DATASET_ROOT/splits_stage55"
      TRAIN_MANIFEST="$SPLIT_DIR/corn_yoloseg_visible_open_set_${TRAIN_IDS_CORN}train_${VAL_IDS_CORN}val_${TEST_IDS_CORN}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json"
      TEST_MANIFEST="$SPLIT_DIR/corn_yoloseg_visible_open_set_${TRAIN_IDS_CORN}train_${VAL_IDS_CORN}val_${TEST_IDS_CORN}test_selfremoval_seed${SPLIT_SEED}_test_linux.json"
      build_corn_manifest_if_needed || return $?
      ;;
    wogan_raw)
      DATASET_LABEL="Wogan YOLO/raw bbox"
      IMAGE_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1/images"
      SPLIT_DIR="$REPO/data/wogan_merged_yolo_bbox_v1/splits"
      TRAIN_MANIFEST="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json"
      TEST_MANIFEST="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_${TRAIN_IDS_WOGAN}train_${VAL_IDS_WOGAN}val_${TEST_IDS_WOGAN}test_selfremoval_seed${SPLIT_SEED}_test_linux.json"
      build_wogan_self_manifest_if_needed || return $?
      ;;
    wogan_sam_white)
      DATASET_LABEL="Wogan SAM-white"
      build_wogan_sam_white_if_needed || return $?
      ;;
    *)
      echo "Unknown DATASET_KEY: $DATASET_KEY"
      return 2
      ;;
  esac
  if [ ! -d "$IMAGE_ROOT" ]; then
    echo "IMAGE_ROOT missing dataset=$DATASET_KEY: $IMAGE_ROOT"
    return 2
  fi
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    echo "Manifest missing dataset=$DATASET_KEY train=$TRAIN_MANIFEST test=$TEST_MANIFEST"
    return 2
  fi
  return 0
}

train_variant_if_needed() {
  local dataset_key="$1"
  local seed="$2"
  local method="$3"
  shift 3
  local out="$BASE_OUT/$dataset_key/${method}_jpm_norot_seed${seed}"
  if [ -f "$out/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN dataset=$dataset_key method=$method seed=$seed existing ====="
    return 0
  fi
  set_common_train_opts "$seed"
  mkdir -p "$out"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN dataset=$dataset_key method=$method seed=$seed JPM_ROTATION=False START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hfa_jpm_no_rotation_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$out" \
    2>&1 | tee -a "$out/run_console.log"
  local status=${PIPESTATUS[0]}
  echo "===== TRAIN dataset=$dataset_key method=$method seed=$seed END status=$status $(date '+%F %T') ====="
  return "$status"
}

eval_variant_if_needed() {
  local dataset_key="$1"
  local seed="$2"
  local method="$3"
  local out_json="$BASE_OUT/$dataset_key/${method}_jpm_norot__seed${seed}_selfremoval_e${MAX_EPOCHS}.json"
  local weight="$BASE_OUT/$dataset_key/${method}_jpm_norot_seed${seed}/transformer_${MAX_EPOCHS}.pth"
  if [ -f "$out_json" ]; then
    echo "===== SKIP EVAL dataset=$dataset_key method=$method seed=$seed existing ====="
    return 0
  fi
  if [ ! -f "$weight" ]; then
    echo "===== MISSING WEIGHT dataset=$dataset_key method=$method seed=$seed: $weight ====="
    return 2
  fi
  mkdir -p "$(dirname "$out_json")"
  cd "$REPO" || return 1
  echo "===== EVAL dataset=$dataset_key method=$method seed=$seed JPM_ROTATION=False START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$TEST_MANIFEST" \
    --split normal \
    --weight "$weight" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$out_json" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    "${eval_jpm_no_rotation_opts[@]}" \
    2>&1 | tee -a "${out_json%.json}.log"
  local status=${PIPESTATUS[0]}
  echo "===== EVAL dataset=$dataset_key method=$method seed=$seed END status=$status $(date '+%F %T') ====="
  return "$status"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE68_BASE="$BASE_OUT" \
  STAGE68_DATASETS="$DATASET_KEYS_STR" \
  STAGE68_SEEDS="$SEEDS_STR" \
  STAGE68_METHODS="$METHODS_STR" \
  STAGE68_EPOCH="$MAX_EPOCHS" \
  python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE68_BASE"])
datasets = [x for x in os.environ["STAGE68_DATASETS"].split() if x]
seeds = [x for x in os.environ["STAGE68_SEEDS"].split() if x]
methods = [x for x in os.environ["STAGE68_METHODS"].split() if x]
epoch = os.environ["STAGE68_EPOCH"]
dataset_labels = {
    "corn_yolobox": "Corn YOLO-box crop",
    "corn_yoloseg": "Corn YOLO-seg white",
    "wogan_raw": "Wogan YOLO/raw bbox",
    "wogan_sam_white": "Wogan SAM-white",
}
method_labels = {
    "hfa_norw": "HFA-NoRW + TransReID-JPM(no rotation)",
    "hfa_rw": "HFA-RW + TransReID-JPM(no rotation)",
}
rows = []
for dataset in datasets:
    for method in methods:
        for seed in seeds:
            path = base / dataset / f"{method}_jpm_norot__seed{seed}_selfremoval_e{epoch}.json"
            row = {
                "dataset": dataset_labels.get(dataset, dataset),
                "dataset_key": dataset,
                "method": method_labels.get(method, method),
                "method_key": method,
                "seed": seed,
                "source": str(path),
            }
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                metrics = payload.get("metrics") or payload["results"]["normal"]
                row.update(
                    {
                        "mAP": metrics.get("mAP", 0.0) * 100.0,
                        "rank1": metrics.get("rank1", 0.0) * 100.0,
                        "rank5": metrics.get("rank5", 0.0) * 100.0,
                        "rank10": metrics.get("rank10", 0.0) * 100.0,
                        "mINP": metrics.get("mINP", 0.0) * 100.0,
                        "valid_queries": metrics.get("valid_queries", metrics.get("num_query", "")),
                        "num_images": payload.get("num_images", ""),
                        "num_ids": payload.get("num_ids", ""),
                    }
                )
            else:
                row["missing"] = str(path)
            rows.append(row)

fields = [
    "dataset",
    "dataset_key",
    "method",
    "method_key",
    "seed",
    "mAP",
    "rank1",
    "rank5",
    "rank10",
    "mINP",
    "valid_queries",
    "num_images",
    "num_ids",
    "source",
    "missing",
]
seed_path = base / "hfa_jpm_no_rotation_stage68_seed_rows.tsv"
seed_path.parent.mkdir(parents=True, exist_ok=True)
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["dataset"], row["dataset_key"], row["method"], row["method_key"])].append(row)

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

summary_fields = [
    "dataset",
    "dataset_key",
    "method",
    "method_key",
    "n",
    "seeds",
    "mAP_mean",
    "mAP_std",
    "rank1_mean",
    "rank1_std",
    "mINP_mean",
    "mINP_std",
]
summary_path = base / "hfa_jpm_no_rotation_stage68_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for key, items in sorted(groups.items()):
        dataset, dataset_key, method, method_key = key
        out = {
            "dataset": dataset,
            "dataset_key": dataset_key,
            "method": method,
            "method_key": method_key,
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

run_one() {
  local dataset_key="$1"
  local seed="$2"
  local method="$3"
  case "$method" in
    hfa_norw)
      train_variant_if_needed "$dataset_key" "$seed" "$method" "${hfa_norw_opts[@]}" || return 1
      ;;
    hfa_rw)
      train_variant_if_needed "$dataset_key" "$seed" "$method" "${hfa_rw_opts[@]}" || return 1
      ;;
    *)
      echo "Unknown method: $method"
      return 2
      ;;
  esac
  eval_variant_if_needed "$dataset_key" "$seed" "$method" || return 1
  write_summary
}

if [ ! -f "$PRETRAIN" ]; then
  echo "PRETRAIN missing: $PRETRAIN"
  exit 2
fi

echo "===== STAGE68 HFA JPM NO ROTATION START $(date '+%F %T') ====="
for dataset_key in $DATASET_KEYS_STR; do
  setup_dataset "$dataset_key" || exit 1
  echo "===== DATASET $dataset_key ($DATASET_LABEL) START $(date '+%F %T') ====="
  for seed in $SEEDS_STR; do
    for method in $METHODS_STR; do
      if method_enabled "$method"; then
        run_one "$dataset_key" "$seed" "$method" || exit 1
      fi
    done
  done
  echo "===== DATASET $dataset_key ($DATASET_LABEL) END $(date '+%F %T') ====="
done
write_summary
echo "===== STAGE68 HFA JPM NO ROTATION END $(date '+%F %T') ====="

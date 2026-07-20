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
EDITOR_DIR=${EDITOR_DIR:-$REPO/third_party/EDITOR}
PRETRAIN=${PRETRAIN:-$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth}
BASE_OUT=${BASE_OUT:-$REPO/outputs/EDITOR/fruit_selfremoval_stage57}
DATASET_KEYS_STR=${DATASET_KEYS:-"corn_yolobox corn_yoloseg_white wogan_raw_bbox wogan_sam_white"}
SEEDS_STR=${SEEDS:-"2027 1234 777"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
NUM_WORKERS=${NUM_WORKERS:-4}
DEVICE_ID=${DEVICE_ID:-0}

mkdir -p "$BASE_OUT"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

verify_common_inputs() {
  [ -d "$REPO" ] || die "repo missing: $REPO"
  [ -d "$EDITOR_DIR" ] || die "EDITOR_DIR missing: $EDITOR_DIR"
  [ -f "$PRETRAIN" ] || die "pretrain missing: $PRETRAIN"
  [ -f "$REPO/scripts/eval_editor_self_removal_manifest.py" ] || die "eval script missing"
}

make_config() {
  local CONFIG="$1"
  local TRAIN_MANIFEST="$2"
  local TEST_MANIFEST="$3"
  local OUT_DIR="$4"
  cat > "$CONFIG" <<EOF
MODEL:
  NAME: 'EDITOR'
  PRETRAIN_CHOICE: 'imagenet'
  PRETRAIN_PATH_T: '$PRETRAIN'
  TRANSFORMER_TYPE: 'vit_base_patch16_224'
  STRIDE_SIZE: [16, 16]
  SIE_CAMERA: True
  DIST_TRAIN: False
  FREQUENCY_KEEP: 10
  HEAD_KEEP: 2
  AL: 1
INPUT:
  SIZE_TRAIN: [256, 128]
  SIZE_TEST: [256, 128]
  PROB: 0.5
  RE_PROB: 0.5
  PADDING: 10
  PIXEL_MEAN: [0.5, 0.5, 0.5]
  PIXEL_STD: [0.5, 0.5, 0.5]
DATASETS:
  NAMES: 'fruit_manifest_reid'
  ROOT_DIR: '$REPO/data'
  SPLIT_FILE: '$TRAIN_MANIFEST'
  EVAL_FILE: '$TEST_MANIFEST'
  EVAL_SPLIT: 'normal'
DATALOADER:
  SAMPLER: 'softmax_triplet'
  NUM_INSTANCE: 4
  NUM_WORKERS: $NUM_WORKERS
SOLVER:
  OPTIMIZER_NAME: 'SGD'
  BASE_LR: 0.001
  WARMUP_ITERS: 10
  IMS_PER_BATCH: $TRAIN_BATCH
  MAX_EPOCHS: $MAX_EPOCHS
  CHECKPOINT_PERIOD: $MAX_EPOCHS
  EVAL_PERIOD: 999
  LOG_PERIOD: 20
TEST:
  RE_RANKING: 'no'
  WEIGHT: ''
  NECK_FEAT: 'before'
  FEAT_NORM: 'yes'
  IMS_PER_BATCH: $EVAL_BATCH
OUTPUT_DIR: '$OUT_DIR'
EOF
}

build_corn_manifests() {
  local KEY="$1"
  local IMAGE_ROOT="$2"
  local SPLIT_DIR="$3"
  local TRAIN_MANIFEST="$SPLIT_DIR/${KEY}_open_set_63train_14val_14test_selfremoval_seed42_trainval_linux.json"
  local TEST_MANIFEST="$SPLIT_DIR/${KEY}_open_set_63train_14val_14test_selfremoval_seed42_test_linux.json"
  mkdir -p "$SPLIT_DIR"
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    cd "$REPO" || return 1
    python scripts/build_corn_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 63 \
      --val-ids 14 \
      --test-ids 14 >&2
  fi
  echo "$TRAIN_MANIFEST|$TEST_MANIFEST"
}

build_wogan_raw_manifests() {
  local KEY="$1"
  local IMAGE_ROOT="$2"
  local SPLIT_DIR="$3"
  local TRAIN_MANIFEST="$SPLIT_DIR/${KEY}_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json"
  local TEST_MANIFEST="$SPLIT_DIR/${KEY}_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json"
  mkdir -p "$SPLIT_DIR"
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    cd "$REPO" || return 1
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 >&2
  fi
  echo "$TRAIN_MANIFEST|$TEST_MANIFEST"
}

build_wogan_sam_white_manifests() {
  local KEY="$1"
  local RAW_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1/images"
  local MASK_ROOT="${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}"
  if [ ! -d "$MASK_ROOT" ]; then
    MASK_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b"
  fi
  if [ ! -d "$MASK_ROOT" ]; then
    MASK_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1/object_masks"
  fi
  [ -d "$MASK_ROOT" ] || die "No Wogan mask root found"

  local SAM_ROOT="$REPO/data/wogan_merged_yolo_bbox_v1_sam_white_editor_stage57/foreground-white/images"
  local SPLIT_DIR="$REPO/data/wogan_merged_yolo_bbox_v1/splits_editor_stage57_sam_white"
  local ORIG_TRAIN="$SPLIT_DIR/original_${KEY}_selfremoval_trainval.json"
  local ORIG_TEST="$SPLIT_DIR/original_${KEY}_selfremoval_test.json"
  local TRAIN_MANIFEST="$SPLIT_DIR/${KEY}_open_set_97train_21val_21test_selfremoval_seed42_trainval_sam_white.json"
  local TEST_MANIFEST="$SPLIT_DIR/${KEY}_open_set_97train_21val_21test_selfremoval_seed42_test_sam_white.json"
  mkdir -p "$SPLIT_DIR"
  if [ ! -f "$ORIG_TRAIN" ] || [ ! -f "$ORIG_TEST" ]; then
    build_wogan_raw_manifests "$KEY" "$RAW_ROOT" "$SPLIT_DIR/original" >/tmp/editor_stage57_wogan_orig_paths.txt
    local BUILT
    BUILT=$(cat /tmp/editor_stage57_wogan_orig_paths.txt | tail -n 1)
    ORIG_TRAIN="${BUILT%%|*}"
    ORIG_TEST="${BUILT##*|}"
    cp "$ORIG_TRAIN" "$SPLIT_DIR/original_${KEY}_selfremoval_trainval.json"
    cp "$ORIG_TEST" "$SPLIT_DIR/original_${KEY}_selfremoval_test.json"
  fi
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    cd "$REPO" || return 1
    python scripts/build_wogan_sam_preprocessed_dataset.py \
      --image-root "$RAW_ROOT" \
      --mask-root "$MASK_ROOT" \
      --out-root "$SAM_ROOT" \
      --remote-out-root "$SAM_ROOT" \
      --variant foreground-white \
      --skip-existing \
      --manifest-pair "$SPLIT_DIR/original_${KEY}_selfremoval_trainval.json" "$TRAIN_MANIFEST" \
      --manifest-pair "$SPLIT_DIR/original_${KEY}_selfremoval_test.json" "$TEST_MANIFEST" >&2
  fi
  echo "$TRAIN_MANIFEST|$TEST_MANIFEST"
}

dataset_paths() {
  local KEY="$1"
  case "$KEY" in
    corn_yolobox)
      local ROOT="$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/box_crops"
      [ -d "$ROOT" ] || die "missing $ROOT"
      build_corn_manifests "$KEY" "$ROOT" "$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/splits_editor_stage57_yolobox"
      ;;
    corn_yoloseg_white)
      local ROOT="$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/corn_visible_white/images"
      [ -d "$ROOT" ] || die "missing $ROOT"
      build_corn_manifests "$KEY" "$ROOT" "$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/splits_editor_stage57_yoloseg_white"
      ;;
    wogan_raw_bbox)
      local ROOT="$REPO/data/wogan_merged_yolo_bbox_v1/images"
      [ -d "$ROOT" ] || die "missing $ROOT"
      build_wogan_raw_manifests "$KEY" "$ROOT" "$REPO/data/wogan_merged_yolo_bbox_v1/splits_editor_stage57_raw_bbox"
      ;;
    wogan_sam_white)
      build_wogan_sam_white_manifests "$KEY"
      ;;
    *)
      die "unknown dataset key: $KEY"
      ;;
  esac
}

train_one() {
  local KEY="$1"
  local SEED="$2"
  local TRAIN_MANIFEST="$3"
  local TEST_MANIFEST="$4"
  local OUT="$BASE_OUT/$KEY/seed${SEED}"
  local CONFIG="$BASE_OUT/$KEY/editor_${KEY}_seed${SEED}.yml"
  local WEIGHT="$OUT/EDITOR_${MAX_EPOCHS}.pth"
  local RESULT="$BASE_OUT/$KEY/editor_${KEY}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  mkdir -p "$OUT"
  make_config "$CONFIG" "$TRAIN_MANIFEST" "$TEST_MANIFEST" "$OUT"

  if [ ! -f "$WEIGHT" ]; then
    echo "===== TRAIN EDITOR key=$KEY seed=$SEED START $(date '+%F %T') ====="
    cd "$EDITOR_DIR" || return 1
    python train_net.py --config_file "$CONFIG" \
      SOLVER.SEED "$SEED" \
      MODEL.DEVICE_ID "'$DEVICE_ID'" \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== TRAIN EDITOR key=$KEY seed=$SEED END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then
      return "$STATUS"
    fi
  else
    echo "===== SKIP TRAIN EDITOR key=$KEY seed=$SEED existing=$WEIGHT ====="
  fi

  if [ ! -f "$RESULT" ]; then
    echo "===== EVAL EDITOR key=$KEY seed=$SEED START $(date '+%F %T') ====="
    cd "$REPO" || return 1
    python scripts/eval_editor_self_removal_manifest.py \
      --editor-root "$EDITOR_DIR" \
      --config-file "$CONFIG" \
      --manifest "$TEST_MANIFEST" \
      --train-manifest "$TRAIN_MANIFEST" \
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size "$EVAL_BATCH" \
      --device-id "$DEVICE_ID" \
      --out "$RESULT"
    local STATUS=$?
    echo "===== EVAL EDITOR key=$KEY seed=$SEED END status=$STATUS $(date '+%F %T') ====="
    return "$STATUS"
  fi
  echo "===== SKIP EVAL EDITOR key=$KEY seed=$SEED existing=$RESULT ====="
}

summarize_results() {
  cd "$REPO" || return 1
  BASE_OUT="$BASE_OUT" MAX_EPOCHS="$MAX_EPOCHS" python - <<'PY'
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

base = Path(os.environ["BASE_OUT"])
rows = []
for path in sorted(base.glob("*/*__seed*_selfremoval_e*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    key = path.parent.name
    seed_text = path.name.split("__seed", 1)[1].split("_", 1)[0]
    rows.append({
        "dataset": key,
        "method": "EDITOR",
        "seed": seed_text,
        "mAP": metrics["mAP"] * 100.0,
        "rank1": metrics["rank1"] * 100.0,
        "rank5": metrics["rank5"] * 100.0,
        "rank10": metrics["rank10"] * 100.0,
        "mINP": metrics["mINP"] * 100.0,
        "num_images": payload["num_images"],
        "num_ids": payload["num_ids"],
        "source": str(path),
    })
seed_path = base / "editor_stage57_seed_rows.tsv"
seed_path.parent.mkdir(parents=True, exist_ok=True)
with seed_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset","method","seed","mAP","rank1","rank5","rank10","mINP","num_images","num_ids","source"], delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)

summary = []
for dataset in sorted({row["dataset"] for row in rows}):
    group = [row for row in rows if row["dataset"] == dataset]
    item = {"dataset": dataset, "method": "EDITOR", "n": len(group), "seeds": ",".join(row["seed"] for row in group)}
    for metric in ["mAP", "rank1", "mINP"]:
        values = [float(row[metric]) for row in group]
        item[f"{metric}_mean"] = mean(values)
        item[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
    summary.append(item)
summary_path = base / "editor_stage57_mean_std.tsv"
with summary_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset","method","n","seeds","mAP_mean","mAP_std","rank1_mean","rank1_std","mINP_mean","mINP_std"], delimiter="\t")
    writer.writeheader()
    writer.writerows(summary)
print(f"wrote {seed_path}")
print(f"wrote {summary_path}")
PY
}

main() {
  verify_common_inputs
  for KEY in $DATASET_KEYS_STR; do
    echo "===== DATASET $KEY prepare START $(date '+%F %T') ====="
    local PAIR
    PAIR=$(dataset_paths "$KEY") || exit $?
    local TRAIN_MANIFEST="${PAIR%%|*}"
    local TEST_MANIFEST="${PAIR##*|}"
    echo "dataset=$KEY train_manifest=$TRAIN_MANIFEST test_manifest=$TEST_MANIFEST"
    echo "===== DATASET $KEY prepare END $(date '+%F %T') ====="
    for SEED in $SEEDS_STR; do
      train_one "$KEY" "$SEED" "$TRAIN_MANIFEST" "$TEST_MANIFEST" || exit $?
      summarize_results || true
    done
  done
  summarize_results
}

main "$@"

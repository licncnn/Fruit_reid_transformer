#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
ROLE=${1:-main}
BASE_OUT=$REPO/outputs/RotTrans/wogan_object_aware_hfa_rw_stage29_${ROLE}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
SEED=42
mkdir -p "$BASE_OUT" "$MASK_ROOT"

if [ ! -f "$MASK_ROOT/mask_manifest.json" ]; then
  cd "$REPO"
  echo "===== GENERATE OBJECT MASKS START $(date '+%F %T') ====="
  python scripts/generate_wogan_object_masks.py --image-root "$IMAGE_ROOT" --out-dir "$MASK_ROOT" 2>&1 | tee -a "$BASE_OUT/mask_generation.log"
  echo "===== GENERATE OBJECT MASKS END status=${PIPESTATUS[0]} $(date '+%F %T') ====="
fi

common_train_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$TRAIN_MANIFEST"
  DATASETS.EVAL_SPLIT normal
  MODEL.PRETRAIN_PATH "$PRETRAIN"
  MODEL.DEVICE_ID "'0'"
  SOLVER.SEED "$SEED"
  SOLVER.MAX_EPOCHS 10
  SOLVER.BASE_LR 0.002
  SOLVER.IMS_PER_BATCH 16
  DATALOADER.NUM_INSTANCE 4
  DATALOADER.NUM_WORKERS 4
  SOLVER.LOG_PERIOD 30
  SOLVER.EVAL_PERIOD 5
  SOLVER.CHECKPOINT_PERIOD 5
  TEST.IMS_PER_BATCH 64
  INPUT.PADDING 0
  INPUT.RE_PROB 0.0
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
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_IDENTITY_RELIABILITY_MODE off
  MODEL.HF_RELIABILITY_PERSISTENCE_MODE off
)

object_opts=(
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY ones
  MODEL.HF_OBJECT_INNER_ERODE 1
  MODEL.HF_OBJECT_EDGE_WEIGHT 0.50
  MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00
)

train_variant_if_needed() {
  local NAME="$1"
  shift
  local OUT="$BASE_OUT/$NAME"
  if [ -f "$OUT/transformer_10.pth" ]; then
    echo "===== SKIP TRAIN $NAME existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN $NAME START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local status=${PIPESTATUS[0]}
  echo "===== TRAIN $NAME END status=$status $(date '+%F %T') ====="
  return "$status"
}

eval_variant_if_needed() {
  local NAME="$1"
  local JSON="$BASE_OUT/${NAME}_eval_e10.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP EVAL $NAME existing ====="
    return 0
  fi
  cd "$REPO"
  echo "===== EVAL $NAME START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$TEST_MANIFEST" \
    --weight "$BASE_OUT/$NAME/transformer_10.pth" \
    --pretrain "$PRETRAIN" \
    --batch-size 64 \
    --device-id 0 \
    --out "$JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "$BASE_OUT/${NAME}_eval_e10.log"
  local status=${PIPESTATUS[0]}
  echo "===== EVAL $NAME END status=$status $(date '+%F %T') ====="
  return "$status"
}

summarize() {
  cd "$REPO"
  python - <<PY
import json
from pathlib import Path
base=Path('$BASE_OUT')
rows=[]
for path in sorted(base.glob('*_eval_e10.json')):
    d=json.loads(path.read_text())
    m=d['results']['normal']
    rows.append((path.stem.replace('_eval_e10',''), m['mAP']*100, m['rank1']*100, m['mINP']*100))
with (base/'summary.tsv').open('w') as f:
    f.write('method\tmAP\tRank-1\tmINP\n')
    for r in rows:
        f.write('%s\t%.2f\t%.2f\t%.2f\n' % r)
print((base/'summary.tsv').read_text())
PY
}

run_variant() {
  local NAME="$1"; shift
  train_variant_if_needed "$NAME" "$@" || return 1
  eval_variant_if_needed "$NAME" || return 1
  summarize
}

echo "===== OBJECT AWARE HFA-RW ROLE=$ROLE START $(date '+%F %T') ====="
if [ "$ROLE" = "main" ]; then
  run_variant hfa_rw_old MODEL.HF_RELIABILITY_WEIGHTING True MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity MODEL.HF_OBJECT_MASK_MODE off || exit 1
  run_variant sam_old_reliability_fallback MODEL.HF_RELIABILITY_WEIGHTING True MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity MODEL.HF_OBJECT_MASK_MODE old_reliability "${object_opts[@]}" || exit 1
  run_variant sam_region_aware_fallback MODEL.HF_RELIABILITY_WEIGHTING True MODEL.HF_RELIABILITY_SCORE_MODE object_region_aware MODEL.HF_OBJECT_MASK_MODE region_aware "${object_opts[@]}" || exit 1
else
  run_variant hfa_no_rw MODEL.HF_RELIABILITY_WEIGHTING False MODEL.HF_OBJECT_MASK_MODE off || exit 1
  run_variant sam_mask_only_fallback MODEL.HF_RELIABILITY_WEIGHTING False MODEL.HF_OBJECT_MASK_MODE mask_only "${object_opts[@]}" || exit 1
fi
summarize
echo "===== OBJECT AWARE HFA-RW ROLE=$ROLE END $(date '+%F %T') ====="

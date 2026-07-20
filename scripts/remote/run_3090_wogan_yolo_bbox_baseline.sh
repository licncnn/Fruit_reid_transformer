#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_yolo_bbox_v1_baseline_3090
MANIFEST=$REPO/data/wogan/splits/wogan_yolo_bbox_v1_closed_3train_1query_1gallery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ROT_HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

ROTTRANS_OUT=$BASE_OUT/rottrans_b12_lr2e3_e20_seed42
ADAFREQ_OUT=$BASE_OUT/adafreq_b12_lr2e3_e20_seed42
HFREL_OUT=$BASE_OUT/hf_reliability_only_r050_b12_lr2e3_e20_seed42

mkdir -p "$ROTTRANS_OUT" "$ADAFREQ_OUT" "$HFREL_OUT"

train_rottrans_if_needed() {
  local OUT="$ROTTRANS_OUT"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP RotTrans TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN Wogan YOLO-bbox RotTrans START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.SEED 42 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 12 \
    DATALOADER.NUM_INSTANCE 3 \
    DATALOADER.NUM_WORKERS 2 \
    SOLVER.LOG_PERIOD 10 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan YOLO-bbox RotTrans END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_adafreq_if_needed() {
  local OUT="$ADAFREQ_OUT"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP AdaFreq TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN Wogan YOLO-bbox AdaFreq START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    SOLVER.SEED 42 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 12 \
    DATALOADER.NUM_INSTANCE 3 \
    DATALOADER.NUM_WORKERS 2 \
    DATALOADER.SAMPLER softmax_triplet \
    SOLVER.LOG_PERIOD 10 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan YOLO-bbox AdaFreq END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_hfrel_if_needed() {
  local OUT="$HFREL_OUT"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP HF reliability TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN Wogan YOLO-bbox HF reliability only START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    SOLVER.SEED 42 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 12 \
    DATALOADER.NUM_INSTANCE 3 \
    DATALOADER.NUM_WORKERS 2 \
    SOLVER.LOG_PERIOD 10 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan YOLO-bbox HF reliability only END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_method_if_needed() {
  local NAME="$1"
  local FRAMEWORK="$2"
  local CONFIG="$3"
  local OUT="$4"
  shift 4
  cd "$REPO"
  for E in 5 10 15 20; do
    local JSON="$OUT/wogan_yolo_bbox_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $NAME $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $NAME $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL Wogan YOLO-bbox $NAME epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "$@" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL Wogan YOLO-bbox $NAME epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wogan_yolo_bbox_v1_baseline_3090')
methods = [
    ('RotTrans', base / 'rottrans_b12_lr2e3_e20_seed42'),
    ('AdaFreq', base / 'adafreq_b12_lr2e3_e20_seed42'),
    ('HF reliability only', base / 'hf_reliability_only_r050_b12_lr2e3_e20_seed42'),
]

rows = []
for method, out in methods:
    for path in sorted(out.glob('wogan_yolo_bbox_eval_e*.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        epoch = int(path.stem.split('_e')[-1])
        for split, metrics in payload['results'].items():
            rows.append({
                'method': method,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'] * 100,
                'rank1': metrics['rank1'] * 100,
                'mINP': metrics['mINP'] * 100,
                'num_query': metrics['num_query'],
                'num_gallery': metrics['num_gallery'],
                'json': str(path),
            })

fields = ['method', 'epoch', 'split', 'mAP', 'rank1', 'mINP', 'num_query', 'num_gallery', 'json']
with (base / 'wogan_yolo_bbox_compare_all_epochs.tsv').open('w', encoding='utf-8') as handle:
    handle.write('\t'.join(fields) + '\n')
    for row in rows:
        handle.write('\t'.join(str(row[field]) for field in fields) + '\n')

best_rows = []
for method, _ in methods:
    candidates = [row for row in rows if row['method'] == method and row['split'] == 'normal']
    if candidates:
        best_rows.append(max(candidates, key=lambda row: (row['mAP'], row['rank1'], row['mINP'])))

with (base / 'wogan_yolo_bbox_compare_best_normal.tsv').open('w', encoding='utf-8') as handle:
    handle.write('\t'.join(fields) + '\n')
    for row in best_rows:
        handle.write('\t'.join(str(row[field]) for field in fields) + '\n')

print('===== WOGAN YOLO-BBOX COMPARE BEST NORMAL =====')
print((base / 'wogan_yolo_bbox_compare_best_normal.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== WOGAN YOLO-BBOX BASELINE START $(date '+%F %T') ====="
echo "MANIFEST=$MANIFEST"
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then train_rottrans_if_needed || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed RotTrans rottrans "$ROT_CONFIG" "$ROTTRANS_OUT" \
  DATASETS.NAMES apple_manifest_reid \
  DATASETS.ROOT_DIR "$REPO/data" \
  DATASETS.SPLIT_FILE "$MANIFEST" \
  DATASETS.EVAL_SPLIT normal \
  MODEL.HF_BRANCH False \
  MODEL.HF_MASK_BRANCH False || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_adafreq_if_needed || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed AdaFreq adafreq "$ADAFREQ_CONFIG" "$ADAFREQ_OUT" \
  DATASETS.NAMES apple_manifest_reid \
  DATASETS.ROOT_DIR "$REPO/data" \
  DATASETS.SPLIT_FILE "$MANIFEST" \
  DATASETS.EVAL_SPLIT normal \
  MODEL.SIE_CAMERA False \
  MODEL.SIE_VIEW False || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_hfrel_if_needed || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed "HF reliability only" rottrans "$ROT_HF_CONFIG" "$HFREL_OUT" \
  DATASETS.NAMES apple_manifest_reid \
  DATASETS.ROOT_DIR "$REPO/data" \
  DATASETS.SPLIT_FILE "$MANIFEST" \
  DATASETS.EVAL_SPLIT normal \
  MODEL.HF_BRANCH True \
  MODEL.HF_MASK_BRANCH True \
  MODEL.HF_ATTENTION_MASK_BRANCH False \
  MODEL.HF_MASK_STRATEGY frequency \
  MODEL.HF_MASK_RATIO 0.50 \
  MODEL.HF_MASK_GRID "[21, 21]" \
  MODEL.HF_ID_WEIGHT 0.05 \
  MODEL.HF_TRIPLET_WEIGHT 0.05 \
  MODEL.HF_EXTRA_WEIGHT 0.05 \
  MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
  MODEL.HF_CONSISTENCY_DETACH True \
  MODEL.HF_RELIABILITY_WEIGHTING True \
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
  MODEL.HF_RELIABILITY_GATE_MODE off \
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
  MODEL.HF_REGION_ROT_TEXTURE_MODE off || STATUS=$?; fi

write_summary || true
echo "===== WOGAN YOLO-BBOX BASELINE END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_baseline_hybrid_4090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
mkdir -p "$BASE_OUT"

echo "===== Apple baseline/hybrid START $(date '+%F %T') ====="
echo "MANIFEST=$MANIFEST"
echo "PRETRAIN=$PRETRAIN"

eval_checkpoints() {
  local METHOD="$1"
  local CONFIG="$2"
  local OUT="$3"
  for E in 10 15 20; do
    echo "===== EVAL Apple $METHOD epoch=$E START $(date '+%F %T') ====="
    cd "$REPO"
    python scripts/eval_rottrans_manifest.py \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --rottrans-root "$REPO/third_party/RotTrans" \
      --batch-size 64 \
      --device-id 0 \
      --out "$OUT/apple_normal_hard_mixed_eval_e${E}.json" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    echo "===== EVAL Apple $METHOD epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

run_baseline() {
  local OUT="$BASE_OUT/rottrans_baseline_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN Apple RotTrans baseline START $(date '+%F %T') ====="
  cd "$REPO/third_party/RotTrans"
  python train.py \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local TRAIN_STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Apple RotTrans baseline END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi
  eval_checkpoints baseline "$ROT_CONFIG" "$OUT"
}

run_hybrid() {
  local OUT="$BASE_OUT/rottrans_masked_hf_hybrid_r050_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN Apple masked-HF hybrid START $(date '+%F %T') ====="
  cd "$REPO/third_party/RotTrans"
  python train.py \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local TRAIN_STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Apple masked-HF hybrid END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi
  eval_checkpoints hybrid "$HF_CONFIG" "$OUT"
}

STATUS=0
run_baseline || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_hybrid || STATUS=$?; fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_baseline_hybrid_4090')
settings = [
    ('RotTrans', base / 'rottrans_baseline_b16_lr2e3_e20'),
    ('MaskedHF+RotTrans', base / 'rottrans_masked_hf_hybrid_r050_b16_lr2e3_e20'),
]
rows = []
for method, out in settings:
    for path in sorted(out.glob('apple_normal_hard_mixed_eval_e*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        epoch = int(path.stem.split('_e')[-1])
        for split, metrics in data['results'].items():
            rows.append({
                'dataset': 'apple350',
                'protocol': 'normal_train_normal_hard_mixed_eval',
                'method': method,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'],
                'rank1': metrics['rank1'],
                'mINP': metrics['mINP'],
                'json': str(path),
            })
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('method\tepoch\tsplit\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['method']}\t{row['epoch']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY

echo "===== Apple baseline/hybrid END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_baseline_3090
MANIFEST=$REPO/data/wogan/splits/wogan_closed_3train_1query_1gallery_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
OUT=$BASE_OUT/rottrans_b12_lr2e3_e20_seed42

mkdir -p "$OUT"

train_if_needed() {
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN Wogan RotTrans baseline START $(date '+%F %T') ====="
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
  echo "===== TRAIN Wogan RotTrans baseline END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  cd "$REPO"
  for E in 5 10 15 20; do
    local JSON="$OUT/wogan_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL Wogan RotTrans epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$ROT_CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      DATASETS.NAMES apple_manifest_reid \
      DATASETS.ROOT_DIR "$REPO/data" \
      DATASETS.SPLIT_FILE "$MANIFEST" \
      DATASETS.EVAL_SPLIT normal \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL Wogan RotTrans epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

out = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wogan_baseline_3090/rottrans_b12_lr2e3_e20_seed42')
rows = []
for path in sorted(out.glob('wogan_eval_e*.json')):
    payload = json.loads(path.read_text(encoding='utf-8'))
    epoch = int(path.stem.split('_e')[-1])
    for split, metrics in payload['results'].items():
        rows.append({
            'method': 'RotTrans',
            'epoch': epoch,
            'split': split,
            'mAP': metrics['mAP'] * 100,
            'rank1': metrics['rank1'] * 100,
            'mINP': metrics['mINP'] * 100,
            'num_query': metrics['num_query'],
            'num_gallery': metrics['num_gallery'],
        })

fields = ['method', 'epoch', 'split', 'mAP', 'rank1', 'mINP', 'num_query', 'num_gallery']
with (out / 'wogan_rottrans_summary.tsv').open('w', encoding='utf-8') as handle:
    handle.write('\t'.join(fields) + '\n')
    for row in rows:
        handle.write('\t'.join(str(row[field]) for field in fields) + '\n')

print('===== WOGAN ROTTRANS SUMMARY =====')
print((out / 'wogan_rottrans_summary.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== WOGAN ROTTRANS BASELINE START $(date '+%F %T') ====="
echo "MANIFEST=$MANIFEST"
nvidia-smi || true
train_if_needed || STATUS=$?
if [ "$STATUS" -eq 0 ]; then eval_if_needed || STATUS=$?; fi
write_summary || true
echo "===== WOGAN ROTTRANS BASELINE END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

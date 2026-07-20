#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/Baselines/tiger_clean_baselines_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml
mkdir -p "$BASE_OUT"

echo "===== Tiger clean baselines START $(date '+%F %T') ====="
echo "REPO=$REPO"
echo "MANIFEST=$MANIFEST"
echo "PRETRAIN=$PRETRAIN"

run_rottrans() {
  local OUT="$BASE_OUT/rottrans_pure_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN pure RotTrans Tiger START $(date '+%F %T') ====="
  cd "$REPO/third_party/RotTrans"
  python train.py \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT tiger \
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
  echo "===== TRAIN pure RotTrans Tiger END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi

  cd "$REPO"
  for E in 10 15 20; do
    echo "===== SELF-EVAL pure RotTrans Tiger epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$ROT_CONFIG" \
      --manifest "$MANIFEST" \
      --split tiger \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$OUT/tiger_self_eval_e${E}.json" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    echo "===== SELF-EVAL pure RotTrans Tiger epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

run_adafreq() {
  local OUT="$BASE_OUT/adafreq_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN AdaFreq Tiger START $(date '+%F %T') ====="
  cd "$REPO/third_party/AdaFreq"
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT tiger \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local TRAIN_STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN AdaFreq Tiger END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi

  cd "$REPO"
  for E in 10 15 20; do
    echo "===== SELF-EVAL AdaFreq Tiger epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework adafreq \
      --repo-root "$REPO" \
      --config-file "$ADAFREQ_CONFIG" \
      --manifest "$MANIFEST" \
      --split tiger \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$OUT/tiger_self_eval_e${E}.json" \
      MODEL.JPM True \
      MODEL.NO_MARGIN True \
      MODEL.IF_LABELSMOOTH off \
      TEST.NECK_FEAT after \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    echo "===== SELF-EVAL AdaFreq Tiger epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

STATUS=0
run_rottrans || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  run_adafreq || STATUS=$?
fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/Baselines/tiger_clean_baselines_4090')
settings = [
    ('RotTrans', base / 'rottrans_pure_b16_lr2e3_e20'),
    ('AdaFreq', base / 'adafreq_b16_lr2e3_e20'),
]
rows = []
for method, out in settings:
    for epoch in [10, 15, 20]:
        path = out / f'tiger_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'ATRW',
            'split': 'tiger',
            'method': method,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== TIGER CLEAN BASELINE SUMMARY =====')
print('method\tepoch\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('--- best by method ---')
for method in sorted({row['method'] for row in rows}):
    best = max([row for row in rows if row['method'] == method], key=lambda r: (r['mAP'], r['mINP'], r['rank1']))
    print(f"{method}\te{best['epoch']}\t{best['mAP']*100:.2f}\t{best['rank1']*100:.2f}\t{best['mINP']*100:.2f}")
PY

echo "===== Tiger clean baselines END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

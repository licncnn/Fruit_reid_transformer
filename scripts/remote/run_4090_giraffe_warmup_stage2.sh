#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage2_4090
STAGE1_OUT=$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage1_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json
SPLIT=giraffe
SEEDS=(1234 2027 3407)

mkdir -p "$BASE_OUT"

train_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_if_needed() {
  local OUT="$1"
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${SPLIT}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split "$SPLIT" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_w10() {
  local SEED="$1"
  local OUT="$BASE_OUT/GIRAFFE_L4_valid_W10_seed${SEED}_freq_r050_rrc001_b16_lr2e3_e20"
  local STAGE1_EXISTING="$STAGE1_OUT/GIRAFFE_L4_valid_W10_seed${SEED}_freq_r050_rrc001_b16_lr2e3_e20"
  if [ -d "$STAGE1_EXISTING" ] && [ ! -d "$OUT" ]; then
    echo "===== REUSE STAGE1 W10 seed=$SEED from $STAGE1_EXISTING ====="
    cp -a "$STAGE1_EXISTING" "$OUT"
  fi

  echo "===== TRAIN GIRAFFE W10 seed=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_WARMUP_MODE step \
    MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11 \
    MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11 \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN GIRAFFE W10 seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import statistics
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/giraffe_region_rot_warmup_stage2_4090')
rows = []
for out in sorted(base.glob('GIRAFFE_L4_valid_W10_seed*_e20')):
    seed = int(out.name.split('seed')[1].split('_')[0])
    for epoch in [10, 15, 20]:
        path = out / f'giraffe_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'Giraffes',
            'method': 'valid-mask W10',
            'train_seed': seed,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
best = []
for seed in sorted({row['train_seed'] for row in rows}):
    candidates = [row for row in rows if row['train_seed'] == seed]
    best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')
epoch20 = [row for row in rows if row['epoch'] == 20]
(base / 'epoch20_summary.json').write_text(json.dumps(epoch20, ensure_ascii=False, indent=2), encoding='utf-8')

def stat(metric, data):
    vals = [row[metric] * 100 for row in data]
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.pstdev(vals)

summary = {'epoch20': {}, 'best': {}}
for name, data in [('epoch20', epoch20), ('best', best)]:
    for metric in ['mAP', 'rank1', 'mINP']:
        mean, std = stat(metric, data)
        summary[name][metric] = {'mean': mean, 'std': std}
(base / 'mean_std.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== GIRAFFE WARMUP STAGE2 E20 =====')
for row in epoch20:
    print(f"seed={row['train_seed']}\te{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== GIRAFFE WARMUP STAGE2 BEST =====')
for row in best:
    print(f"seed={row['train_seed']}\te{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== GIRAFFE WARMUP STAGE2 MEAN STD =====')
for name, values in summary.items():
    print(name)
    for metric, stat in values.items():
        print(f"{metric}\t{stat['mean']:.2f}\t{stat['std']:.2f}")
PY
}

STATUS=0
echo "===== GIRAFFE WARMUP STAGE2 START $(date '+%F %T') ====="
for SEED in "${SEEDS[@]}"; do
  if [ "$STATUS" -eq 0 ]; then run_w10 "$SEED" || STATUS=$?; fi
done
write_summary || true
echo "===== GIRAFFE WARMUP STAGE2 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage1_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json
SPLIT=giraffe
SEED=2027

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
  local PREFIX="$2"
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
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
    if [ "$STATUS" -ne 0 ]; then
      return "$STATUS"
    fi
  done
}

run_warmup() {
  local LABEL="$1"
  local MODE="$2"
  local START_EPOCH="$3"
  local END_EPOCH="$4"
  local OUT="$BASE_OUT/GIRAFFE_L4_valid_${LABEL}_seed${SEED}_freq_r050_rrc001_b16_lr2e3_e20"
  echo "===== TRAIN GIRAFFE valid $LABEL seed=$SEED mode=$MODE start=$START_EPOCH end=$END_EPOCH START $(date '+%F %T') ====="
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
    MODEL.HF_REGION_ROT_WARMUP_MODE "$MODE" \
    MODEL.HF_REGION_ROT_WARMUP_START_EPOCH "$START_EPOCH" \
    MODEL.HF_REGION_ROT_WARMUP_END_EPOCH "$END_EPOCH" \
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
  echo "===== TRAIN GIRAFFE valid $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then
    return "$STATUS"
  fi
  eval_if_needed "$OUT" "$SPLIT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/giraffe_region_rot_warmup_stage1_4090')
baseline_paths = {
    'W0-original': Path('/root/Fruit_reid_transformer/outputs/RotTrans/final_main_repeats_4090/GIRAFFE_L4_hf_valid_seed2027_freq_r050_rrc001_validTrue_b16_lr2e3_e20'),
}
rows = []

def add_dir(label, out):
    for epoch in [10, 15, 20]:
        path = out / f'giraffe_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'Giraffes',
            'method': label,
            'train_seed': 2027,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })

for label, out in baseline_paths.items():
    add_dir(label, out)

for out in sorted(base.glob('GIRAFFE_L4_valid_*_e20')):
    name = out.name
    if '_W5_' in name:
        label = 'W5-step-start6'
    elif '_W10_' in name:
        label = 'W10-step-start11'
    elif '_WL_' in name:
        label = 'WL-linear-start11-end20'
    else:
        label = out.name
    add_dir(label, out)

base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
best = []
for label in sorted({row['method'] for row in rows}):
    candidates = [row for row in rows if row['method'] == label]
    if candidates:
        best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== GIRAFFE WARMUP STAGE1 BEST SUMMARY =====')
print('method\tepoch\tmAP\tRank-1\tmINP')
for row in best:
    print(f"{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== GIRAFFE WARMUP STAGE1 E20 SUMMARY =====')
for row in [r for r in rows if r['epoch'] == 20]:
    print(f"{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== GIRAFFE WARMUP STAGE1 START $(date '+%F %T') ====="
run_warmup W5 step 6 6 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_warmup W10 step 11 11 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_warmup WL linear 11 20 || STATUS=$?; fi
write_summary || true
echo "===== GIRAFFE WARMUP STAGE1 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

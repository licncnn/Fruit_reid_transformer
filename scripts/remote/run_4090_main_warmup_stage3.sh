#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/main_warmup_stage3_4090
FINAL_REPEATS_OUT=$REPO/outputs/RotTrans/final_main_repeats_4090
GIRAFFE_WARMUP_OUT=$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage2_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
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
  local MANIFEST="$1"
  local SPLIT="$2"
  local OUT="$3"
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
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L5_valid_W10_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20"
  local GIRAFFE_EXISTING="$GIRAFFE_WARMUP_OUT/GIRAFFE_L4_valid_W10_seed${SEED}_freq_r050_rrc001_b16_lr2e3_e20"
  if [ "$TAG" = "GIRAFFE" ] && [ -d "$GIRAFFE_EXISTING" ] && [ ! -d "$OUT" ]; then
    echo "===== REUSE GIRAFFE W10 from $GIRAFFE_EXISTING ====="
    cp -a "$GIRAFFE_EXISTING" "$OUT"
  fi

  echo "===== TRAIN $TAG valid-mask W10 seed=$SEED START $(date '+%F %T') ====="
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
  echo "===== TRAIN $TAG valid-mask W10 seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/main_warmup_stage3_4090'
final_repeats = repo / 'outputs/RotTrans/final_main_repeats_4090'
datasets = {
    'PANDA': 'panda',
    'TIGER': 'tiger',
    'ZEBRA': 'zebra',
    'GIRAFFE': 'giraffe',
}
baseline_patterns = {
    'RotTrans': '{tag}_L0_rottrans_seed2027_b16_lr2e3_e20',
    'HF no region': '{tag}_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20',
    'valid-mask original': '{tag}_L4_hf_valid_seed2027_freq_r050_rrc001_validTrue_b16_lr2e3_e20',
}
rows = []

def add_row(tag, split, method, out, epoch):
    path = out / f'{split}_self_eval_e{epoch}.json'
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    rows.append({
        'dataset': tag,
        'split': split,
        'method': method,
        'train_seed': 2027,
        'epoch': epoch,
        'mAP': m['mAP'],
        'rank1': m['rank1'],
        'mINP': m['mINP'],
        'json': str(path),
    })

for tag, split in datasets.items():
    for method, pattern in baseline_patterns.items():
        out = final_repeats / pattern.format(tag=tag)
        for epoch in [10, 15, 20]:
            add_row(tag, split, method, out, epoch)
    w10 = base / f'{tag}_L5_valid_W10_seed2027_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20'
    for epoch in [10, 15, 20]:
        add_row(tag, split, 'valid-mask W10', w10, epoch)

base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
epoch20 = [row for row in rows if row['epoch'] == 20]
(base / 'epoch20_summary.json').write_text(json.dumps(epoch20, ensure_ascii=False, indent=2), encoding='utf-8')
best = []
for tag in datasets:
    for method in ['RotTrans', 'HF no region', 'valid-mask original', 'valid-mask W10']:
        candidates = [row for row in rows if row['dataset'] == tag and row['method'] == method]
        if candidates:
            best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== MAIN WARMUP STAGE3 E20 =====')
print('dataset\tmethod\tepoch\tmAP\tRank-1\tmINP')
for row in epoch20:
    print(f"{row['dataset']}\t{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== MAIN WARMUP STAGE3 BEST =====')
print('dataset\tmethod\tepoch\tmAP\tRank-1\tmINP')
for row in best:
    print(f"{row['dataset']}\t{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== MAIN WARMUP STAGE3 START $(date '+%F %T') ====="
run_w10 PANDA panda "$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json" || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_w10 TIGER tiger "$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_w10 ZEBRA zebra "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_w10 GIRAFFE giraffe "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" || STATUS=$?; fi
write_summary || true
echo "===== MAIN WARMUP STAGE3 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

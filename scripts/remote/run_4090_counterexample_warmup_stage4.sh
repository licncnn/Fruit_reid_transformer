#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/counterexample_warmup_stage4_4090
KAGGLE_OUT=$REPO/outputs/RotTrans/kaggle_followup_species_pack_4090
LEOPARD_OUT=$REPO/outputs/RotTrans/leopard_verification_pack_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
SEED=1234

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
base = repo / 'outputs/RotTrans/counterexample_warmup_stage4_4090'
sources = {
    'SEAL': {
        'split': 'seal',
        'baseline_base': repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090',
        'baseline_prefix': 'SEAL',
    },
    'KLEOPARD': {
        'split': 'leopard_kaggle',
        'baseline_base': repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090',
        'baseline_prefix': 'KLEOPARD',
    },
    'LEOPARD': {
        'split': 'leopard',
        'baseline_base': repo / 'outputs/RotTrans/leopard_verification_pack_4090',
        'baseline_prefix': '',
    },
}
baseline_methods = [
    ('AdaFreq', 'L1', 'adafreq'),
    ('HF no region', 'L2', 'hf_no_region'),
    ('valid-mask original', 'L4', 'hf_valid'),
]
rows = []

def add(path, dataset, split, method, epoch):
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    rows.append({
        'dataset': dataset,
        'split': split,
        'method': method,
        'epoch': epoch,
        'mAP': m['mAP'],
        'rank1': m['rank1'],
        'mINP': m['mINP'],
        'json': str(path),
    })

for dataset, info in sources.items():
    split = info['split']
    for method, exp, label in baseline_methods:
        if dataset == 'LEOPARD':
            out = info['baseline_base'] / f'{exp}_{label}_b16_lr2e3_e20'
            if exp in {'L2', 'L4'}:
                suffix = 'rrc00_validFalse' if exp == 'L2' else 'rrc001_validTrue'
                out = info['baseline_base'] / f'{exp}_{label}_freq_r050_{suffix}_b16_lr2e3_e20'
        else:
            out = info['baseline_base'] / f"{info['baseline_prefix']}_{exp}_{label}_b16_lr2e3_e20"
            if exp in {'L2', 'L4'}:
                suffix = 'rrc00_validFalse' if exp == 'L2' else 'rrc001_validTrue'
                out = info['baseline_base'] / f"{info['baseline_prefix']}_{exp}_{label}_freq_r050_{suffix}_b16_lr2e3_e20"
        for epoch in [10, 15, 20]:
            add(out / f'{split}_self_eval_e{epoch}.json', dataset, split, method, epoch)
    w10 = base / f'{dataset}_L5_valid_W10_seed1234_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20'
    for epoch in [10, 15, 20]:
        add(w10 / f'{split}_self_eval_e{epoch}.json', dataset, split, 'valid-mask W10', epoch)

base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
epoch20 = [row for row in rows if row['epoch'] == 20]
(base / 'epoch20_summary.json').write_text(json.dumps(epoch20, ensure_ascii=False, indent=2), encoding='utf-8')
best = []
for dataset in sources:
    for method in ['AdaFreq', 'HF no region', 'valid-mask original', 'valid-mask W10']:
        candidates = [row for row in rows if row['dataset'] == dataset and row['method'] == method]
        if candidates:
            best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== COUNTEREXAMPLE WARMUP STAGE4 BEST =====')
print('dataset\tmethod\tepoch\tmAP\tRank-1\tmINP')
for row in best:
    print(f"{row['dataset']}\t{row['method']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== COUNTEREXAMPLE WARMUP STAGE4 START $(date '+%F %T') ====="
run_w10 SEAL seal "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_w10 KLEOPARD leopard_kaggle "$REPO/data/adafreq_wildlife/manifests/kaggle_leopardid2022_seed42_self_removal.json" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ] && [ -f "$REPO/data/adafreq_wildlife/manifests/leopardid2022_seed42_linux_self_removal.json" ]; then
  run_w10 LEOPARD leopard "$REPO/data/adafreq_wildlife/manifests/leopardid2022_seed42_linux_self_removal.json" || STATUS=$?
fi
write_summary || true
echo "===== COUNTEREXAMPLE WARMUP STAGE4 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/texture_aware_stage6_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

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
      --config-file "$HF_CONFIG" \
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

run_texture_method() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local TRAIN_SEED="$4"
  local EXP="$5"
  local LABEL="$6"
  local TEXTURE_MODE="$7"
  local RETENTION="$8"
  local CONNECTIVITY="$9"

  local RET_TAG=${RETENTION/./}
  local CONN_TAG=${CONNECTIVITY/./}
  local OUT="$BASE_OUT/${TAG}_${EXP}_${LABEL}_seed${TRAIN_SEED}_freq_r050_rrc001_validTrue_warmstep_texture${TEXTURE_MODE}_ret${RET_TAG}_conn${CONN_TAG}_b16_lr2e3_e20"

  echo "===== TRAIN $TAG $EXP $LABEL seed=$TRAIN_SEED texture=$TEXTURE_MODE ret=$RETENTION conn=$CONNECTIVITY START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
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
    MODEL.HF_REGION_ROT_TEXTURE_MODE "$TEXTURE_MODE" \
    MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH "$RETENTION" \
    MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH "$CONNECTIVITY" \
    MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True \
    SOLVER.SEED "$TRAIN_SEED" \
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
  echo "===== TRAIN $TAG $EXP $LABEL seed=$TRAIN_SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

json_metric_row() {
  local DATASET="$1"
  local SPLIT="$2"
  local METHOD="$3"
  local SEED="$4"
  local OUT="$5"
  local EPOCH="$6"
  local JSON="$OUT/${SPLIT}_self_eval_e${EPOCH}.json"
  if [ ! -f "$JSON" ]; then
    return 0
  fi
  python - "$DATASET" "$SPLIT" "$METHOD" "$SEED" "$EPOCH" "$JSON" <<'PY'
import json
import sys
dataset, split, method, seed, epoch, path = sys.argv[1:]
data = json.loads(open(path, encoding="utf-8").read())
m = data["metrics"]
print(json.dumps({
    "dataset": dataset,
    "split": split,
    "method": method,
    "train_seed": int(seed) if seed else None,
    "epoch": int(epoch),
    "mAP": m["mAP"],
    "rank1": m["rank1"],
    "mINP": m["mINP"],
    "json": path,
}, ensure_ascii=False))
PY
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/texture_aware_stage6_4090'
main = repo / 'outputs/RotTrans/final_main_repeats_4090'
main_w10 = repo / 'outputs/RotTrans/main_warmup_stage3_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'
leopard = repo / 'outputs/RotTrans/leopard_verification_pack_4090'
counter = repo / 'outputs/RotTrans/counterexample_warmup_stage4_4090'

datasets = {
    'GIRAFFE': {
        'split': 'giraffe',
        'seed': 2027,
        'baseline_base': main,
        'baseline_prefix': 'GIRAFFE',
        'w10': main_w10 / 'GIRAFFE_L5_valid_W10_seed2027_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
    'KLEOPARD': {
        'split': 'leopard_kaggle',
        'seed': 1234,
        'baseline_base': kaggle,
        'baseline_prefix': 'KLEOPARD',
        'w10': counter / 'KLEOPARD_L5_valid_W10_seed1234_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
    'ZEBRA': {
        'split': 'zebra',
        'seed': 2027,
        'baseline_base': main,
        'baseline_prefix': 'ZEBRA',
        'w10': main_w10 / 'ZEBRA_L5_valid_W10_seed2027_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
    'PANDA': {
        'split': 'panda',
        'seed': 2027,
        'baseline_base': main,
        'baseline_prefix': 'PANDA',
        'w10': main_w10 / 'PANDA_L5_valid_W10_seed2027_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
    'SEAL': {
        'split': 'seal',
        'seed': 1234,
        'baseline_base': kaggle,
        'baseline_prefix': 'SEAL',
        'w10': counter / 'SEAL_L5_valid_W10_seed1234_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
    'LEOPARD': {
        'split': 'leopard',
        'seed': 1234,
        'baseline_base': leopard,
        'baseline_prefix': '',
        'w10': counter / 'LEOPARD_L5_valid_W10_seed1234_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20',
    },
}

def metric_row(dataset, split, method, seed, out, epoch):
    path = out / f'{split}_self_eval_e{epoch}.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    return {
        'dataset': dataset,
        'split': split,
        'method': method,
        'train_seed': seed,
        'epoch': epoch,
        'mAP': m['mAP'],
        'rank1': m['rank1'],
        'mINP': m['mINP'],
        'json': str(path),
    }

def baseline_out(dataset, info, exp, label):
    prefix = info['baseline_prefix']
    source = info['baseline_base']
    seed = info['seed']
    if source == main:
        if exp == 'L0':
            return source / f'{prefix}_{exp}_rottrans_seed{seed}_b16_lr2e3_e20'
        if exp == 'L1':
            return source / f'{prefix}_{exp}_{label}_seed{seed}_b16_lr2e3_e20'
        suffix = 'rrc00_validFalse' if exp == 'L2' else 'rrc001_validTrue'
        return source / f'{prefix}_{exp}_{label}_seed{seed}_freq_r050_{suffix}_b16_lr2e3_e20'
    if source == leopard:
        if exp == 'L0':
            return source / f'{exp}_rottrans_pure_b16_lr2e3_e20'
        if exp == 'L1':
            return source / f'{exp}_{label}_b16_lr2e3_e20'
        suffix = 'rrc00_validFalse' if exp == 'L2' else 'rrc001_validTrue'
        return source / f'{exp}_{label}_freq_r050_{suffix}_b16_lr2e3_e20'
    if exp == 'L0':
        return source / f'{prefix}_{exp}_rottrans_pure_b16_lr2e3_e20'
    if exp == 'L1':
        return source / f'{prefix}_{exp}_{label}_b16_lr2e3_e20'
    suffix = 'rrc00_validFalse' if exp == 'L2' else 'rrc001_validTrue'
    return source / f'{prefix}_{exp}_{label}_freq_r050_{suffix}_b16_lr2e3_e20'

baseline_methods = [
    ('RotTrans', 'L0', 'rottrans'),
    ('AdaFreq', 'L1', 'adafreq'),
    ('HF no region', 'L2', 'hf_no_region'),
    ('valid-mask original', 'L4', 'hf_valid'),
]
rows = []
for dataset, info in datasets.items():
    split = info['split']
    seed = info['seed']
    for method, exp, label in baseline_methods:
        out = baseline_out(dataset, info, exp, label)
        for epoch in [10, 15, 20]:
            row = metric_row(dataset, split, method, seed, out, epoch)
            if row:
                rows.append(row)
    for epoch in [10, 15, 20]:
        row = metric_row(dataset, split, 'valid-mask W10', seed, info['w10'], epoch)
        if row:
            rows.append(row)
    for method, exp, label in [
        ('texture switch', 'L6', 'texture_switch'),
        ('texture soft', 'L7', 'texture_soft'),
    ]:
        out = base / f'{dataset}_{exp}_{label}_seed{seed}_freq_r050_rrc001_validTrue_warmstep_texture{method.split()[-1]}_ret075_conn020_b16_lr2e3_e20'
        for epoch in [10, 15, 20]:
            row = metric_row(dataset, split, method, seed, out, epoch)
            if row:
                rows.append(row)

base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
best = []
for dataset in datasets:
    for method in [
        'RotTrans',
        'AdaFreq',
        'HF no region',
        'valid-mask original',
        'valid-mask W10',
        'texture switch',
        'texture soft',
    ]:
        candidates = [row for row in rows if row['dataset'] == dataset and row['method'] == method]
        if candidates:
            best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

avg = []
for method in [
    'RotTrans',
    'AdaFreq',
    'HF no region',
    'valid-mask original',
    'valid-mask W10',
    'texture switch',
    'texture soft',
]:
    candidates = [row for row in best if row['method'] == method]
    if candidates:
        avg.append({
            'method': method,
            'datasets': len(candidates),
            'mAP': sum(row['mAP'] for row in candidates) / len(candidates),
            'rank1': sum(row['rank1'] for row in candidates) / len(candidates),
            'mINP': sum(row['mINP'] for row in candidates) / len(candidates),
        })
(base / 'average_best_summary.json').write_text(json.dumps(avg, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== TEXTURE-AWARE STAGE6 BEST =====')
print('dataset\tmethod\tseed\tepoch\tmAP\tRank-1\tmINP')
for row in best:
    print(f"{row['dataset']}\t{row['method']}\t{row['train_seed']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== TEXTURE-AWARE STAGE6 AVERAGE BEST =====')
print('method\tdatasets\tmAP\tRank-1\tmINP')
for row in avg:
    print(f"{row['method']}\t{row['datasets']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

run_dataset() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local STATUS=0
  echo "===== DATASET $TAG START split=$SPLIT seed=$SEED manifest=$MANIFEST $(date '+%F %T') ====="
  if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: manifest missing: $MANIFEST" >&2
    return 1
  fi
  run_texture_method "$TAG" "$SPLIT" "$MANIFEST" "$SEED" L6 texture_switch switch 0.75 0.20 || STATUS=$?
  write_summary || true
  if [ "$STATUS" -eq 0 ]; then
    run_texture_method "$TAG" "$SPLIT" "$MANIFEST" "$SEED" L7 texture_soft soft 0.75 0.20 || STATUS=$?
    write_summary || true
  fi
  echo "===== DATASET $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

STATUS=0
echo "===== TEXTURE-AWARE STAGE6 START $(date '+%F %T') ====="
write_summary || true

run_dataset GIRAFFE giraffe "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" 2027 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_dataset KLEOPARD leopard_kaggle "$REPO/data/adafreq_wildlife/manifests/kaggle_leopardid2022_seed42_self_removal.json" 1234 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset ZEBRA zebra "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset PANDA panda "$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset SEAL seal "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" 1234 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset LEOPARD leopard "$REPO/data/adafreq_wildlife/manifests/leopardid2022_seed42_linux_self_removal.json" 1234 || STATUS=$?; fi

write_summary || true
echo "===== TEXTURE-AWARE STAGE6 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wildlife_hf_reliability_5seed_stage20}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
DATASETS_STR=${DATASETS:-"ZEBRA SEAL"}
SEEDS_STR=${SEEDS:-"42 777"}
WAIT_FOR_WOGAN=${WAIT_FOR_WOGAN:-0}

mkdir -p "$BASE_OUT"

manifest_for_dataset() {
  case "$1" in
    ZEBRA) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" ;;
    SEAL) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" ;;
    GIRAFFE) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" ;;
    *) echo "UNKNOWN_DATASET_$1" ;;
  esac
}

split_for_dataset() {
  case "$1" in
    ZEBRA) echo zebra ;;
    SEAL) echo seal ;;
    GIRAFFE) echo giraffe ;;
    *) echo unknown ;;
  esac
}

wait_for_wogan_if_requested() {
  if [ "$WAIT_FOR_WOGAN" != "1" ]; then
    return 0
  fi
  while pgrep -af 'run_wogan_open_set_multiseed_stage19.sh' | grep -v grep >/dev/null; do
    echo "===== WAIT wildlife stage20: Wogan stage19 still running $(date '+%F %T') ====="
    pgrep -af 'run_wogan_open_set_multiseed_stage19.sh' | grep -v grep || true
    sleep 120
  done
}

train_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_if_needed() {
  local MANIFEST="$1"
  local SPLIT="$2"
  local OUT="$3"
  cd "$REPO" || return 1
  for E in 10 15 20; do
    local JSON="$OUT/${SPLIT}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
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

common_train_opts() {
  local MANIFEST="$1"
  local SPLIT="$2"
  local SEED="$3"
  echo \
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
    MODEL.HF_MASK_GRID "[21,21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK False \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32
}

run_hf_no_region() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local OUT="$BASE_OUT/${TAG}_S1_hf_no_region_seed${SEED}_freq_r050_rrc00_validFalse_b16_lr2e3_e20"
  echo "===== TRAIN $TAG HF no region seed=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SPLIT" "$SEED") \
    MODEL.HF_RELIABILITY_WEIGHTING False \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG HF no region seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

run_hf_reliability_only() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local OUT="$BASE_OUT/${TAG}_A1_hf_reliability_only_seed${SEED}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20"
  echo "===== TRAIN $TAG HF reliability only seed=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SPLIT" "$SEED") \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG HF reliability only seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE20_OUT="$BASE_OUT" STAGE20_DATASETS="$DATASETS_STR" python - <<'PY'
import json
import math
import os
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = Path(os.environ['STAGE20_OUT'])
datasets = [x for x in os.environ.get('STAGE20_DATASETS', 'ZEBRA SEAL').split() if x]
seeds = [1234, 2027, 3407, 42, 777]
split_by_dataset = {'ZEBRA': 'zebra', 'SEAL': 'seal', 'GIRAFFE': 'giraffe'}

stage10 = repo / 'outputs/RotTrans/hf_reliability_stability_stage10_4090'
stage9 = repo / 'outputs/RotTrans/dual_reliability_multiseed_ablation_stage9_4090'
final_main = repo / 'outputs/RotTrans/final_main_repeats_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'

def candidate_dirs(dataset, method, seed):
    dirs = []
    if method == 'HF no region':
        dirs.append(base / f'{dataset}_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
        dirs.append(stage10 / f'{dataset}_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
        dirs.append(stage9 / f'{dataset}_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
        dirs.append(final_main / f'{dataset}_L2_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
        if dataset == 'SEAL' and seed == 1234:
            dirs.append(kaggle / 'SEAL_L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
        if dataset == 'ZEBRA' and seed == 2027:
            dirs.append(final_main / 'ZEBRA_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20')
    else:
        dirs.append(base / f'{dataset}_A1_hf_reliability_only_seed{seed}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20')
        dirs.append(stage10 / f'{dataset}_A1_hf_reliability_only_seed{seed}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20')
        dirs.append(stage9 / f'{dataset}_A1_hf_reliability_only_seed{seed}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20')
    return dirs

def read_best(dataset, method, seed):
    split = split_by_dataset[dataset]
    rows = []
    for out in candidate_dirs(dataset, method, seed):
        for epoch in (10, 15, 20):
            path = out / f'{split}_self_eval_e{epoch}.json'
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            m = data['metrics']
            rows.append({
                'dataset': dataset,
                'method': method,
                'seed': seed,
                'epoch': epoch,
                'mAP': float(m['mAP']) * 100.0,
                'rank1': float(m['rank1']) * 100.0,
                'mINP': float(m['mINP']) * 100.0,
                'json': str(path),
            })
    if not rows:
        return None
    return max(rows, key=lambda r: (r['mAP'], r['mINP'], r['rank1']))

def mean(values):
    values = list(values)
    return sum(values) / len(values)

def std(values):
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))

rows = []
for dataset in datasets:
    for seed in seeds:
        for method in ('HF no region', 'HF reliability only'):
            row = read_best(dataset, method, seed)
            if row:
                rows.append(row)
            else:
                rows.append({
                    'dataset': dataset,
                    'method': method,
                    'seed': seed,
                    'epoch': '',
                    'mAP': '',
                    'rank1': '',
                    'mINP': '',
                    'json': 'MISSING',
                })

base.mkdir(parents=True, exist_ok=True)
row_fields = ['dataset', 'method', 'seed', 'epoch', 'mAP', 'rank1', 'mINP', 'json']
with (base / 'wildlife_hf_reliability_5seed_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(row_fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(k, '')) for k in row_fields) + '\n')

stats = []
for dataset in datasets:
    for method in ('HF no region', 'HF reliability only'):
        vals = [r for r in rows if r['dataset'] == dataset and r['method'] == method and isinstance(r.get('mAP'), float)]
        if not vals:
            continue
        stats.append({
            'dataset': dataset,
            'method': method,
            'n': len(vals),
            'seeds': ','.join(str(r['seed']) for r in vals),
            'mAP_mean': mean(r['mAP'] for r in vals),
            'mAP_std': std(r['mAP'] for r in vals),
            'rank1_mean': mean(r['rank1'] for r in vals),
            'rank1_std': std(r['rank1'] for r in vals),
            'mINP_mean': mean(r['mINP'] for r in vals),
            'mINP_std': std(r['mINP'] for r in vals),
        })

stat_fields = ['dataset', 'method', 'n', 'seeds', 'mAP_mean', 'mAP_std', 'rank1_mean', 'rank1_std', 'mINP_mean', 'mINP_std']
with (base / 'wildlife_hf_reliability_5seed_mean_std.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(stat_fields) + '\n')
    for row in stats:
        f.write('\t'.join(str(row.get(k, '')) for k in stat_fields) + '\n')

print((base / 'wildlife_hf_reliability_5seed_rows.tsv').read_text(encoding='utf-8'))
print((base / 'wildlife_hf_reliability_5seed_mean_std.tsv').read_text(encoding='utf-8'))
PY
}

run_dataset_seed() {
  local DATASET="$1"
  local SEED="$2"
  local SPLIT
  local MANIFEST
  SPLIT=$(split_for_dataset "$DATASET")
  MANIFEST=$(manifest_for_dataset "$DATASET")
  if [ ! -f "$MANIFEST" ]; then
    echo "Missing manifest: $MANIFEST" >&2
    return 1
  fi
  run_hf_no_region "$DATASET" "$SPLIT" "$MANIFEST" "$SEED" || return 1
  write_summary || true
  run_hf_reliability_only "$DATASET" "$SPLIT" "$MANIFEST" "$SEED" || return 1
  write_summary || true
}

main() {
  wait_for_wogan_if_requested
  local STATUS=0
  echo "===== WILDLIFE HF RELIABILITY 5SEED STAGE20 START $(date '+%F %T') ====="
  write_summary || true
  for DATASET in $DATASETS_STR; do
    for SEED in $SEEDS_STR; do
      echo "===== STAGE20 DATASET=$DATASET SEED=$SEED START $(date '+%F %T') ====="
      run_dataset_seed "$DATASET" "$SEED" || STATUS=$?
      if [ "$STATUS" -ne 0 ]; then
        break 2
      fi
      echo "===== STAGE20 DATASET=$DATASET SEED=$SEED END $(date '+%F %T') ====="
    done
  done
  write_summary || true
  echo "===== WILDLIFE HF RELIABILITY 5SEED STAGE20 END status=$STATUS $(date '+%F %T') ====="
  exit "$STATUS"
}

main "$@"

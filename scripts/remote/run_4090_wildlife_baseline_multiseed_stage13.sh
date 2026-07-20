#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wildlife_baseline_multiseed_stage13_4090
STAGE12_OUT=$REPO/outputs/RotTrans/wildlife_final_tables_stage12_4090
FINAL_MAIN=$REPO/outputs/RotTrans/final_main_repeats_4090
KAGGLE=$REPO/outputs/RotTrans/kaggle_followup_species_pack_4090

PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

GIRAFFE_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json
ZEBRA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json
PANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json
SEAL_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json

mkdir -p "$BASE_OUT"

wait_for_stage12() {
  local PID_FILE="$STAGE12_OUT/stage12.pid"
  if [ ! -f "$PID_FILE" ]; then
    echo "===== no stage12 pid file, continue $(date '+%F %T') ====="
    return 0
  fi
  local PID
  PID=$(cat "$PID_FILE" 2>/dev/null || true)
  if [ -z "$PID" ]; then
    echo "===== empty stage12 pid file, continue $(date '+%F %T') ====="
    return 0
  fi
  while ps -p "$PID" >/dev/null 2>&1; do
    echo "===== waiting for stage12 pid=$PID $(date '+%F %T') ====="
    sleep 300
  done
  echo "===== stage12 pid=$PID finished $(date '+%F %T') ====="
}

train_rot_if_needed() {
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

train_ada_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_self_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local MANIFEST="$3"
  local SPLIT="$4"
  local OUT="$5"
  local PREFIX="$6"
  shift 6
  local EXTRA_OPTS=("$@")
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split "$SPLIT" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "${EXTRA_OPTS[@]}" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

existing_dir_for() {
  local TAG="$1"
  local METHOD="$2"
  local SEED="$3"
  if [ "$SEED" = "2027" ]; then
    case "$TAG:$METHOD" in
      GIRAFFE:rottrans) echo "$FINAL_MAIN/GIRAFFE_L0_rottrans_seed2027_b16_lr2e3_e20"; return 0 ;;
      GIRAFFE:adafreq) echo "$FINAL_MAIN/GIRAFFE_L1_adafreq_seed2027_b16_lr2e3_e20"; return 0 ;;
      ZEBRA:rottrans) echo "$FINAL_MAIN/ZEBRA_L0_rottrans_seed2027_b16_lr2e3_e20"; return 0 ;;
      ZEBRA:adafreq) echo "$FINAL_MAIN/ZEBRA_L1_adafreq_seed2027_b16_lr2e3_e20"; return 0 ;;
      PANDA:rottrans) echo "$FINAL_MAIN/PANDA_L0_rottrans_seed2027_b16_lr2e3_e20"; return 0 ;;
      PANDA:adafreq) echo "$FINAL_MAIN/PANDA_L1_adafreq_seed2027_b16_lr2e3_e20"; return 0 ;;
    esac
  fi
  if [ "$SEED" = "1234" ]; then
    case "$TAG:$METHOD" in
      SEAL:rottrans) echo "$KAGGLE/SEAL_L0_rottrans_pure_b16_lr2e3_e20"; return 0 ;;
      SEAL:adafreq) echo "$KAGGLE/SEAL_L1_adafreq_b16_lr2e3_e20"; return 0 ;;
    esac
  fi
  return 1
}

run_rottrans() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local EXISTING
  EXISTING=$(existing_dir_for "$TAG" rottrans "$SEED" || true)
  if [ -n "$EXISTING" ] && [ -f "$EXISTING/transformer_20.pth" ]; then
    echo "===== REUSE $TAG RotTrans seed=$SEED existing=$EXISTING ====="
    eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$EXISTING" "$SPLIT"
    return $?
  fi

  local OUT="$BASE_OUT/${TAG}_L0_rottrans_seed${SEED}_b16_lr2e3_e20"
  echo "===== TRAIN $TAG L0 RotTrans seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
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
  echo "===== TRAIN $TAG L0 RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_adafreq() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local EXISTING
  EXISTING=$(existing_dir_for "$TAG" adafreq "$SEED" || true)
  if [ -n "$EXISTING" ] && [ -f "$EXISTING/transformer_20.pth" ]; then
    echo "===== REUSE $TAG AdaFreq seed=$SEED existing=$EXISTING ====="
    eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$EXISTING" "$SPLIT" \
      MODEL.JPM True \
      MODEL.NO_MARGIN True \
      MODEL.IF_LABELSMOOTH off \
      TEST.NECK_FEAT after
    return $?
  fi

  local OUT="$BASE_OUT/${TAG}_L1_adafreq_seed${SEED}_b16_lr2e3_e20"
  echo "===== TRAIN $TAG L1 AdaFreq seed=$SEED START $(date '+%F %T') ====="
  train_ada_if_needed "$OUT" \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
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
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG L1 AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    TEST.NECK_FEAT after
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import math
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/wildlife_baseline_multiseed_stage13_4090'
final_main = repo / 'outputs/RotTrans/final_main_repeats_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'

datasets = {
    'GIRAFFE': 'giraffe',
    'ZEBRA': 'zebra',
    'PANDA': 'panda',
    'SEAL': 'seal',
}
methods = ['RotTrans', 'AdaFreq']
seeds = [1234, 2027, 3407]

def candidate_dirs(tag, method, seed):
    dirs = []
    if method == 'RotTrans':
        dirs.append(base / f'{tag}_L0_rottrans_seed{seed}_b16_lr2e3_e20')
        if seed == 2027 and tag in ['GIRAFFE', 'ZEBRA', 'PANDA']:
            dirs.append(final_main / f'{tag}_L0_rottrans_seed2027_b16_lr2e3_e20')
        if seed == 1234 and tag == 'SEAL':
            dirs.append(kaggle / 'SEAL_L0_rottrans_pure_b16_lr2e3_e20')
    else:
        dirs.append(base / f'{tag}_L1_adafreq_seed{seed}_b16_lr2e3_e20')
        if seed == 2027 and tag in ['GIRAFFE', 'ZEBRA', 'PANDA']:
            dirs.append(final_main / f'{tag}_L1_adafreq_seed2027_b16_lr2e3_e20')
        if seed == 1234 and tag == 'SEAL':
            dirs.append(kaggle / 'SEAL_L1_adafreq_b16_lr2e3_e20')
    return dirs

def read_best(tag, split, method, seed):
    rows = []
    for directory in candidate_dirs(tag, method, seed):
        for epoch in [10, 15, 20]:
            path = directory / f'{split}_self_eval_e{epoch}.json'
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            metrics = data['metrics']
            rows.append({
                'dataset': tag,
                'method': method,
                'seed': seed,
                'epoch': epoch,
                'mAP': metrics['mAP'] * 100,
                'rank1': metrics['rank1'] * 100,
                'mINP': metrics['mINP'] * 100,
                'json': str(path),
            })
    if not rows:
        return None
    return max(rows, key=lambda r: (r['mAP'], r['mINP'], r['rank1']))

def mean_std(values):
    values = list(values)
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)

rows = []
missing = []
for tag, split in datasets.items():
    for method in methods:
        for seed in seeds:
            row = read_best(tag, split, method, seed)
            if row is None:
                missing.append((tag, method, seed))
            else:
                rows.append(row)

with (base / 'baseline_multiseed_by_seed.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tseed\tepoch\tmAP\tRank1\tmINP\tjson\n')
    for row in sorted(rows, key=lambda r: (r['dataset'], r['method'], r['seed'])):
        f.write(f"{row['dataset']}\t{row['method']}\t{row['seed']}\t{row['epoch']}\t{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\t{row['json']}\n")

with (base / 'baseline_multiseed_mean_std.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tn\tseeds\tmAP_mean\tmAP_std\tRank1_mean\tRank1_std\tmINP_mean\tmINP_std\n')
    for tag in datasets:
        for method in methods:
            selected = [r for r in rows if r['dataset'] == tag and r['method'] == method]
            if not selected:
                f.write(f'{tag}\t{method}\tMISSING\n')
                continue
            m1, s1 = mean_std([r['mAP'] for r in selected])
            m2, s2 = mean_std([r['rank1'] for r in selected])
            m3, s3 = mean_std([r['mINP'] for r in selected])
            seed_text = ','.join(str(r['seed']) for r in sorted(selected, key=lambda r: r['seed']))
            f.write(f'{tag}\t{method}\t{len(selected)}\t{seed_text}\t{m1:.2f}\t{s1:.2f}\t{m2:.2f}\t{s2:.2f}\t{m3:.2f}\t{s3:.2f}\n')

with (base / 'baseline_multiseed_missing.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tseed\n')
    for tag, method, seed in missing:
        f.write(f'{tag}\t{method}\t{seed}\n')

print('===== BASELINE MULTISEED BY SEED =====')
print((base / 'baseline_multiseed_by_seed.tsv').read_text(encoding='utf-8'))
print('===== BASELINE MULTISEED MEAN STD =====')
print((base / 'baseline_multiseed_mean_std.tsv').read_text(encoding='utf-8'))
print('===== BASELINE MULTISEED MISSING =====')
print((base / 'baseline_multiseed_missing.tsv').read_text(encoding='utf-8'))
PY
}

run_one_dataset_seed() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local STATUS=0
  echo "===== BASELINE PACK $TAG seed=$SEED START $(date '+%F %T') ====="
  run_rottrans "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then run_adafreq "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || STATUS=$?; fi
  write_summary || true
  echo "===== BASELINE PACK $TAG seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

STATUS=0
{
  echo "===== WILDLIFE BASELINE MULTISEED STAGE13 START $(date '+%F %T') ====="
  wait_for_stage12
  for SEED in 1234 2027 3407; do
    if [ "$STATUS" -eq 0 ]; then run_one_dataset_seed GIRAFFE giraffe "$GIRAFFE_MANIFEST" "$SEED" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then run_one_dataset_seed ZEBRA zebra "$ZEBRA_MANIFEST" "$SEED" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then run_one_dataset_seed PANDA panda "$PANDA_MANIFEST" "$SEED" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then run_one_dataset_seed SEAL seal "$SEAL_MANIFEST" "$SEED" || STATUS=$?; fi
  done
  write_summary || STATUS=$?
  echo "===== WILDLIFE BASELINE MULTISEED STAGE13 END status=$STATUS $(date '+%F %T') ====="
} 2>&1 | tee "$BASE_OUT/nohup.log"

exit "$STATUS"

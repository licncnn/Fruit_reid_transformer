#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/final_main_repeats_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

mkdir -p "$BASE_OUT"

if [ "${TRAIN_SEEDS_OVERRIDE:-}" != "" ]; then
  # Space-separated list, for example: TRAIN_SEEDS_OVERRIDE="2027 3407".
  read -r -a TRAIN_SEEDS <<< "$TRAIN_SEEDS_OVERRIDE"
else
  TRAIN_SEEDS=(1234 2027 3407)
fi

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
    local EVAL_STATUS=${PIPESTATUS[0]}
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

run_rottrans() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local TRAIN_SEED="$4"
  local OUT="$BASE_OUT/${TAG}_L0_rottrans_seed${TRAIN_SEED}_b16_lr2e3_e20"
  echo "===== TRAIN $TAG L0 RotTrans seed=$TRAIN_SEED START $(date '+%F %T') ====="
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
  echo "===== TRAIN $TAG L0 RotTrans seed=$TRAIN_SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_adafreq() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local TRAIN_SEED="$4"
  local OUT="$BASE_OUT/${TAG}_L1_adafreq_seed${TRAIN_SEED}_b16_lr2e3_e20"
  echo "===== TRAIN $TAG L1 AdaFreq seed=$TRAIN_SEED START $(date '+%F %T') ====="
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
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG L1 AdaFreq seed=$TRAIN_SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    TEST.NECK_FEAT after
}

run_hf() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local TRAIN_SEED="$4"
  local EXP="$5"
  local LABEL="$6"
  local REGION_WEIGHT="$7"
  local VALID_MASK="$8"
  local OUT="$BASE_OUT/${TAG}_${EXP}_${LABEL}_seed${TRAIN_SEED}_freq_r050_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_b16_lr2e3_e20"
  echo "===== TRAIN $TAG $EXP $LABEL seed=$TRAIN_SEED rrc=$REGION_WEIGHT valid=$VALID_MASK START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK "$VALID_MASK" \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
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
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_dataset_seed_pack() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local TRAIN_SEED="$4"
  local STATUS=0
  echo "===== DATASET SEED PACK $TAG seed=$TRAIN_SEED START manifest=$MANIFEST split=$SPLIT $(date '+%F %T') ====="
  run_rottrans "$TAG" "$SPLIT" "$MANIFEST" "$TRAIN_SEED" || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then run_adafreq "$TAG" "$SPLIT" "$MANIFEST" "$TRAIN_SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$TAG" "$SPLIT" "$MANIFEST" "$TRAIN_SEED" L2 hf_no_region 0.0 False || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$TAG" "$SPLIT" "$MANIFEST" "$TRAIN_SEED" L4 hf_valid 0.01 True || STATUS=$?; fi
  echo "===== DATASET SEED PACK $TAG seed=$TRAIN_SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import re
from collections import defaultdict
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/final_main_repeats_4090')
split_by_tag = {'PANDA': 'panda', 'TIGER': 'tiger', 'ZEBRA': 'zebra', 'GIRAFFE': 'giraffe'}
method_by_exp = {
    'L0': 'RotTrans',
    'L1': 'AdaFreq',
    'L2': 'HF no region',
    'L4': 'valid-mask region-rot',
}
rows = []
for out in sorted(base.glob('*_e20')):
    parts = out.name.split('_')
    tag = parts[0]
    exp = next((p for p in parts if p in method_by_exp), None)
    match = re.search(r'seed(\d+)', out.name)
    if tag not in split_by_tag or exp is None or not match:
        continue
    split = split_by_tag[tag]
    train_seed = int(match.group(1))
    for epoch in [10, 15, 20]:
        path = out / f'{split}_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'tag': tag,
            'split': split,
            'method': method_by_exp[exp],
            'experiment': exp,
            'train_seed': train_seed,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

epoch20 = [row for row in rows if row['epoch'] == 20]
(base / 'epoch20_summary.json').write_text(json.dumps(epoch20, ensure_ascii=False, indent=2), encoding='utf-8')

best = []
groups = defaultdict(list)
for row in rows:
    groups[(row['tag'], row['method'], row['train_seed'])].append(row)
for key, candidates in sorted(groups.items()):
    best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== FINAL MAIN REPEATS EPOCH20 SUMMARY =====')
print('tag\tmethod\tseed\tepoch\tmAP\tRank-1\tmINP')
for row in epoch20:
    print(
        f"{row['tag']}\t{row['method']}\t{row['train_seed']}\t{row['epoch']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}"
    )
print('===== FINAL MAIN REPEATS BEST-CHECKPOINT SUMMARY =====')
print('tag\tmethod\tseed\tepoch\tmAP\tRank-1\tmINP')
for row in best:
    print(
        f"{row['tag']}\t{row['method']}\t{row['train_seed']}\t{row['epoch']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}"
    )
PY
}

STATUS=0
PANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json
TIGER_MANIFEST=$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json
ZEBRA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json
GIRAFFE_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json

echo "===== FINAL MAIN REPEATS START $(date '+%F %T') ====="
for TRAIN_SEED in "${TRAIN_SEEDS[@]}"; do
  if [ "$STATUS" -eq 0 ]; then run_dataset_seed_pack PANDA panda "$PANDA_MANIFEST" "$TRAIN_SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_dataset_seed_pack TIGER tiger "$TIGER_MANIFEST" "$TRAIN_SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_dataset_seed_pack ZEBRA zebra "$ZEBRA_MANIFEST" "$TRAIN_SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_dataset_seed_pack GIRAFFE giraffe "$GIRAFFE_MANIFEST" "$TRAIN_SEED" || STATUS=$?; fi
done
write_summary || true
echo "===== FINAL MAIN REPEATS END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/giraffe_stability_baselines_4090
FINAL_REPEATS_OUT=$REPO/outputs/RotTrans/final_main_repeats_4090
TEXTURE_OUT=$REPO/outputs/RotTrans/texture_relation_species_pack_4090
WARMUP_OUT=$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage2_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json
SPLIT=giraffe
SEEDS=(1234 2027 3407)

mkdir -p "$BASE_OUT"

copy_existing_if_needed() {
  local SOURCE="$1"
  local TARGET="$2"
  if [ -d "$TARGET" ]; then
    return 0
  fi
  if [ -d "$SOURCE" ]; then
    echo "===== REUSE existing $SOURCE -> $TARGET ====="
    cp -a "$SOURCE" "$TARGET"
  fi
}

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
  local CONFIG="$1"
  local OUT="$2"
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

run_rottrans() {
  local SEED="$1"
  local OUT="$BASE_OUT/GIRAFFE_L0_rottrans_seed${SEED}_b16_lr2e3_e20"
  copy_existing_if_needed "$FINAL_REPEATS_OUT/GIRAFFE_L0_rottrans_seed${SEED}_b16_lr2e3_e20" "$OUT"
  if [ "$SEED" = "1234" ]; then
    copy_existing_if_needed "$TEXTURE_OUT/GIRAFFE_L0_rottrans_pure_b16_lr2e3_e20" "$OUT"
  fi
  echo "===== TRAIN GIRAFFE RotTrans seed=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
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
  echo "===== TRAIN GIRAFFE RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$ROT_CONFIG" "$OUT"
}

run_hf() {
  local SEED="$1"
  local EXP="$2"
  local LABEL="$3"
  local REGION_WEIGHT="$4"
  local VALID_MASK="$5"
  local WARMUP_MODE="${6:-constant}"
  local WARMUP_START="${7:-1}"
  local WARMUP_END="${8:-1}"
  local OUT="$BASE_OUT/GIRAFFE_${EXP}_${LABEL}_seed${SEED}_freq_r050_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_warm${WARMUP_MODE}_b16_lr2e3_e20"

  if [ "$EXP" = "L2" ]; then
    copy_existing_if_needed "$FINAL_REPEATS_OUT/GIRAFFE_L2_hf_no_region_seed${SEED}_freq_r050_rrc00_validFalse_b16_lr2e3_e20" "$OUT"
    if [ "$SEED" = "1234" ]; then
      copy_existing_if_needed "$TEXTURE_OUT/GIRAFFE_L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20" "$OUT"
    fi
  elif [ "$EXP" = "L4" ] && [ "$WARMUP_MODE" = "constant" ]; then
    copy_existing_if_needed "$FINAL_REPEATS_OUT/GIRAFFE_L4_hf_valid_seed${SEED}_freq_r050_rrc001_validTrue_b16_lr2e3_e20" "$OUT"
    if [ "$SEED" = "1234" ]; then
      copy_existing_if_needed "$TEXTURE_OUT/GIRAFFE_L4_hf_valid_freq_r050_rrc001_validTrue_b16_lr2e3_e20" "$OUT"
    fi
  elif [ "$EXP" = "L5" ]; then
    copy_existing_if_needed "$WARMUP_OUT/GIRAFFE_L4_valid_W10_seed${SEED}_freq_r050_rrc001_b16_lr2e3_e20" "$OUT"
  fi

  echo "===== TRAIN GIRAFFE $LABEL seed=$SEED START $(date '+%F %T') ====="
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK "$VALID_MASK" \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_WARMUP_MODE "$WARMUP_MODE" \
    MODEL.HF_REGION_ROT_WARMUP_START_EPOCH "$WARMUP_START" \
    MODEL.HF_REGION_ROT_WARMUP_END_EPOCH "$WARMUP_END" \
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
  echo "===== TRAIN GIRAFFE $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$HF_CONFIG" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/giraffe_stability_baselines_4090')
method_by_exp = {
    'L0': 'RotTrans',
    'L2': 'HF no region',
    'L4': 'valid-mask original',
    'L5': 'valid-mask W10',
}
rows = []
for out in sorted(base.glob('GIRAFFE_*_e20')):
    exp = next((part for part in out.name.split('_') if part in method_by_exp), None)
    match = re.search(r'seed(\d+)', out.name)
    if exp is None or match is None:
        continue
    seed = int(match.group(1))
    for epoch in [10, 15, 20]:
        path = out / f'giraffe_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'Giraffes',
            'method': method_by_exp[exp],
            'experiment': exp,
            'train_seed': seed,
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
    groups[(row['method'], row['train_seed'])].append(row)
for _, candidates in sorted(groups.items()):
    best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

def build_stats(data):
    stats = {}
    by_method = defaultdict(list)
    for row in data:
        by_method[row['method']].append(row)
    for method, items in sorted(by_method.items()):
        stats[method] = {}
        for metric in ['mAP', 'rank1', 'mINP']:
            vals = [item[metric] * 100 for item in items]
            stats[method][metric] = {
                'n': len(vals),
                'mean': statistics.mean(vals),
                'std': statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            }
    return stats

mean_std = {'epoch20': build_stats(epoch20), 'best': build_stats(best)}
(base / 'mean_std.json').write_text(json.dumps(mean_std, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== GIRAFFE STABILITY E20 =====')
print('method\tseed\tepoch\tmAP\tRank-1\tmINP')
for row in sorted(epoch20, key=lambda r: (r['method'], r['train_seed'])):
    print(f"{row['method']}\t{row['train_seed']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== GIRAFFE STABILITY MEAN STD E20 =====')
print('method\tmetric\tn\tmean\tstd')
for method, stats in mean_std['epoch20'].items():
    for metric, values in stats.items():
        print(f"{method}\t{metric}\t{values['n']}\t{values['mean']:.2f}\t{values['std']:.2f}")
PY
}

STATUS=0
echo "===== GIRAFFE STABILITY BASELINES START $(date '+%F %T') ====="
for SEED in "${SEEDS[@]}"; do
  if [ "$STATUS" -eq 0 ]; then run_rottrans "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$SEED" L2 hf_no_region 0.0 False || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$SEED" L4 valid_original 0.01 True constant 1 1 || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$SEED" L5 valid_W10 0.01 True step 11 11 || STATUS=$?; fi
done
write_summary || true
echo "===== GIRAFFE STABILITY BASELINES END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

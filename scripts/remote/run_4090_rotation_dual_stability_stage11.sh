#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/rotation_dual_stability_stage11_4090
STAGE6=$REPO/outputs/RotTrans/texture_aware_stage6_4090
STAGE7=$REPO/outputs/RotTrans/dual_reliability_stage7_4090
STAGE9=$REPO/outputs/RotTrans/dual_reliability_multiseed_ablation_stage9_4090
STAGE10=$REPO/outputs/RotTrans/hf_reliability_stability_stage10_4090
FINAL_MAIN=$REPO/outputs/RotTrans/final_main_repeats_4090
GSTAB=$REPO/outputs/RotTrans/giraffe_stability_baselines_4090
KAGGLE=$REPO/outputs/RotTrans/kaggle_followup_species_pack_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml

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

run_rotation_reliability_only() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local OUT="$BASE_OUT/${TAG}_R1_rotation_reliability_only_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_texturesoft_b16_lr2e3_e20"
  echo "===== TRAIN $TAG R1 rotation reliability only seed=$SEED START $(date '+%F %T') ====="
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
    MODEL.HF_RELIABILITY_WEIGHTING False \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off \
    MODEL.HF_REGION_ROT_TEXTURE_MODE soft \
    MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75 \
    MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20 \
    MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True \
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
  echo "===== TRAIN $TAG R1 rotation reliability only seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

run_dual_reliability() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local OUT="$BASE_OUT/${TAG}_D1_dual_reliability_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b16_lr2e3_e20"
  echo "===== TRAIN $TAG D1 dual reliability seed=$SEED START $(date '+%F %T') ====="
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
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off \
    MODEL.HF_REGION_ROT_TEXTURE_MODE soft \
    MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75 \
    MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20 \
    MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True \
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
  echo "===== TRAIN $TAG D1 dual reliability seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import math
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/rotation_dual_stability_stage11_4090'
stage6 = repo / 'outputs/RotTrans/texture_aware_stage6_4090'
stage7 = repo / 'outputs/RotTrans/dual_reliability_stage7_4090'
stage9 = repo / 'outputs/RotTrans/dual_reliability_multiseed_ablation_stage9_4090'
stage10 = repo / 'outputs/RotTrans/hf_reliability_stability_stage10_4090'
final_main = repo / 'outputs/RotTrans/final_main_repeats_4090'
gstab = repo / 'outputs/RotTrans/giraffe_stability_baselines_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'

splits = {'GIRAFFE': 'giraffe', 'ZEBRA': 'zebra', 'SEAL': 'seal'}
seeds = [1234, 2027, 3407]

def read_best(dataset, split, method, seed, out):
    rows = []
    for epoch in (10, 15, 20):
        path = out / f'{split}_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': dataset,
            'split': split,
            'method': method,
            'seed': seed,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
    if not rows:
        return None
    return max(rows, key=lambda r: (r['mAP'], r['mINP'], r['rank1']))

def mean_std(values):
    values = list(values)
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, math.sqrt(var)

def hf_no_region_out(dataset, seed):
    if dataset == 'GIRAFFE':
        return gstab / f'GIRAFFE_L2_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_warmconstant_b16_lr2e3_e20'
    if dataset == 'ZEBRA' and seed == 2027:
        return final_main / 'ZEBRA_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20'
    if dataset == 'ZEBRA':
        return stage9 / f'ZEBRA_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20'
    if dataset == 'SEAL' and seed == 1234:
        return kaggle / 'SEAL_L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20'
    return stage10 / f'SEAL_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20'

def hf_reliability_out(dataset, seed):
    if dataset in {'GIRAFFE', 'ZEBRA'} and seed == 2027:
        return stage9 / f'{dataset}_A1_hf_reliability_only_seed2027_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20'
    if dataset == 'SEAL' and seed == 1234:
        return stage9 / 'SEAL_A1_hf_reliability_only_seed1234_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20'
    return stage10 / f'{dataset}_A1_hf_reliability_only_seed{seed}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20'

def rotation_out(dataset, seed):
    if dataset in {'GIRAFFE', 'ZEBRA'} and seed == 2027:
        return stage6 / f'{dataset}_L7_texture_soft_seed2027_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'
    if dataset == 'SEAL' and seed == 1234:
        return stage6 / 'SEAL_L7_texture_soft_seed1234_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'
    return base / f'{dataset}_R1_rotation_reliability_only_seed{seed}_freq_r050_rrc001_validTrue_warmstep_texturesoft_b16_lr2e3_e20'

def dual_out(dataset, seed):
    if dataset == 'ZEBRA' and seed == 2027:
        return stage7 / 'ZEBRA_L8_dual_reliability_seed2027_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_hardoff_texturesoft_b16_lr2e3_e20'
    if dataset == 'ZEBRA':
        return stage9 / f'ZEBRA_S2_dual_reliability_seed{seed}_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b16_lr2e3_e20'
    if dataset == 'GIRAFFE' and seed == 2027:
        return stage7 / 'GIRAFFE_L8_dual_reliability_seed2027_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_hardoff_texturesoft_b16_lr2e3_e20'
    if dataset == 'GIRAFFE':
        return stage9 / f'GIRAFFE_S2_dual_reliability_seed{seed}_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b16_lr2e3_e20'
    if dataset == 'SEAL' and seed == 1234:
        return stage7 / 'SEAL_L8_dual_reliability_seed1234_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_hardoff_texturesoft_b16_lr2e3_e20'
    return base / f'SEAL_D1_dual_reliability_seed{seed}_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b16_lr2e3_e20'

rows = []
for dataset in ['GIRAFFE', 'ZEBRA', 'SEAL']:
    split = splits[dataset]
    for seed in seeds:
        sources = [
            ('HF no region', hf_no_region_out(dataset, seed)),
            ('HF reliability only', hf_reliability_out(dataset, seed)),
            ('rotation reliability only', rotation_out(dataset, seed)),
            ('dual reliability', dual_out(dataset, seed)),
        ]
        for method, out in sources:
            row = read_best(dataset, split, method, seed, out)
            if row:
                rows.append(row)

stats = []
for dataset in ['GIRAFFE', 'ZEBRA', 'SEAL']:
    for method in ['HF no region', 'HF reliability only', 'rotation reliability only', 'dual reliability']:
        selected = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
        if not selected:
            continue
        entry = {'dataset': dataset, 'method': method, 'n': len(selected), 'seeds': [r['seed'] for r in selected]}
        for metric in ['mAP', 'rank1', 'mINP']:
            mean, std = mean_std(r[metric] for r in selected)
            entry[metric + '_mean'] = mean
            entry[metric + '_std'] = std
        stats.append(entry)

base.mkdir(parents=True, exist_ok=True)
(base / 'rotation_dual_stability_best_by_seed.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'rotation_dual_stability_mean_std.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')

with (base / 'rotation_dual_stability_best_by_seed.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tseed\tepoch\tmAP\tRank1\tmINP\tjson\n')
    for r in sorted(rows, key=lambda x: (x['dataset'], x['method'], x['seed'])):
        f.write(f"{r['dataset']}\t{r['method']}\t{r['seed']}\t{r['epoch']}\t{r['mAP']*100:.2f}\t{r['rank1']*100:.2f}\t{r['mINP']*100:.2f}\t{r['json']}\n")

with (base / 'rotation_dual_stability_mean_std.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tn\tseeds\tmAP_mean\tmAP_std\tRank1_mean\tRank1_std\tmINP_mean\tmINP_std\n')
    for r in stats:
        f.write(
            f"{r['dataset']}\t{r['method']}\t{r['n']}\t{','.join(map(str, r['seeds']))}\t"
            f"{r['mAP_mean']*100:.2f}\t{r['mAP_std']*100:.2f}\t"
            f"{r['rank1_mean']*100:.2f}\t{r['rank1_std']*100:.2f}\t"
            f"{r['mINP_mean']*100:.2f}\t{r['mINP_std']*100:.2f}\n"
        )

print('===== STAGE11 ROTATION/DUAL STABILITY BEST BY SEED =====')
print('dataset\tmethod\tseed\tepoch\tmAP\tRank-1\tmINP')
for r in sorted(rows, key=lambda x: (x['dataset'], x['method'], x['seed'])):
    print(f"{r['dataset']}\t{r['method']}\t{r['seed']}\t{r['epoch']}\t{r['mAP']*100:.2f}\t{r['rank1']*100:.2f}\t{r['mINP']*100:.2f}")
print('===== STAGE11 ROTATION/DUAL STABILITY MEAN STD =====')
print('dataset\tmethod\tn\tmAP mean±std\tRank-1 mean±std\tmINP mean±std')
for r in stats:
    print(f"{r['dataset']}\t{r['method']}\t{r['n']}\t{r['mAP_mean']*100:.2f}±{r['mAP_std']*100:.2f}\t{r['rank1_mean']*100:.2f}±{r['rank1_std']*100:.2f}\t{r['mINP_mean']*100:.2f}±{r['mINP_std']*100:.2f}")
PY
}

run_and_summarize() {
  "$@"
  local STATUS=$?
  write_summary || true
  return "$STATUS"
}

STATUS=0
echo "===== ROTATION DUAL STABILITY STAGE11 START $(date '+%F %T') ====="
write_summary || true

GIRAFFE_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json
ZEBRA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json
SEAL_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json

# Third priority: rotation reliability only three-seed stability on Zebra/Giraffe/Seal.
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only GIRAFFE giraffe "$GIRAFFE_MANIFEST" 1234 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only GIRAFFE giraffe "$GIRAFFE_MANIFEST" 3407 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only ZEBRA zebra "$ZEBRA_MANIFEST" 1234 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only ZEBRA zebra "$ZEBRA_MANIFEST" 3407 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only SEAL seal "$SEAL_MANIFEST" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only SEAL seal "$SEAL_MANIFEST" 3407 || STATUS=$?; fi

# Second priority: Seal dual reliability three-seed stability.
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_dual_reliability SEAL seal "$SEAL_MANIFEST" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_and_summarize run_dual_reliability SEAL seal "$SEAL_MANIFEST" 3407 || STATUS=$?; fi

write_summary || true
echo "===== ROTATION DUAL STABILITY STAGE11 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

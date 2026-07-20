#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_normal_main_multiseed_stage11_3090
FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml

mkdir -p "$BASE_OUT"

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

eval_if_needed() {
  local OUT="$1"
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/apple_normal_hard_mixed_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL $(basename "$OUT") epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $(basename "$OUT") epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

common_rot_opts() {
  local SEED="$1"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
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
  local SEED="$1"
  local OUT="$BASE_OUT/S1_hf_no_region_seed${SEED}_freq_r050_b16_lr2e3_e20"
  echo "===== TRAIN Apple S1 HF no region seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts "$SEED") \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN Apple S1 HF no region seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$OUT"
}

run_hf_reliability_only() {
  local SEED="$1"
  local OUT="$BASE_OUT/A1_hf_reliability_only_seed${SEED}_freq_r050_b16_lr2e3_e20"
  echo "===== TRAIN Apple A1 HF reliability only seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts "$SEED") \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN Apple A1 HF reliability only seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$OUT"
}

run_rotation_reliability_only() {
  local SEED="$1"
  local OUT="$BASE_OUT/R1_rotation_reliability_only_seed${SEED}_freq_r050_rrc001_valid_warmstep_texturesoft_b16_lr2e3_e20"
  echo "===== TRAIN Apple R1 rotation reliability only seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts "$SEED") \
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
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN Apple R1 rotation reliability only seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$OUT"
}

run_dual_reliability() {
  local SEED="$1"
  local OUT="$BASE_OUT/D1_dual_reliability_seed${SEED}_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20"
  echo "===== TRAIN Apple D1 dual reliability seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts "$SEED") \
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
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN Apple D1 dual reliability seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import math
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_normal_main_multiseed_stage11_3090')
full = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_full_ablation_3090')

methods = [
    ('HF no region', 'S1_hf_no_region', full / '05_masked_hf_freq_r050_b16_lr2e3_e20'),
    ('HF reliability only', 'A1_hf_reliability_only', full / '06_hf_reliability_only_freq_r050_b16_lr2e3_e20'),
    ('rotation reliability only', 'R1_rotation_reliability_only', full / '07_rotation_reliability_only_freq_r050_rrc001_valid_warmstep_texturesoft_b16_lr2e3_e20'),
    ('dual reliability', 'D1_dual_reliability', full / '08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20'),
]
seeds = [1234, 2027, 3407]
splits = ['normal', 'hard', 'mixed']

def out_for(prefix, seed):
    if seed == 1234:
        for _method, p, old in methods:
            if p == prefix:
                return old
    suffix = {
        'S1_hf_no_region': 'freq_r050_b16_lr2e3_e20',
        'A1_hf_reliability_only': 'freq_r050_b16_lr2e3_e20',
        'R1_rotation_reliability_only': 'freq_r050_rrc001_valid_warmstep_texturesoft_b16_lr2e3_e20',
        'D1_dual_reliability': 'freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20',
    }[prefix]
    return base / f'{prefix}_seed{seed}_{suffix}'

def read_rows(method, prefix, seed):
    out = out_for(prefix, seed)
    rows = []
    for epoch in [10, 15, 20]:
        path = out / f'apple_normal_hard_mixed_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        for split, metrics in data.get('results', {}).items():
            rows.append({
                'dataset': 'apple_normal_main',
                'method': method,
                'seed': seed,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'],
                'rank1': metrics['rank1'],
                'mINP': metrics['mINP'],
                'num_query': metrics.get('num_query'),
                'num_gallery': metrics.get('num_gallery'),
                'json': str(path),
            })
    return rows

def mean_std(values):
    values = list(values)
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, math.sqrt(var)

def summarize(rows, label):
    stats = []
    for method, _prefix, _old in methods:
        for split in splits:
            selected = [r for r in rows if r['method'] == method and r['split'] == split]
            if not selected:
                continue
            entry = {
                'table': label,
                'method': method,
                'split': split,
                'n': len(selected),
                'seeds': [r['seed'] for r in selected],
            }
            for metric in ['mAP', 'rank1', 'mINP']:
                mean, std = mean_std(r[metric] for r in selected)
                entry[metric + '_mean'] = mean
                entry[metric + '_std'] = std
            stats.append(entry)
    return stats

all_rows = []
for method, prefix, _old in methods:
    for seed in seeds:
        all_rows.extend(read_rows(method, prefix, seed))

epoch20_rows = [r for r in all_rows if r['epoch'] == 20]
best_rows = []
for method, _prefix, _old in methods:
    for seed in seeds:
        for split in splits:
            candidates = [r for r in all_rows if r['method'] == method and r['seed'] == seed and r['split'] == split]
            if candidates:
                best_rows.append(max(candidates, key=lambda r: (r['mAP'], r['mINP'], r['rank1'])))

epoch20_stats = summarize(epoch20_rows, 'fixed_epoch20')
best_stats = summarize(best_rows, 'best_of_10_15_20')
main_normal_epoch20 = [r for r in epoch20_stats if r['split'] == 'normal']
main_normal_best = [r for r in best_stats if r['split'] == 'normal']

base.mkdir(parents=True, exist_ok=True)
(base / 'apple_all_epochs_by_seed.json').write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_epoch20_by_seed.json').write_text(json.dumps(epoch20_rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_best_epoch_by_seed.json').write_text(json.dumps(best_rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_main_normal_epoch20_mean_std.json').write_text(json.dumps(main_normal_epoch20, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_main_normal_best_epoch_mean_std.json').write_text(json.dumps(main_normal_best, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_multisplit_epoch20_mean_std.json').write_text(json.dumps(epoch20_stats, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'apple_multisplit_best_epoch_mean_std.json').write_text(json.dumps(best_stats, ensure_ascii=False, indent=2), encoding='utf-8')

def write_stats_tsv(path, stats):
    with path.open('w', encoding='utf-8') as f:
        f.write('table\tmethod\tsplit\tn\tseeds\tmAP_mean\tmAP_std\tRank1_mean\tRank1_std\tmINP_mean\tmINP_std\n')
        for r in stats:
            f.write(
                f"{r['table']}\t{r['method']}\t{r['split']}\t{r['n']}\t{','.join(map(str, r['seeds']))}\t"
                f"{r['mAP_mean']*100:.2f}\t{r['mAP_std']*100:.2f}\t"
                f"{r['rank1_mean']*100:.2f}\t{r['rank1_std']*100:.2f}\t"
                f"{r['mINP_mean']*100:.2f}\t{r['mINP_std']*100:.2f}\n"
            )

write_stats_tsv(base / 'apple_main_normal_epoch20_mean_std.tsv', main_normal_epoch20)
write_stats_tsv(base / 'apple_main_normal_best_epoch_mean_std.tsv', main_normal_best)
write_stats_tsv(base / 'apple_multisplit_epoch20_mean_std.tsv', epoch20_stats)
write_stats_tsv(base / 'apple_multisplit_best_epoch_mean_std.tsv', best_stats)

print('===== APPLE STAGE11 MAIN NORMAL FIXED EPOCH20 =====')
print('method\tn\tmAP mean±std\tRank-1 mean±std\tmINP mean±std')
for r in main_normal_epoch20:
    print(f"{r['method']}\t{r['n']}\t{r['mAP_mean']*100:.2f}±{r['mAP_std']*100:.2f}\t{r['rank1_mean']*100:.2f}±{r['rank1_std']*100:.2f}\t{r['mINP_mean']*100:.2f}±{r['mINP_std']*100:.2f}")
print('===== APPLE STAGE11 MULTISPLIT FIXED EPOCH20 =====')
print('method\tsplit\tn\tmAP mean±std\tRank-1 mean±std\tmINP mean±std')
for r in epoch20_stats:
    print(f"{r['method']}\t{r['split']}\t{r['n']}\t{r['mAP_mean']*100:.2f}±{r['mAP_std']*100:.2f}\t{r['rank1_mean']*100:.2f}±{r['rank1_std']*100:.2f}\t{r['mINP_mean']*100:.2f}±{r['mINP_std']*100:.2f}")
PY
}

run_bucket_analysis() {
  cd "$REPO"
  local OUT="$BASE_OUT/apple_normal_difficulty_bucket_seed1234_e20.json"
  local CACHE="$BASE_OUT/difficulty_bucket_cache"
  if [ -f "$OUT" ]; then
    echo "===== SKIP BUCKET existing $OUT ====="
    return 0
  fi
  echo "===== APPLE NORMAL DIFFICULTY BUCKET seed=1234 epoch=20 START $(date '+%F %T') ====="
  python scripts/apple_difficulty_bucket_analysis.py \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --pretrain "$PRETRAIN" \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$CACHE" \
    --baseline-name "HF no region" \
    --out "$OUT" \
    --method "HF no region|$HF_CONFIG|$FULL_OUT/05_masked_hf_freq_r050_b16_lr2e3_e20/transformer_20.pth" \
    --method "HF reliability only|$HF_CONFIG|$FULL_OUT/06_hf_reliability_only_freq_r050_b16_lr2e3_e20/transformer_20.pth" \
    --method "rotation reliability only|$HF_CONFIG|$FULL_OUT/07_rotation_reliability_only_freq_r050_rrc001_valid_warmstep_texturesoft_b16_lr2e3_e20/transformer_20.pth" \
    --method "dual reliability|$HF_CONFIG|$FULL_OUT/08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20/transformer_20.pth" \
    2>&1 | tee "$BASE_OUT/apple_normal_difficulty_bucket_seed1234_e20.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== APPLE NORMAL DIFFICULTY BUCKET seed=1234 epoch=20 END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

run_and_summarize() {
  "$@"
  local STATUS=$?
  write_summary || true
  return "$STATUS"
}

STATUS=0
echo "===== APPLE NORMAL MAIN MULTISEED STAGE11 3090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
echo "MANIFEST=$MANIFEST"
nvidia-smi || true
write_summary || true

for SEED in 2027 3407; do
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_hf_no_region "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_hf_reliability_only "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_rotation_reliability_only "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_dual_reliability "$SEED" || STATUS=$?; fi
done

if [ "$STATUS" -eq 0 ]; then write_summary || true; fi
if [ "$STATUS" -eq 0 ]; then run_bucket_analysis || STATUS=$?; fi
write_summary || true

echo "===== APPLE NORMAL MAIN MULTISEED STAGE11 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

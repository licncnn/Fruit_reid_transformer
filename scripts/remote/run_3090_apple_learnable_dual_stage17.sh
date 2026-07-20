#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_learnable_dual_stage17_3090
STAGE14=$REPO/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090/01_inference_dual_expert_rerank/feature_cache_adafreq_e20_mixed_expert
FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
ROT_WEIGHT=$FULL_OUT/01_rottrans_baseline_b16_lr2e3_e20/transformer_20.pth
ADAFREQ_WEIGHT=$FULL_OUT/02_freqtrans_adafreq_baseline_b16_lr2e3_e20/transformer_20.pth

mkdir -p "$BASE_OUT"

run_apple_learnable() {
  local JSON="$BASE_OUT/apple_rottrans_adafreq_e20_learnable_alpha.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP existing $JSON ====="
    return 0
  fi
  cd "$REPO"
  echo "===== APPLE LEARNABLE DUAL START $(date '+%F %T') ====="
  python scripts/eval_apple_learnable_dual_expert.py \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$ROT_CONFIG" \
    --base-weight "$ROT_WEIGHT" \
    --aux-framework adafreq \
    --aux-config "$ADAFREQ_CONFIG" \
    --aux-weight "$ADAFREQ_WEIGHT" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$STAGE14" \
    --meta-cache-dir "$BASE_OUT/meta_cache" \
    --meta-max-per-id 4 \
    --meta-seed 3407 \
    --alpha-min 0.2 \
    --alpha-max 0.8 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/apple_learnable_alpha.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== APPLE LEARNABLE DUAL END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_learnable_dual_stage17_3090')
rows = []
alpha_rows = []
for path in sorted(base.glob('apple_*_learnable_alpha.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    for row in data['rows']:
        item = {
            'split': row['split'],
            'kind': row.get('kind', ''),
            'strategy': row['strategy'],
            'alpha': row.get('alpha', ''),
            'mAP': row['mAP'] * 100,
            'rank1': row['rank1'] * 100,
            'mINP': row['mINP'] * 100,
            'alpha_mean': row.get('alpha_mean', ''),
            'alpha_std': row.get('alpha_std', ''),
            'alpha_q25': row.get('alpha_q25', ''),
            'alpha_median': row.get('alpha_median', ''),
            'alpha_q75': row.get('alpha_q75', ''),
            'json': str(path),
        }
        rows.append(item)
        if row.get('kind', '').startswith('learnable'):
            alpha_rows.append(item)

fields = ['split', 'kind', 'strategy', 'alpha', 'mAP', 'rank1', 'mINP', 'alpha_mean', 'alpha_std', 'alpha_q25', 'alpha_median', 'alpha_q75', 'json']
with (base / 'apple_learnable_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

with (base / 'apple_learnable_alpha_stats.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in alpha_rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

strategies = sorted({row['strategy'] for row in rows})
with (base / 'apple_learnable_strategy_table.tsv').open('w', encoding='utf-8') as f:
    f.write('strategy\tkind\tnormal_mAP\tnormal_rank1\tnormal_mINP\thard_mAP\thard_rank1\thard_mINP\tmixed_mAP\tmixed_rank1\tmixed_mINP\tmacro_mAP\tmacro_rank1\tmacro_mINP\n')
    for strategy in strategies:
        by_split = {row['split']: row for row in rows if row['strategy'] == strategy}
        normal = by_split.get('normal')
        hard = by_split.get('hard')
        mixed = by_split.get('mixed')
        if not (normal and hard and mixed):
            continue
        macro_mAP = (normal['mAP'] + hard['mAP']) / 2.0
        macro_rank1 = (normal['rank1'] + hard['rank1']) / 2.0
        macro_mINP = (normal['mINP'] + hard['mINP']) / 2.0
        f.write(
            f"{strategy}\t{normal['kind']}\t"
            f"{normal['mAP']:.2f}\t{normal['rank1']:.2f}\t{normal['mINP']:.2f}\t"
            f"{hard['mAP']:.2f}\t{hard['rank1']:.2f}\t{hard['mINP']:.2f}\t"
            f"{mixed['mAP']:.2f}\t{mixed['rank1']:.2f}\t{mixed['mINP']:.2f}\t"
            f"{macro_mAP:.2f}\t{macro_rank1:.2f}\t{macro_mINP:.2f}\n"
        )

print('===== APPLE LEARNABLE STRATEGY TABLE =====')
print((base / 'apple_learnable_strategy_table.tsv').read_text(encoding='utf-8'))
print('===== APPLE LEARNABLE ALPHA STATS =====')
print((base / 'apple_learnable_alpha_stats.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== APPLE LEARNABLE DUAL STAGE17 START $(date '+%F %T') ====="
nvidia-smi || true
run_apple_learnable || STATUS=$?
write_summary || true
echo "===== APPLE LEARNABLE DUAL STAGE17 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

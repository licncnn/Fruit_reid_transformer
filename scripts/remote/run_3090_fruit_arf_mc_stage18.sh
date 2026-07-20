#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
else
  source /home/bb/fruit_reid_venv_cloud/bin/activate
fi

REPO=/root/Fruit_reid_transformer
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/fruit_arf_mc_stage18_3090}
ARF_STEPS=${ARF_STEPS:-800}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth

APPLE_MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
APPLE_ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
APPLE_ADA_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
APPLE_FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
APPLE_ROT_WEIGHT=$APPLE_FULL_OUT/01_rottrans_baseline_b16_lr2e3_e20/transformer_20.pth
APPLE_ADA_WEIGHT=$APPLE_FULL_OUT/02_freqtrans_adafreq_baseline_b16_lr2e3_e20/transformer_20.pth
APPLE_CACHE=$REPO/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090/01_inference_dual_expert_rerank/feature_cache_adafreq_e20_mixed_expert

WOGAN_MANIFEST=$REPO/data/wogan/splits/wogan_yolo_bbox_v1_closed_3train_1query_1gallery_seed42_linux_deranged.json
WOGAN_ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
WOGAN_ADA_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
WOGAN_BASE_OUT=$REPO/outputs/RotTrans/wogan_yolo_bbox_v1_baseline_3090
WOGAN_ROT_WEIGHT=$WOGAN_BASE_OUT/rottrans_b12_lr2e3_e20_seed42/transformer_15.pth
WOGAN_ADA_WEIGHT=$WOGAN_BASE_OUT/adafreq_b12_lr2e3_e20_seed42/transformer_20.pth

mkdir -p "$BASE_OUT"

run_apple() {
  local JSON="$BASE_OUT/apple_rottrans_adafreq_arf_mc.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP existing $JSON ====="
    return 0
  fi
  echo "===== ARF-MC APPLE START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_arf_mc_dual_expert.py \
    --mode rect \
    --repo-root "$REPO" \
    --manifest "$APPLE_MANIFEST" \
    --splits normal,hard,mixed \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$APPLE_ROT_CONFIG" \
    --base-weight "$APPLE_ROT_WEIGHT" \
    --aux-framework adafreq \
    --aux-config "$APPLE_ADA_CONFIG" \
    --aux-weight "$APPLE_ADA_WEIGHT" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$APPLE_CACHE" \
    --meta-cache-dir "$BASE_OUT/apple_meta_cache" \
    --meta-max-per-id 4 \
    --meta-seed 3407 \
    --alpha-min 0.2 \
    --alpha-max 0.8 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --arf-steps "$ARF_STEPS" \
    --arf-lr 0.03 \
    --arf-l2 0.001 \
    --neg-per-pos 16 \
    --rrf-k 60 \
    --topk 10 \
    --alphas 0.0,0.3,0.5,0.7,1.0 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/apple_arf_mc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== ARF-MC APPLE END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

run_wogan() {
  local JSON="$BASE_OUT/wogan_yolo_bbox_rottrans_adafreq_arf_mc.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP existing $JSON ====="
    return 0
  fi
  echo "===== ARF-MC WOGAN YOLO-BBOX START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_arf_mc_dual_expert.py \
    --mode rect \
    --repo-root "$REPO" \
    --manifest "$WOGAN_MANIFEST" \
    --splits normal \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$WOGAN_ROT_CONFIG" \
    --base-weight "$WOGAN_ROT_WEIGHT" \
    --base-opt MODEL.HF_BRANCH False \
    --base-opt MODEL.HF_MASK_BRANCH False \
    --aux-framework adafreq \
    --aux-config "$WOGAN_ADA_CONFIG" \
    --aux-weight "$WOGAN_ADA_WEIGHT" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$BASE_OUT/wogan_feature_cache" \
    --meta-cache-dir "$BASE_OUT/wogan_meta_cache" \
    --meta-max-per-id 3 \
    --meta-seed 3407 \
    --alpha-min 0.0 \
    --alpha-max 1.0 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --arf-steps "$ARF_STEPS" \
    --arf-lr 0.03 \
    --arf-l2 0.001 \
    --neg-per-pos 16 \
    --rrf-k 60 \
    --topk 10 \
    --alphas 0.0,0.3,0.5,0.7,1.0 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/wogan_yolo_bbox_arf_mc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== ARF-MC WOGAN YOLO-BBOX END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  ARF_BASE_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ.get('ARF_BASE_OUT', '/root/Fruit_reid_transformer/outputs/RotTrans/fruit_arf_mc_stage18_3090'))
rows = []
models = []
for path in sorted(base.glob('*_arf_mc.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    dataset = path.name.replace('_rottrans_adafreq_arf_mc.json', '').replace('_yolo_bbox_rottrans_adafreq_arf_mc.json', '_yolo_bbox')
    for row in data.get('rows', []):
        rows.append({
            'dataset': dataset,
            'split': row.get('split', ''),
            'kind': row.get('kind', ''),
            'strategy': row.get('strategy', ''),
            'alpha': row.get('alpha', ''),
            'mAP': row.get('mAP', 0) * 100,
            'rank1': row.get('rank1', 0) * 100,
            'mINP': row.get('mINP', 0) * 100,
            'alpha_mean': row.get('alpha_mean', ''),
            'alpha_std': row.get('alpha_std', ''),
            'meta_loss': row.get('meta_loss', ''),
            'meta_pairs': row.get('meta_pairs', ''),
            'json': str(path),
        })
    for name, model in data.get('arf_models', {}).items():
        weights = ','.join(f'{fname}:{weight:.4f}' for fname, weight in zip(model.get('feature_names', []), model.get('w', [])))
        models.append({
            'dataset': dataset,
            'strategy': name,
            'meta_loss': model.get('meta_loss', ''),
            'meta_pairs': model.get('meta_pairs', ''),
            'weights': weights,
        })

fields = ['dataset', 'split', 'kind', 'strategy', 'alpha', 'mAP', 'rank1', 'mINP', 'alpha_mean', 'alpha_std', 'meta_loss', 'meta_pairs', 'json']
with (base / 'fruit_arf_mc_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

with (base / 'fruit_arf_mc_strategy_table.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tstrategy\tkind\tnormal_mAP\tnormal_rank1\tnormal_mINP\thard_mAP\thard_rank1\thard_mINP\tmixed_mAP\tmixed_rank1\tmixed_mINP\tmacro_mAP\tmacro_rank1\tmacro_mINP\n')
    for dataset in sorted({row['dataset'] for row in rows}):
        strategies = sorted({row['strategy'] for row in rows if row['dataset'] == dataset})
        for strategy in strategies:
            by_split = {row['split']: row for row in rows if row['dataset'] == dataset and row['strategy'] == strategy}
            normal = by_split.get('normal')
            hard = by_split.get('hard')
            mixed = by_split.get('mixed')
            macro = by_split.get('normal_hard_macro')
            if normal is None:
                continue
            if macro is None and hard is not None:
                macro = {
                    'mAP': (normal['mAP'] + hard['mAP']) / 2,
                    'rank1': (normal['rank1'] + hard['rank1']) / 2,
                    'mINP': (normal['mINP'] + hard['mINP']) / 2,
                }
            values = [
                dataset,
                strategy,
                normal['kind'],
                f"{normal['mAP']:.2f}",
                f"{normal['rank1']:.2f}",
                f"{normal['mINP']:.2f}",
                f"{hard['mAP']:.2f}" if hard else '',
                f"{hard['rank1']:.2f}" if hard else '',
                f"{hard['mINP']:.2f}" if hard else '',
                f"{mixed['mAP']:.2f}" if mixed else '',
                f"{mixed['rank1']:.2f}" if mixed else '',
                f"{mixed['mINP']:.2f}" if mixed else '',
                f"{macro['mAP']:.2f}" if macro else '',
                f"{macro['rank1']:.2f}" if macro else '',
                f"{macro['mINP']:.2f}" if macro else '',
            ]
            f.write('\t'.join(map(str, values)) + '\n')

with (base / 'fruit_arf_mc_weights.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tstrategy\tmeta_loss\tmeta_pairs\tweights\n')
    for row in models:
        f.write(f"{row['dataset']}\t{row['strategy']}\t{row['meta_loss']}\t{row['meta_pairs']}\t{row['weights']}\n")

print('===== FRUIT ARF-MC STRATEGY TABLE =====')
print((base / 'fruit_arf_mc_strategy_table.tsv').read_text(encoding='utf-8'))
print('===== FRUIT ARF-MC WEIGHTS =====')
print((base / 'fruit_arf_mc_weights.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== FRUIT ARF-MC STAGE18 3090 START $(date '+%F %T') ====="
nvidia-smi || true

run_apple || STATUS=$?
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_wogan || STATUS=$?
fi
write_summary || true

echo "===== FRUIT ARF-MC STAGE18 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

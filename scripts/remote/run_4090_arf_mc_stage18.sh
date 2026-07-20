#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/arf_mc_stage18_4090}
ARF_STEPS=${ARF_STEPS:-800}
STAGE15=$REPO/outputs/RotTrans/wildlife_dual_expert_gate_topk_stage15_4090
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

run_arf_self() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local ROT_WEIGHT="$4"
  local ADA_WEIGHT="$5"
  local JSON="$BASE_OUT/${TAG}_rottrans_adafreq_arf_mc.json"

  if [ -f "$JSON" ]; then
    echo "===== SKIP existing $JSON ====="
    return 0
  fi
  if [ ! -f "$ROT_WEIGHT" ]; then
    echo "ERROR missing RotTrans weight: $ROT_WEIGHT" >&2
    return 1
  fi
  if [ ! -f "$ADA_WEIGHT" ]; then
    echo "ERROR missing AdaFreq weight: $ADA_WEIGHT" >&2
    return 1
  fi

  echo "===== ARF-MC WILDLIFE $TAG START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_arf_mc_dual_expert.py \
    --mode self \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$ROT_CONFIG" \
    --base-weight "$ROT_WEIGHT" \
    --aux-framework adafreq \
    --aux-config "$ADAFREQ_CONFIG" \
    --aux-weight "$ADA_WEIGHT" \
    --aux-opt MODEL.JPM True \
    --aux-opt MODEL.NO_MARGIN True \
    --aux-opt MODEL.IF_LABELSMOOTH off \
    --aux-opt TEST.NECK_FEAT after \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$STAGE15/feature_cache_$TAG" \
    --meta-cache-dir "$BASE_OUT/meta_cache_$TAG" \
    --meta-max-per-id 8 \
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
    2>&1 | tee "$BASE_OUT/${TAG}_arf_mc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== ARF-MC WILDLIFE $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  ARF_BASE_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ.get('ARF_BASE_OUT', '/root/Fruit_reid_transformer/outputs/RotTrans/arf_mc_stage18_4090'))
rows = []
comp = []
models = []

for path in sorted(base.glob('*_rottrans_adafreq_arf_mc.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    dataset = path.name.split('_rottrans_')[0]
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
    c = data.get('complementarity', {})
    if isinstance(c, dict):
        comp.append({'dataset': dataset, **c})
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
with (base / 'arf_mc_wildlife_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

by_strategy = defaultdict(list)
for row in rows:
    by_strategy[row['strategy']].append(row)
avg = []
for strategy, values in sorted(by_strategy.items()):
    avg.append({
        'strategy': strategy,
        'kind': values[0]['kind'],
        'datasets': len(values),
        'mAP': sum(v['mAP'] for v in values) / len(values),
        'rank1': sum(v['rank1'] for v in values) / len(values),
        'mINP': sum(v['mINP'] for v in values) / len(values),
    })
avg.sort(key=lambda item: (item['mAP'], item['mINP'], item['rank1']), reverse=True)
with (base / 'arf_mc_wildlife_strategy_average.tsv').open('w', encoding='utf-8') as f:
    f.write('strategy\tkind\tdatasets\tmAP\trank1\tmINP\n')
    for row in avg:
        f.write(f"{row['strategy']}\t{row['kind']}\t{row['datasets']}\t{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\n")

with (base / 'arf_mc_wildlife_best_by_dataset.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tstrategy\tkind\tmAP\trank1\tmINP\n')
    for dataset in sorted({row['dataset'] for row in rows}):
        candidates = [row for row in rows if row['dataset'] == dataset]
        best = max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1']))
        f.write(f"{dataset}\t{best['strategy']}\t{best['kind']}\t{best['mAP']:.2f}\t{best['rank1']:.2f}\t{best['mINP']:.2f}\n")

comp_fields = ['dataset', 'num_queries', 'both_correct', 'base_only_correct', 'aux_only_correct', 'both_wrong', 'both_correct_ratio', 'base_only_correct_ratio', 'aux_only_correct_ratio', 'both_wrong_ratio']
with (base / 'arf_mc_wildlife_complementarity.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(comp_fields) + '\n')
    for row in comp:
        f.write('\t'.join(str(row.get(field, '')) for field in comp_fields) + '\n')

with (base / 'arf_mc_wildlife_weights.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tstrategy\tmeta_loss\tmeta_pairs\tweights\n')
    for row in models:
        f.write(f"{row['dataset']}\t{row['strategy']}\t{row['meta_loss']}\t{row['meta_pairs']}\t{row['weights']}\n")

print('===== ARF-MC WILDLIFE STRATEGY AVERAGE =====')
print((base / 'arf_mc_wildlife_strategy_average.tsv').read_text(encoding='utf-8'))
print('===== ARF-MC WILDLIFE BEST BY DATASET =====')
print((base / 'arf_mc_wildlife_best_by_dataset.tsv').read_text(encoding='utf-8'))
print('===== ARF-MC WILDLIFE WEIGHTS =====')
print((base / 'arf_mc_wildlife_weights.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== ARF-MC STAGE18 4090 START $(date '+%F %T') ====="
nvidia-smi || true

run_arf_self GIRAFFE giraffe "$GIRAFFE_MANIFEST" \
  "$FINAL_MAIN/GIRAFFE_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
  "$FINAL_MAIN/GIRAFFE_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_arf_self ZEBRA zebra "$ZEBRA_MANIFEST" \
    "$FINAL_MAIN/ZEBRA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/ZEBRA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_arf_self PANDA panda "$PANDA_MANIFEST" \
    "$FINAL_MAIN/PANDA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/PANDA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_10.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_arf_self SEAL seal "$SEAL_MANIFEST" \
    "$KAGGLE/SEAL_L0_rottrans_pure_b16_lr2e3_e20/transformer_20.pth" \
    "$KAGGLE/SEAL_L1_adafreq_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

echo "===== ARF-MC STAGE18 4090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

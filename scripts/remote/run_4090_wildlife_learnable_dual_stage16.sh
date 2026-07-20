#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wildlife_learnable_dual_stage16_4090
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

run_adaptive() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local ROT_WEIGHT="$4"
  local ADA_WEIGHT="$5"
  local JSON="$BASE_OUT/${TAG}_rottrans_adafreq_learnable_alpha.json"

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

  echo "===== WILDLIFE LEARNABLE ALPHA $TAG START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_self_removal_learnable_dual_expert.py \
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
    --test-cache-dir "$STAGE15/feature_cache_$TAG" \
    --meta-cache-dir "$BASE_OUT/meta_cache_$TAG" \
    --meta-max-per-id 8 \
    --meta-seed 3407 \
    --alpha-min 0.2 \
    --alpha-max 0.8 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --alphas 0.0,0.3,0.5,0.7,1.0 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/${TAG}_learnable_alpha.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== WILDLIFE LEARNABLE ALPHA $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wildlife_learnable_dual_stage16_4090')
rows = []
alpha_rows = []
comp = []

for path in sorted(base.glob('*_rottrans_adafreq_learnable_alpha.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    dataset = path.name.split('_rottrans_')[0]
    for row in data['rows']:
        item = {
            'dataset': dataset,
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
            'meta_loss': row.get('meta_loss', ''),
            'meta_records': data.get('config', {}).get('meta_records', ''),
            'json': str(path),
        }
        rows.append(item)
        if row.get('kind', '').startswith('learnable'):
            alpha_rows.append(item)
    comp.append({'dataset': dataset, **data.get('complementarity', {})})

fields = [
    'dataset', 'kind', 'strategy', 'alpha', 'mAP', 'rank1', 'mINP',
    'alpha_mean', 'alpha_std', 'alpha_q25', 'alpha_median', 'alpha_q75',
    'meta_loss', 'meta_records', 'json'
]
with (base / 'wildlife_learnable_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

with (base / 'wildlife_learnable_alpha_stats.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in alpha_rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

by_strategy = defaultdict(list)
for row in rows:
    by_strategy[row['strategy']].append(row)

avg_rows = []
for strategy, values in sorted(by_strategy.items()):
    avg_rows.append({
        'strategy': strategy,
        'kind': values[0]['kind'],
        'datasets': len(values),
        'mAP': sum(v['mAP'] for v in values) / len(values),
        'rank1': sum(v['rank1'] for v in values) / len(values),
        'mINP': sum(v['mINP'] for v in values) / len(values),
        'alpha_mean': (
            sum(float(v['alpha_mean']) for v in values if v['alpha_mean'] != '')
            / max(1, sum(1 for v in values if v['alpha_mean'] != ''))
        ),
    })
avg_rows.sort(key=lambda item: item['mAP'], reverse=True)

with (base / 'wildlife_learnable_strategy_average.tsv').open('w', encoding='utf-8') as f:
    f.write('strategy\tkind\tdatasets\tmAP\trank1\tmINP\talpha_mean\n')
    for row in avg_rows:
        f.write(
            f"{row['strategy']}\t{row['kind']}\t{row['datasets']}\t"
            f"{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\t{row['alpha_mean']:.4f}\n"
        )

best_rows = []
for dataset in sorted({row['dataset'] for row in rows}):
    dataset_rows = [row for row in rows if row['dataset'] == dataset]
    for kind in ['fixed_alpha', 'learnable_global', 'learnable_query']:
        kind_rows = [row for row in dataset_rows if row['kind'] == kind]
        if kind_rows:
            best_rows.append(max(kind_rows, key=lambda item: item['mAP']))

with (base / 'wildlife_learnable_best_by_dataset.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tkind\tstrategy\tmAP\trank1\tmINP\talpha_mean\talpha_std\n')
    for row in best_rows:
        f.write(
            f"{row['dataset']}\t{row['kind']}\t{row['strategy']}\t"
            f"{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\t"
            f"{row.get('alpha_mean', '')}\t{row.get('alpha_std', '')}\n"
        )

comp_fields = [
    'dataset',
    'num_queries',
    'both_correct',
    'base_only_correct',
    'aux_only_correct',
    'both_wrong',
    'both_correct_ratio',
    'base_only_correct_ratio',
    'aux_only_correct_ratio',
    'both_wrong_ratio',
]
with (base / 'wildlife_learnable_complementarity.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(comp_fields) + '\n')
    for row in comp:
        f.write('\t'.join(str(row.get(field, '')) for field in comp_fields) + '\n')

print('===== WILDLIFE LEARNABLE ALL ROWS =====')
print((base / 'wildlife_learnable_all_rows.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE LEARNABLE STRATEGY AVERAGE =====')
print((base / 'wildlife_learnable_strategy_average.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE LEARNABLE BEST BY DATASET =====')
print((base / 'wildlife_learnable_best_by_dataset.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE LEARNABLE ALPHA STATS =====')
print((base / 'wildlife_learnable_alpha_stats.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== WILDLIFE LEARNABLE DUAL STAGE16 START $(date '+%F %T') ====="
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then
  run_adaptive GIRAFFE giraffe "$GIRAFFE_MANIFEST" \
    "$FINAL_MAIN/GIRAFFE_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/GIRAFFE_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_adaptive ZEBRA zebra "$ZEBRA_MANIFEST" \
    "$FINAL_MAIN/ZEBRA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/ZEBRA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_adaptive PANDA panda "$PANDA_MANIFEST" \
    "$FINAL_MAIN/PANDA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/PANDA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_10.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_adaptive SEAL seal "$SEAL_MANIFEST" \
    "$KAGGLE/SEAL_L0_rottrans_pure_b16_lr2e3_e20/transformer_20.pth" \
    "$KAGGLE/SEAL_L1_adafreq_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

echo "===== WILDLIFE LEARNABLE DUAL STAGE16 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

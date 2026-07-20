#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wildlife_dual_expert_gate_topk_stage15_4090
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

run_fusion() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local ROT_WEIGHT="$4"
  local ADA_WEIGHT="$5"
  local JSON="$BASE_OUT/${TAG}_rottrans_adafreq_seedrep_gate_topk.json"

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

  echo "===== WILDLIFE GATE/TOPK $TAG START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_self_removal_dual_expert_fusion.py \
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
    --cache-dir "$BASE_OUT/feature_cache_$TAG" \
    --alphas 0.0,0.3,0.5,0.7,1.0 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/${TAG}_gate_topk.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== WILDLIFE GATE/TOPK $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wildlife_dual_expert_gate_topk_stage15_4090')
rows = []
comp = []

for path in sorted(base.glob('*_rottrans_adafreq_seedrep_gate_topk.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    dataset = path.name.split('_rottrans_')[0]
    for row in data['rows']:
        rows.append({
            'dataset': dataset,
            'kind': row.get('kind', 'fixed_alpha'),
            'strategy': row['strategy'],
            'alpha': row.get('alpha', ''),
            'gate_fraction': row.get('gate_fraction', ''),
            'gated_queries': row.get('gated_queries', ''),
            'topk': row.get('topk', ''),
            'mAP': row['mAP'] * 100,
            'rank1': row['rank1'] * 100,
            'mINP': row['mINP'] * 100,
            'json': str(path),
        })
    comp.append({'dataset': dataset, **data.get('complementarity', {})})

base.mkdir(parents=True, exist_ok=True)
(base / 'wildlife_gate_topk_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'wildlife_gate_topk_complementarity.json').write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding='utf-8')

fields = ['dataset', 'kind', 'strategy', 'alpha', 'gate_fraction', 'gated_queries', 'topk', 'mAP', 'rank1', 'mINP', 'json']
with (base / 'wildlife_gate_topk_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write(
            f"{row['dataset']}\t{row['kind']}\t{row['strategy']}\t{row['alpha']}\t"
            f"{row['gate_fraction']}\t{row['gated_queries']}\t{row['topk']}\t"
            f"{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\t{row['json']}\n"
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
with (base / 'wildlife_gate_topk_complementarity.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(comp_fields) + '\n')
    for row in comp:
        f.write('\t'.join(str(row.get(field, '')) for field in comp_fields) + '\n')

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
    })
avg_rows.sort(key=lambda item: item['mAP'], reverse=True)

with (base / 'wildlife_gate_topk_strategy_average.tsv').open('w', encoding='utf-8') as f:
    f.write('strategy\tkind\tdatasets\tmAP\trank1\tmINP\n')
    for row in avg_rows:
        f.write(f"{row['strategy']}\t{row['kind']}\t{row['datasets']}\t{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\n")

best_rows = []
for dataset in sorted({row['dataset'] for row in rows}):
    dataset_rows = [row for row in rows if row['dataset'] == dataset]
    for kind in ['fixed_alpha', 'query_gate', 'topk_rerank']:
        kind_rows = [row for row in dataset_rows if row['kind'] == kind]
        if kind_rows:
            best = max(kind_rows, key=lambda item: item['mAP'])
            best_rows.append(best)

with (base / 'wildlife_gate_topk_best_by_dataset.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tkind\tstrategy\tmAP\trank1\tmINP\n')
    for row in best_rows:
        f.write(f"{row['dataset']}\t{row['kind']}\t{row['strategy']}\t{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\n")

print('===== WILDLIFE GATE/TOPK ALL ROWS =====')
print((base / 'wildlife_gate_topk_all_rows.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE GATE/TOPK STRATEGY AVERAGE =====')
print((base / 'wildlife_gate_topk_strategy_average.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE GATE/TOPK BEST BY DATASET =====')
print((base / 'wildlife_gate_topk_best_by_dataset.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE GATE/TOPK COMPLEMENTARITY =====')
print((base / 'wildlife_gate_topk_complementarity.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== WILDLIFE DUAL-EXPERT GATE/TOPK STAGE15 START $(date '+%F %T') ====="
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then
  run_fusion GIRAFFE giraffe "$GIRAFFE_MANIFEST" \
    "$FINAL_MAIN/GIRAFFE_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/GIRAFFE_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_fusion ZEBRA zebra "$ZEBRA_MANIFEST" \
    "$FINAL_MAIN/ZEBRA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/ZEBRA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_fusion PANDA panda "$PANDA_MANIFEST" \
    "$FINAL_MAIN/PANDA_L0_rottrans_seed2027_b16_lr2e3_e20/transformer_20.pth" \
    "$FINAL_MAIN/PANDA_L1_adafreq_seed2027_b16_lr2e3_e20/transformer_10.pth" || STATUS=$?
fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then
  run_fusion SEAL seal "$SEAL_MANIFEST" \
    "$KAGGLE/SEAL_L0_rottrans_pure_b16_lr2e3_e20/transformer_20.pth" \
    "$KAGGLE/SEAL_L1_adafreq_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?
fi
write_summary || true

echo "===== WILDLIFE DUAL-EXPERT GATE/TOPK STAGE15 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wildlife_dual_expert_fusion_stage14_4090
BASELINE=$REPO/outputs/RotTrans/wildlife_baseline_multiseed_stage13_4090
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
  local JSON="$BASE_OUT/${TAG}_rottrans_adafreq_seedrep_fixed_alpha.json"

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

  echo "===== WILDLIFE FUSION $TAG START $(date '+%F %T') ====="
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
    2>&1 | tee "$BASE_OUT/${TAG}_fusion.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== WILDLIFE FUSION $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wildlife_dual_expert_fusion_stage14_4090')
rows = []
comp = []
for path in sorted(base.glob('*_rottrans_adafreq_seedrep_fixed_alpha.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    dataset = path.name.split('_rottrans_')[0]
    for row in data['rows']:
        rows.append({
            'dataset': dataset,
            'strategy': row['strategy'],
            'alpha': row['alpha'],
            'mAP': row['mAP'] * 100,
            'rank1': row['rank1'] * 100,
            'mINP': row['mINP'] * 100,
            'json': str(path),
        })
    comp.append({'dataset': dataset, **data.get('complementarity', {})})

base.mkdir(parents=True, exist_ok=True)
(base / 'wildlife_dual_expert_alpha_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'wildlife_dual_expert_complementarity.json').write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding='utf-8')

alpha_fields = ['dataset', 'strategy', 'alpha', 'mAP', 'rank1', 'mINP', 'json']
with (base / 'wildlife_fixed_alpha_table.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(alpha_fields) + '\n')
    for row in rows:
        f.write(
            f"{row['dataset']}\t{row['strategy']}\t{row['alpha']}\t"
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
with (base / 'wildlife_complementarity.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(comp_fields) + '\n')
    for row in comp:
        f.write('\t'.join(str(row.get(field, '')) for field in comp_fields) + '\n')

print('===== WILDLIFE FIXED ALPHA TABLE =====')
print((base / 'wildlife_fixed_alpha_table.tsv').read_text(encoding='utf-8'))
print('===== WILDLIFE COMPLEMENTARITY =====')
print((base / 'wildlife_complementarity.tsv').read_text(encoding='utf-8'))
PY
}

STATUS=0
echo "===== WILDLIFE DUAL-EXPERT FUSION STAGE14 START $(date '+%F %T') ====="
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

echo "===== WILDLIFE DUAL-EXPERT FUSION STAGE14 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

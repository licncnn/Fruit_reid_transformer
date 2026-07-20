#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_background_query_only_stage13_3090
FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

mkdir -p "$BASE_OUT"

eval_if_needed() {
  local METHOD="$1"
  local FRAMEWORK="$2"
  local CONFIG="$3"
  local WEIGHT="$4"
  shift 4
  local SAFE
  SAFE=$(printf '%s' "$METHOD" | sed 's#[ /]#_#g; s#[^A-Za-z0-9_.-]#_#g')
  local JSON="$BASE_OUT/${SAFE}_background_query_only_normal.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP QUERY-ONLY PERTURB existing $JSON ====="
    return 0
  fi
  echo "===== QUERY-ONLY BACKGROUND PERTURB $METHOD START $(date '+%F %T') ====="
  cd "$REPO"
  python scripts/eval_apple_background_perturbation.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
    --manifest "$MANIFEST" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --split normal \
    --batch-size 64 \
    --device-id 0 \
    --seed 42 \
    --perturb-scope query \
    --out "$JSON" \
    "$@" \
    2>&1 | tee "$BASE_OUT/${SAFE}_background_query_only_normal.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== QUERY-ONLY BACKGROUND PERTURB $METHOD END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_background_query_only_stage13_3090')
rows = []
for path in sorted(base.glob('*_background_query_only_normal.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    method_name = path.name.replace('_background_query_only_normal.json', '')
    for row in data.get('results', []):
        rows.append({
            'protocol': 'query_perturbed_gallery_clean',
            'method': method_name,
            'group': row['group'],
            'perturbation': row['perturbation'],
            'split': row['split'],
            'mAP': row['mAP'],
            'rank1': row['rank1'],
            'mINP': row['mINP'],
            'mAP_drop': row['mAP_drop'],
            'rank1_drop': row['rank1_drop'],
            'mINP_drop': row['mINP_drop'],
            'json': str(path),
        })

method_order = [
    'RotTrans_baseline',
    'AdaFreq_baseline',
    'HF_no_region',
    'HF_reliability_only',
    'rotation_reliability_only',
    'dual_reliability',
]
group_order = ['clean', 'color', 'noise', 'texture']
pert_order = [
    'BG-0',
    'BG-color-light', 'BG-color-medium',
    'BG-noise-low', 'BG-noise-mid', 'BG-noise-high',
    'BG-texture-light', 'BG-texture-medium', 'BG-texture-strong',
]

def sort_key(row):
    return (
        group_order.index(row['group']) if row['group'] in group_order else 99,
        pert_order.index(row['perturbation']) if row['perturbation'] in pert_order else 99,
        method_order.index(row['method']) if row['method'] in method_order else 99,
    )

rows = sorted(rows, key=sort_key)
base.mkdir(parents=True, exist_ok=True)
(base / 'summary_all_background_query_only.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

def write_tsv(path, selected):
    with path.open('w', encoding='utf-8') as f:
        f.write('protocol\tgroup\tperturbation\tmethod\tmAP\tmAP_drop\tRank1\tRank1_drop\tmINP\tmINP_drop\n')
        for row in selected:
            f.write(
                f"{row['protocol']}\t{row['group']}\t{row['perturbation']}\t{row['method']}\t"
                f"{row['mAP']*100:.2f}\t{row['mAP_drop']*100:.2f}\t"
                f"{row['rank1']*100:.2f}\t{row['rank1_drop']*100:.2f}\t"
                f"{row['mINP']*100:.2f}\t{row['mINP_drop']*100:.2f}\n"
            )

write_tsv(base / 'summary_all_background_query_only.tsv', rows)
for group in group_order:
    write_tsv(base / f'summary_{group}_background_query_only.tsv', [r for r in rows if r['group'] == group])

avg_rows = []
for group in ['color', 'noise', 'texture']:
    by_method = defaultdict(list)
    for row in rows:
        if row['group'] == group:
            by_method[row['method']].append(row)
    for method, group_rows in by_method.items():
        avg_rows.append({
            'protocol': 'query_perturbed_gallery_clean',
            'group': group,
            'method': method,
            'n': len(group_rows),
            'mAP_drop_avg': sum(r['mAP_drop'] for r in group_rows) / len(group_rows),
            'rank1_drop_avg': sum(r['rank1_drop'] for r in group_rows) / len(group_rows),
            'mINP_drop_avg': sum(r['mINP_drop'] for r in group_rows) / len(group_rows),
        })
avg_rows = sorted(avg_rows, key=lambda r: (group_order.index(r['group']), method_order.index(r['method']) if r['method'] in method_order else 99))
(base / 'summary_average_drop_by_group.json').write_text(json.dumps(avg_rows, ensure_ascii=False, indent=2), encoding='utf-8')
with (base / 'summary_average_drop_by_group.tsv').open('w', encoding='utf-8') as f:
    f.write('protocol\tgroup\tmethod\tn\tavg_mAP_drop\tavg_Rank1_drop\tavg_mINP_drop\n')
    for row in avg_rows:
        f.write(
            f"{row['protocol']}\t{row['group']}\t{row['method']}\t{row['n']}\t"
            f"{row['mAP_drop_avg']*100:.2f}\t{row['rank1_drop_avg']*100:.2f}\t{row['mINP_drop_avg']*100:.2f}\n"
        )

print('===== APPLE QUERY-ONLY BACKGROUND PERTURB ALL =====')
print('protocol\tgroup\tperturbation\tmethod\tmAP\tmAP_drop\tRank-1\tRank-1_drop\tmINP\tmINP_drop')
for row in rows:
    print(
        f"{row['protocol']}\t{row['group']}\t{row['perturbation']}\t{row['method']}\t"
        f"{row['mAP']*100:.2f}\t{row['mAP_drop']*100:.2f}\t"
        f"{row['rank1']*100:.2f}\t{row['rank1_drop']*100:.2f}\t"
        f"{row['mINP']*100:.2f}\t{row['mINP_drop']*100:.2f}"
    )
print('===== APPLE QUERY-ONLY BACKGROUND PERTURB AVG DROP =====')
print('protocol\tgroup\tmethod\tn\tavg_mAP_drop\tavg_Rank1_drop\tavg_mINP_drop')
for row in avg_rows:
    print(
        f"{row['protocol']}\t{row['group']}\t{row['method']}\t{row['n']}\t"
        f"{row['mAP_drop_avg']*100:.2f}\t{row['rank1_drop_avg']*100:.2f}\t{row['mINP_drop_avg']*100:.2f}"
    )
PY
}

STATUS=0
echo "===== APPLE QUERY-ONLY BACKGROUND PERTURB STAGE13 3090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then eval_if_needed "RotTrans_baseline" rottrans "$ROT_CONFIG" "$FULL_OUT/01_rottrans_baseline_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_if_needed "AdaFreq_baseline" adafreq "$ADAFREQ_CONFIG" "$FULL_OUT/02_freqtrans_adafreq_baseline_b16_lr2e3_e20/transformer_15.pth" MODEL.SIE_CAMERA False MODEL.SIE_VIEW False || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_if_needed "HF_no_region" rottrans "$HF_CONFIG" "$FULL_OUT/05_masked_hf_freq_r050_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_if_needed "HF_reliability_only" rottrans "$HF_CONFIG" "$FULL_OUT/06_hf_reliability_only_freq_r050_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_if_needed "rotation_reliability_only" rottrans "$HF_CONFIG" "$FULL_OUT/07_rotation_reliability_only_freq_r050_rrc001_valid_warmstep_texturesoft_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_if_needed "dual_reliability" rottrans "$HF_CONFIG" "$FULL_OUT/08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20/transformer_20.pth" || STATUS=$?; fi

write_summary || true
echo "===== APPLE QUERY-ONLY BACKGROUND PERTURB STAGE13 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_global_alpha_3090
MANIFEST=$REPO/data/wogan/splits/wogan_closed_3train_1query_1gallery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
ROT_WEIGHT=$REPO/outputs/RotTrans/wogan_baseline_3090/rottrans_b12_lr2e3_e20_seed42/transformer_15.pth
ADAFREQ_WEIGHT=$REPO/outputs/RotTrans/wogan_baseline_3090/adafreq_b12_lr2e3_e20_seed42/transformer_5.pth
JSON=$BASE_OUT/wogan_rottrans_e15_adafreq_e5_global_alpha.json

mkdir -p "$BASE_OUT"

run_eval() {
  if [ -f "$JSON" ]; then
    echo "===== SKIP existing $JSON ====="
    return 0
  fi
  cd "$REPO"
  echo "===== WOGAN GLOBAL ALPHA START $(date '+%F %T') ====="
  python scripts/eval_apple_learnable_dual_expert.py \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$ROT_CONFIG" \
    --base-weight "$ROT_WEIGHT" \
    --base-opt MODEL.HF_BRANCH False \
    --base-opt MODEL.HF_MASK_BRANCH False \
    --aux-framework adafreq \
    --aux-config "$ADAFREQ_CONFIG" \
    --aux-weight "$ADAFREQ_WEIGHT" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 64 \
    --device-id 0 \
    --cache-dir "$BASE_OUT/feature_cache" \
    --meta-cache-dir "$BASE_OUT/meta_cache" \
    --meta-max-per-id 3 \
    --meta-seed 3407 \
    --alpha-min 0.0 \
    --alpha-max 1.0 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --out "$JSON" \
    2>&1 | tee "$BASE_OUT/wogan_global_alpha.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== WOGAN GLOBAL ALPHA END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wogan_global_alpha_3090')
path = base / 'wogan_rottrans_e15_adafreq_e5_global_alpha.json'
if not path.exists():
    print(f'missing {path}')
    raise SystemExit(0)

data = json.loads(path.read_text(encoding='utf-8'))
rows = data['rows']
fields = ['strategy', 'kind', 'split', 'alpha', 'mAP', 'rank1', 'mINP', 'alpha_mean', 'alpha_std', 'alpha_q25', 'alpha_median', 'alpha_q75']

with (base / 'wogan_global_alpha_all_rows.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

with (base / 'wogan_global_alpha_normal.tsv').open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for row in rows:
        if row.get('split') == 'normal':
            f.write('\t'.join(str(row.get(field, '')) for field in fields) + '\n')

print('===== WOGAN GLOBAL ALPHA NORMAL =====')
print((base / 'wogan_global_alpha_normal.tsv').read_text(encoding='utf-8'))
print('===== WOGAN GLOBAL ALPHA CONFIG =====')
print(json.dumps(data.get('config', {}), ensure_ascii=False))
print('===== WOGAN GLOBAL MODEL =====')
print(json.dumps(data.get('global_model', {}), ensure_ascii=False))
PY
}

STATUS=0
echo "===== WOGAN GLOBAL ALPHA STAGE START $(date '+%F %T') ====="
nvidia-smi || true
run_eval || STATUS=$?
write_summary || true
echo "===== WOGAN GLOBAL ALPHA STAGE END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/rotation_perturb_stage5_4090
FINAL_REPEATS_OUT=$REPO/outputs/RotTrans/final_main_repeats_4090
STAGE3_OUT=$REPO/outputs/RotTrans/main_warmup_stage3_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
SEED=2027
ANGLES=(0 10 20 30)

mkdir -p "$BASE_OUT"

eval_angle_if_needed() {
  local DATASET="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local METHOD="$4"
  local FRAMEWORK="$5"
  local CONFIG="$6"
  local OUT_DIR="$7"
  local PREFIX="$8"
  local EPOCH="$9"
  local ANGLE="${10}"
  shift 10
  local EXTRA_OPTS=("$@")

  local JSON="$BASE_OUT/${DATASET}_${METHOD}_e${EPOCH}_rot${ANGLE}.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP ROT-EVAL existing $JSON ====="
    return 0
  fi
  if [ ! -f "$OUT_DIR/transformer_${EPOCH}.pth" ]; then
    echo "===== SKIP ROT-EVAL missing $OUT_DIR/transformer_${EPOCH}.pth ====="
    return 0
  fi
  cd "$REPO"
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --weight "$OUT_DIR/transformer_${EPOCH}.pth" \
    --pretrain "$PRETRAIN" \
    --batch-size 64 \
    --device-id 0 \
    --rotation-degrees "$ANGLE" \
    --out "$JSON" \
    "${EXTRA_OPTS[@]}" \
    2>&1 | tee "$BASE_OUT/${DATASET}_${METHOD}_e${EPOCH}_rot${ANGLE}.log"
  return "${PIPESTATUS[0]}"
}

best_epoch_from_summary() {
  local SUMMARY="$1"
  local DATASET="$2"
  local METHOD="$3"
  python - "$SUMMARY" "$DATASET" "$METHOD" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
dataset = sys.argv[2]
method = sys.argv[3]
if not path.exists():
    print(20)
    raise SystemExit
rows = json.loads(path.read_text(encoding='utf-8'))
candidates = [
    row for row in rows
    if str(row.get('dataset', row.get('tag', ''))).upper() == dataset.upper()
    and row.get('method') == method
]
if not candidates:
    print(20)
else:
    best = max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1']))
    print(int(best['epoch']))
PY
}

run_dataset() {
  local DATASET="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local STATUS=0

  local ROT_OUT="$FINAL_REPEATS_OUT/${DATASET}_L0_rottrans_seed${SEED}_b16_lr2e3_e20"
  local HF_OUT="$FINAL_REPEATS_OUT/${DATASET}_L2_hf_no_region_seed${SEED}_freq_r050_rrc00_validFalse_b16_lr2e3_e20"
  local VALID_OUT="$FINAL_REPEATS_OUT/${DATASET}_L4_hf_valid_seed${SEED}_freq_r050_rrc001_validTrue_b16_lr2e3_e20"
  local W10_OUT="$STAGE3_OUT/${DATASET}_L5_valid_W10_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_b16_lr2e3_e20"

  local ROT_EPOCH HF_EPOCH VALID_EPOCH W10_EPOCH
  ROT_EPOCH=$(best_epoch_from_summary "$FINAL_REPEATS_OUT/best_summary.json" "$DATASET" "RotTrans")
  HF_EPOCH=$(best_epoch_from_summary "$FINAL_REPEATS_OUT/best_summary.json" "$DATASET" "HF no region")
  VALID_EPOCH=$(best_epoch_from_summary "$FINAL_REPEATS_OUT/best_summary.json" "$DATASET" "valid-mask region-rot")
  W10_EPOCH=$(best_epoch_from_summary "$STAGE3_OUT/best_summary.json" "$DATASET" "valid-mask W10")

  for ANGLE in "${ANGLES[@]}"; do
    if [ "$STATUS" -eq 0 ]; then eval_angle_if_needed "$DATASET" "$SPLIT" "$MANIFEST" RotTrans rottrans "$ROT_CONFIG" "$ROT_OUT" "$SPLIT" "$ROT_EPOCH" "$ANGLE" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then eval_angle_if_needed "$DATASET" "$SPLIT" "$MANIFEST" HF_no_region rottrans "$HF_CONFIG" "$HF_OUT" "$SPLIT" "$HF_EPOCH" "$ANGLE" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then eval_angle_if_needed "$DATASET" "$SPLIT" "$MANIFEST" valid_original rottrans "$HF_CONFIG" "$VALID_OUT" "$SPLIT" "$VALID_EPOCH" "$ANGLE" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then eval_angle_if_needed "$DATASET" "$SPLIT" "$MANIFEST" valid_W10 rottrans "$HF_CONFIG" "$W10_OUT" "$SPLIT" "$W10_EPOCH" "$ANGLE" || STATUS=$?; fi
  done
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import re
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/rotation_perturb_stage5_4090')
rows = []
pattern = re.compile(r'^(PANDA|ZEBRA|GIRAFFE)_(RotTrans|HF_no_region|valid_original|valid_W10)_e(\d+)_rot(\d+)\.json$')
for path in sorted(base.glob('*.json')):
    match = pattern.match(path.name)
    if not match:
        continue
    dataset, method, epoch, angle = match.groups()
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    rows.append({
        'dataset': dataset,
        'method': method.replace('_', ' '),
        'epoch': int(epoch),
        'rotation_degrees': int(angle),
        'mAP': m['mAP'],
        'rank1': m['rank1'],
        'mINP': m['mINP'],
        'json': str(path),
    })

(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== ROTATION PERTURB STAGE5 SUMMARY =====')
print('dataset\tmethod\tepoch\tangle\tmAP\tRank-1\tmINP')
for row in rows:
    print(
        f"{row['dataset']}\t{row['method']}\t{row['epoch']}\t{row['rotation_degrees']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}"
    )
PY
}

STATUS=0
echo "===== ROTATION PERTURB STAGE5 START $(date '+%F %T') ====="
run_dataset PANDA panda "$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json" || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_dataset ZEBRA zebra "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset GIRAFFE giraffe "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" || STATUS=$?; fi
write_summary || true
echo "===== ROTATION PERTURB STAGE5 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

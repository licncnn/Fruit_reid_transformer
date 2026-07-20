#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_background_stage39_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
MAN_2G=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
MAN_SELF=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
MAN_G2=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_G2_seed42_test_linux.json
MAN_G4=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_G4_seed42_test_linux.json
MAN_G8=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_G8_seed42_test_linux.json
MAN_GALL=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_Gall_seed42_test_linux.json
SRC_2G=$REPO/outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_2gallery
SRC_RA=$REPO/outputs/RotTrans/wogan_sam_centerfix_stage35_2gallery_all
SAMPLING_DIR=$REPO/outputs/RotTrans/wogan_stage37_sampling_pairs

mkdir -p "$BASE_OUT"
cd "$REPO"

echo "===== WOGAN BACKGROUND STAGE39 4090 START $(date '+%F %T') ====="

python3 scripts/check_reid_same_image_removal.py \
  --manifest "$MAN_SELF|normal|self-removal" \
  --manifest "$MAN_2G|normal|2gallery" \
  --manifest "$MAN_G2|normal|G2" \
  --manifest "$MAN_G4|normal|G4" \
  --manifest "$MAN_G8|normal|G8" \
  --manifest "$MAN_GALL|normal|Gall" \
  --out "$BASE_OUT/same_image_sanity.tsv" \
  2>&1 | tee "$BASE_OUT/same_image_sanity.log"

python3 scripts/analyze_wogan_hf_sam_leakage.py \
  --manifest "$MAN_2G" \
  --image-root "$IMAGE_ROOT" \
  --mask-root "$MASK_ROOT" \
  --out "$BASE_OUT/wogan_2gallery_hf_sam_leakage.tsv" \
  2>&1 | tee "$BASE_OUT/hf_sam_leakage.log"

run_eval() {
  local LABEL="$1" WEIGHT="$2" MANIFEST="$3" VARIANTS="$4"
  local SAFE
  SAFE=$(echo "$LABEL" | tr ' /+' '___')
  local OUT="$BASE_OUT/${SAFE}.json"
  if [ -f "$OUT" ]; then
    echo "===== SKIP existing $OUT ====="
    return 0
  fi
  python3 scripts/eval_wogan_mask_background_variants.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --split normal \
    --batch-size 96 \
    --device-id 0 \
    --out "$OUT" \
    --variants $VARIANTS \
    -- \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee "$BASE_OUT/${SAFE}.log"
  return "${PIPESTATUS[0]}"
}

SHORT_VARIANTS="original foreground-white background-black-hole background-gray-fill background-blur-fill background-swap"
SOFT_VARIANTS="original foreground-white foreground-gray foreground-blur foreground-alpha02 foreground-alpha03 foreground-dilate3-white foreground-dilate5-white"

for seed in 1234 2027 777; do
  run_eval "2gallery_hfa_rw_seed${seed}_background_controls" "$SRC_2G/hfa_rw_old_seed${seed}/transformer_20.pth" "$MAN_2G" "$SHORT_VARIANTS" || exit 1
done

run_eval "2gallery_sam_old_seed2027_background_swap" "$SRC_RA/sam_old_reliability_seed2027/transformer_20.pth" "$MAN_2G" "original background-swap foreground-white" || exit 1
run_eval "2gallery_ra_v1_seed2027_background_swap" "$SRC_RA/ra_v1_outside_penalty_seed2027/transformer_20.pth" "$MAN_2G" "original background-swap foreground-white" || exit 1
run_eval "2gallery_hfa_rw_seed2027_soft_foreground" "$SRC_2G/hfa_rw_old_seed2027/transformer_20.pth" "$MAN_2G" "$SOFT_VARIANTS" || exit 1

python3 - <<'PY'
import json
from pathlib import Path
base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/wogan_background_stage39_4090')
rows = []
for path in sorted(base.glob('*.json')):
    if path.name.endswith('run_config.json'):
        continue
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        continue
    for row in data.get('results', []):
        row = dict(row)
        row['experiment'] = path.stem
        rows.append(row)
fields = ['experiment','variant','mAP','rank1','mINP','mAP_drop','rank1_drop','mINP_drop','same_image_removed','eval_mode','num_query','num_gallery']
out = base / 'wogan_stage39_eval_summary.tsv'
with out.open('w', encoding='utf-8') as f:
    f.write('\t'.join(fields) + '\n')
    for r in rows:
        f.write('\t'.join(str(r.get(k,'')) for k in fields) + '\n')
print(out.read_text(encoding='utf-8'))
PY

echo "===== WOGAN BACKGROUND STAGE39 4090 END $(date '+%F %T') ====="

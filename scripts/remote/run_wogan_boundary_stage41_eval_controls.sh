#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_boundary_stage41_eval_controls}
EVAL_GROUP=${EVAL_GROUP:-front} # front: 1gallery+2gallery, self: self-removal
SEEDS_STR=${SEEDS:-"1234 2027 777"}
EVAL_BATCH=${EVAL_BATCH:-96}

HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits

MAN_1G=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_1gallery_seed42_test_linux_deranged.json
MAN_2G=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
MAN_SELF=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

CKPT_2G_HFA=$REPO/outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_2gallery
CKPT_2G_SAM=$REPO/outputs/RotTrans/wogan_sam_centerfix_stage35_2gallery_all
CKPT_SELF_HFA=$REPO/outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_selfremoval
CKPT_SELF_RA=$REPO/outputs/RotTrans/wogan_stage36_selfremoval_ra_v1_centerfix
CKPT_SELF_SAM=$REPO/outputs/RotTrans/wogan_sam_centerfix_stage35_selfremoval_sam

mkdir -p "$BASE_OUT/evals" "$BASE_OUT/leakage"

protocol_manifest() {
  case "$1" in
    1gallery) echo "$MAN_1G" ;;
    2gallery) echo "$MAN_2G" ;;
    selfremoval) echo "$MAN_SELF" ;;
    *) echo "unknown protocol $1" >&2; return 2 ;;
  esac
}

weight_for() {
  local PROTOCOL="$1"
  local METHOD="$2"
  local SEED="$3"
  if [ "$PROTOCOL" = "selfremoval" ]; then
    case "$METHOD" in
      hfa_no_rw) echo "$CKPT_SELF_HFA/hfa_no_rw_seed${SEED}/transformer_20.pth" ;;
      hfa_rw) echo "$CKPT_SELF_HFA/hfa_rw_old_seed${SEED}/transformer_20.pth" ;;
      sam_old) echo "$CKPT_SELF_SAM/sam_old_reliability_seed${SEED}/transformer_20.pth" ;;
      ra_v1) echo "$CKPT_SELF_RA/ra_v1_outside_penalty_seed${SEED}/transformer_20.pth" ;;
      *) echo "unknown method $METHOD" >&2; return 2 ;;
    esac
  else
    case "$METHOD" in
      hfa_no_rw) echo "$CKPT_2G_HFA/hfa_no_rw_seed${SEED}/transformer_20.pth" ;;
      hfa_rw) echo "$CKPT_2G_HFA/hfa_rw_old_seed${SEED}/transformer_20.pth" ;;
      sam_old) echo "$CKPT_2G_SAM/sam_old_reliability_seed${SEED}/transformer_20.pth" ;;
      ra_v1) echo "$CKPT_2G_SAM/ra_v1_outside_penalty_seed${SEED}/transformer_20.pth" ;;
      *) echo "unknown method $METHOD" >&2; return 2 ;;
    esac
  fi
}

variants_for() {
  case "$1" in
    hfa_rw)
      echo "original foreground-white foreground-gray foreground-black foreground-alpha03 foreground-alpha03-blur foreground-blur foreground-dilate3-white foreground-dilate5-white foreground-feather-white foreground-dilate3-feather-white foreground-dilate5-feather-white background-black-hole background-gray-fill background-blur-fill"
      ;;
    hfa_no_rw|sam_old|ra_v1)
      echo "original foreground-white foreground-gray foreground-alpha03-blur foreground-blur foreground-dilate3-white foreground-dilate5-white foreground-dilate3-feather-white background-black-hole background-gray-fill background-blur-fill"
      ;;
    *)
      echo "original foreground-white foreground-alpha03-blur foreground-dilate3-feather-white"
      ;;
  esac
}

run_sanity() {
  cd "$REPO" || return 1
  python3 scripts/check_reid_same_image_removal.py \
    --manifest "$MAN_1G|normal|1gallery" \
    --manifest "$MAN_2G|normal|2gallery" \
    --manifest "$MAN_SELF|normal|selfremoval" \
    --out "$BASE_OUT/wogan_stage41_same_image_sanity.tsv"
}

run_leakage() {
  cd "$REPO" || return 1
  for RADIUS in 0 3 5 7 10; do
    local OUT="$BASE_OUT/leakage/wogan_hf_sam_leakage_mask_dilate${RADIUS}.tsv"
    if [ -f "$OUT" ]; then
      echo "===== SKIP leakage radius=$RADIUS existing ====="
      continue
    fi
    python3 scripts/analyze_wogan_hf_sam_leakage.py \
      --manifest "$MAN_2G" \
      --image-root "$IMAGE_ROOT" \
      --mask-root "$MASK_ROOT" \
      --out "$OUT" \
      --grid 21 \
      --ratio 0.50 \
      --inner-erode 1 \
      --mask-dilate "$RADIUS"
  done
}

run_eval() {
  local PROTOCOL="$1"
  local METHOD="$2"
  local SEED="$3"
  local MANIFEST
  MANIFEST=$(protocol_manifest "$PROTOCOL") || return 1
  local WEIGHT
  WEIGHT=$(weight_for "$PROTOCOL" "$METHOD" "$SEED") || return 1
  local OUT="$BASE_OUT/evals/${PROTOCOL}__${METHOD}__seed${SEED}.json"
  if [ -f "$OUT" ]; then
    echo "===== SKIP eval $PROTOCOL $METHOD seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING weight $WEIGHT =====" >&2
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL stage41 protocol=$PROTOCOL method=$METHOD seed=$SEED START $(date '+%F %T') ====="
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
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT" \
    --variants $(variants_for "$METHOD") \
    -- MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False \
    2>&1 | tee "${OUT%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL stage41 protocol=$PROTOCOL method=$METHOD seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  python3 scripts/summarize_wogan_mask_variant_evals.py \
    --root "$BASE_OUT/evals" \
    --out "$BASE_OUT/wogan_stage41_mask_variant_summary.tsv"
}

echo "===== WOGAN STAGE41 EVAL CONTROLS group=$EVAL_GROUP START $(date '+%F %T') ====="
run_sanity || exit 1
run_leakage || true

if [ "$EVAL_GROUP" = "self" ]; then
  PROTOCOLS="selfremoval"
else
  PROTOCOLS="1gallery 2gallery"
fi

for PROTOCOL in $PROTOCOLS; do
  for SEED in $SEEDS_STR; do
    run_eval "$PROTOCOL" hfa_rw "$SEED" || exit 1
    run_eval "$PROTOCOL" hfa_no_rw "$SEED" || exit 1
    run_eval "$PROTOCOL" sam_old "$SEED" || exit 1
    run_eval "$PROTOCOL" ra_v1 "$SEED" || exit 1
    write_summary || true
  done
done

write_summary || true
echo "===== WOGAN STAGE41 EVAL CONTROLS group=$EVAL_GROUP END $(date '+%F %T') ====="

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/corn_ccr_overnight_stage2}
IMAGE_ROOT=${IMAGE_ROOT:-$REPO/data/corn91_dataset/images}
MASK_ROOT=${MASK_ROOT:-$REPO/data/corn91_dataset/object_masks_sam_vit_b_centerfix}
VARIANT=${VARIANT:-foreground-white}
WAIT_FOR_IDLE=${WAIT_FOR_IDLE:-1}

wait_for_current_corn_jobs() {
  if [ "$WAIT_FOR_IDLE" = "0" ]; then
    return 0
  fi
  echo "===== WAIT FOR CURRENT CORN JOBS START $(date '+%F %T') ====="
  while true; do
    local COUNT
    COUNT=$(ps -ef | grep -E 'run_corn_sam_white_selfremoval_stage1.sh|train.py|eval_transformer_self_removal_manifest.py' | grep -E 'corn_sam_white_selfremoval_stage1|corn91_dataset' | grep -v grep | wc -l | tr -d ' ')
    if [ "$COUNT" = "0" ]; then
      break
    fi
    echo "still running corn jobs count=$COUNT $(date '+%F %T')"
    sleep 120
  done
  echo "===== WAIT FOR CURRENT CORN JOBS END $(date '+%F %T') ====="
}

run_block() {
  local NAME="$1"
  local METHODS="$2"
  local SEEDS="$3"
  local GAMMAS="$4"
  local CCR_GAMMAS="$5"
  local OUT="$BASE_OUT/$NAME"
  echo "===== OVERNIGHT BLOCK $NAME START $(date '+%F %T') methods=$METHODS seeds=$SEEDS gammas=$GAMMAS ccr_gammas=$CCR_GAMMAS ====="
  BASE_OUT="$OUT" \
  IMAGE_ROOT="$IMAGE_ROOT" \
  MASK_ROOT="$MASK_ROOT" \
  VARIANT="$VARIANT" \
  METHODS="$METHODS" \
  SEEDS="$SEEDS" \
  GAMMAS="$GAMMAS" \
  CCR_GAMMAS="$CCR_GAMMAS" \
  bash "$REPO/scripts/remote/run_corn_sam_white_selfremoval_stage1.sh"
  local STATUS=$?
  echo "===== OVERNIGHT BLOCK $NAME END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

run_diagnostics() {
  local OUT="$BASE_OUT/diagnostics"
  echo "===== CORN CCR DIAGNOSTICS START $(date '+%F %T') ====="
  cd "$REPO" || return 1
  python scripts/analyze_corn_ccr_maps_stage2.py \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --out-dir "$OUT" \
    --kernel 33 \
    --max-visuals 90 \
    --stride 5
  local STATUS=$?
  echo "===== CORN CCR DIAGNOSTICS END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

main() {
  mkdir -p "$BASE_OUT"
  wait_for_current_corn_jobs
  run_diagnostics || exit 1

  # 3-seed controls for the most important claims.
  run_block controls_3seed "sam_mask cdark_shuffle ccr_deltae_shuffle ccr_shuffle" "1234 2027 777" "0.30" "0.30" || exit 1

  # Gamma sensitivity for the strongest color candidates.
  run_block deltae_gamma_sweep "ccr_deltae" "1234 2027 777" "0.30" "0.05 0.10 0.20 0.30 0.50" || exit 1
  run_block ccr_gamma_sweep "ccr" "1234 2027 777" "0.30" "0.05 0.10 0.20 0.30 0.50" || exit 1
}

main "$@"

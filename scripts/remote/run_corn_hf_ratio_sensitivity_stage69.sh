#!/usr/bin/env bash
set -u

REPO=${REPO:-/root/Fruit_reid_transformer}
RUNNER=$REPO/scripts/remote/run_hfa_jpm_no_rotation_stage68.sh
BASE_ROOT=${BASE_ROOT:-$REPO/outputs/RotTrans/corn_hf_ratio_sensitivity_stage69_4090}
RATIOS_STR=${RATIOS:-"0.25 0.35 0.50 0.65 0.75"}
SEED=${SEED:-2027}
MAX_EPOCHS=${MAX_EPOCHS:-20}
STATUS=0

mkdir -p "$BASE_ROOT"

ratio_key() {
  printf '%s' "$1" | tr -d '.'
}

run_ratio() {
  local ratio="$1"
  local key
  key=$(ratio_key "$ratio")
  local out="$BASE_ROOT/r${key}"
  local log="$BASE_ROOT/r${key}.log"

  echo "===== RATIO $ratio START $(date '+%F %T') =====" | tee -a "$log"
  BASE_OUT="$out" \
  DATASET_KEYS="corn_yolobox corn_yoloseg" \
  METHODS="hfa_rw" \
  SEEDS="$SEED" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  HF_MASK_RATIO="$ratio" \
  RUN_COLOR_VIS=0 \
  bash "$RUNNER" 2>&1 | tee -a "$log"
  local code=${PIPESTATUS[0]}
  echo "===== RATIO $ratio END status=$code $(date '+%F %T') =====" | tee -a "$log"
  return "$code"
}

echo "===== CORN HF RATIO SENSITIVITY START $(date '+%F %T') ====="
echo "ratios=$RATIOS_STR seed=$SEED epochs=$MAX_EPOCHS"

for ratio in $RATIOS_STR; do
  run_ratio "$ratio" || STATUS=$?
  if [ "$STATUS" -ne 0 ]; then
    break
  fi
done

echo "===== CORN HF RATIO SENSITIVITY END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

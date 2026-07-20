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
SEEDS=${SEEDS:-"2027"}
METHODS=${METHODS:-"color_deltae_aux color_light_aux color_light_aux_rel"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
RUN_WOGAN=${RUN_WOGAN:-1}
RUN_CORN=${RUN_CORN:-1}

WOGAN_OUT=${WOGAN_OUT:-$REPO/outputs/RotTrans/wogan_samwhite_color_spatial_stage61_4090}
CORN_OUT=${CORN_OUT:-$REPO/outputs/RotTrans/corn_yoloseg_color_spatial_stage61_4090}

echo "===== COLOR SPATIAL STAGE61 START $(date '+%F %T') ====="
echo "repo=$REPO"
echo "seeds=$SEEDS methods=$METHODS max_epochs=$MAX_EPOCHS train_batch=$TRAIN_BATCH eval_batch=$EVAL_BATCH"

cd "$REPO" || exit 1

if [ "$RUN_WOGAN" = "1" ]; then
  echo "===== STAGE61 WOGAN SAM-WHITE START $(date '+%F %T') ====="
  BASE_OUT="$WOGAN_OUT" \
  SEEDS="$SEEDS" \
  METHODS="$METHODS" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  TRAIN_BATCH="$TRAIN_BATCH" \
  EVAL_BATCH="$EVAL_BATCH" \
  bash scripts/remote/run_wogan_sam_white_cdark_blindspot_stage52.sh selfremoval
  STATUS=$?
  echo "===== STAGE61 WOGAN SAM-WHITE END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then
    exit "$STATUS"
  fi
fi

if [ "$RUN_CORN" = "1" ]; then
  echo "===== STAGE61 CORN YOLO-SEG WHITE START $(date '+%F %T') ====="
  BASE_OUT="$CORN_OUT" \
  SEEDS="$SEEDS" \
  METHODS="$METHODS" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  TRAIN_BATCH="$TRAIN_BATCH" \
  EVAL_BATCH="$EVAL_BATCH" \
  bash scripts/remote/run_corn_yoloseg_selfremoval_stage55.sh
  STATUS=$?
  echo "===== STAGE61 CORN YOLO-SEG WHITE END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then
    exit "$STATUS"
  fi
fi

echo "===== COLOR SPATIAL STAGE61 SUMMARY $(date '+%F %T') ====="
if [ -f "$WOGAN_OUT/foreground-white/wogan_stage52_selfremoval_mean_std.tsv" ]; then
  cat "$WOGAN_OUT/foreground-white/wogan_stage52_selfremoval_mean_std.tsv"
fi
if [ -f "$CORN_OUT/corn_yoloseg_selfremoval_stage55_mean_std.tsv" ]; then
  cat "$CORN_OUT/corn_yoloseg_selfremoval_stage55_mean_std.tsv"
fi
echo "===== COLOR SPATIAL STAGE61 END $(date '+%F %T') ====="

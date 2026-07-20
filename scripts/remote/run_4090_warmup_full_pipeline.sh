#!/usr/bin/env bash
set -u

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/warmup_full_pipeline_4090
mkdir -p "$BASE_OUT"

run_stage() {
  local NAME="$1"
  local SCRIPT="$2"
  local LOG="$BASE_OUT/${NAME}.log"
  echo "===== PIPELINE $NAME START $(date '+%F %T') =====" | tee -a "$BASE_OUT/pipeline.log"
  cd "$REPO"
  bash "$SCRIPT" 2>&1 | tee "$LOG"
  local STATUS=${PIPESTATUS[0]}
  echo "===== PIPELINE $NAME END status=$STATUS $(date '+%F %T') =====" | tee -a "$BASE_OUT/pipeline.log"
  return "$STATUS"
}

wait_for_pid_file() {
  local NAME="$1"
  local PID_FILE="$2"
  if [ ! -f "$PID_FILE" ]; then
    return 0
  fi
  local PID
  PID=$(cat "$PID_FILE" 2>/dev/null || true)
  if [ -z "$PID" ]; then
    return 0
  fi
  while ps -p "$PID" >/dev/null 2>&1; do
    echo "===== PIPELINE waiting for $NAME pid=$PID $(date '+%F %T') =====" | tee -a "$BASE_OUT/pipeline.log"
    sleep 60
  done
}

STATUS=0
echo "===== WARMUP FULL PIPELINE START $(date '+%F %T') =====" | tee "$BASE_OUT/pipeline.log"

wait_for_pid_file stage2 "$REPO/outputs/RotTrans/giraffe_region_rot_warmup_stage2_4090/stage2.pid"

run_stage stage2_stability_baselines scripts/remote/run_4090_giraffe_stability_baselines.sh || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_stage stage3_main_warmup scripts/remote/run_4090_main_warmup_stage3.sh || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_stage stage4_counterexamples scripts/remote/run_4090_counterexample_warmup_stage4.sh || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_stage stage5_rotation_perturb scripts/remote/run_4090_rotation_perturb_stage5.sh || STATUS=$?; fi

echo "===== WARMUP FULL PIPELINE END status=$STATUS $(date '+%F %T') =====" | tee -a "$BASE_OUT/pipeline.log"
exit "$STATUS"

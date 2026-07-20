#!/usr/bin/env bash
set -u
export PYTHONUNBUFFERED=1

REPO=/root/Fruit_reid_transformer
BASE=$REPO/outputs/RotTrans/tiger_remaining_chain_4090
STAGE2_BASE=$REPO/outputs/RotTrans/tiger_soft_attention_stage2_4090
STAGE3_BASE=$REPO/outputs/RotTrans/tiger_union_stage3_4090
STAGE4_BASE=$REPO/outputs/RotTrans/tiger_loss_weight_stage4_4090
mkdir -p "$BASE"

echo "===== Tiger remaining chain START $(date '+%F %T') ====="

if [ -f "$STAGE2_BASE/stage2.pid" ]; then
  STAGE2_PID="$(cat "$STAGE2_BASE/stage2.pid")"
  if ps -p "$STAGE2_PID" >/dev/null 2>&1; then
    echo "Waiting for Stage 2 pid=$STAGE2_PID"
    while ps -p "$STAGE2_PID" >/dev/null 2>&1; do
      sleep 60
    done
    echo "Stage 2 pid=$STAGE2_PID finished at $(date '+%F %T')"
  else
    echo "Stage 2 pid file exists but process is not running: $STAGE2_PID"
  fi
else
  echo "No Stage 2 pid file found; continuing."
fi

STAGE2_STATUS=""
if [ -f "$STAGE2_BASE/stage2.status" ]; then
  STAGE2_STATUS="$(cat "$STAGE2_BASE/stage2.status")"
elif [ -f "$STAGE2_BASE/stage2_nohup.log" ]; then
  STAGE2_STATUS="$(grep -E 'Tiger soft-attention stage2 END status=' "$STAGE2_BASE/stage2_nohup.log" | tail -n 1 | sed -E 's/.*END status=([0-9]+).*/\1/')"
fi
echo "Stage 2 status: $STAGE2_STATUS"
if [ "$STAGE2_STATUS" != "0" ]; then
  echo "Stage 2 did not finish cleanly; stopping chain."
  exit "${STAGE2_STATUS:-1}"
fi

if [ -f "$STAGE3_BASE/summary.json" ]; then
  echo "Stage 3 summary already exists; skipping Stage 3."
else
  echo "===== Launch Stage 3 union $(date '+%F %T') ====="
  bash "$REPO/scripts/remote/run_4090_tiger_union_stage3.sh"
  STAGE3_STATUS=$?
  echo "$STAGE3_STATUS" > "$BASE/stage3.status"
  echo "===== Stage 3 union END status=$STAGE3_STATUS $(date '+%F %T') ====="
  if [ "$STAGE3_STATUS" -ne 0 ]; then
    exit "$STAGE3_STATUS"
  fi
fi

if [ -f "$STAGE4_BASE/summary.json" ]; then
  echo "Stage 4 summary already exists; skipping Stage 4."
else
  echo "===== Launch Stage 4 loss-weight $(date '+%F %T') ====="
  bash "$REPO/scripts/remote/run_4090_tiger_loss_weight_stage4.sh"
  STAGE4_STATUS=$?
  echo "$STAGE4_STATUS" > "$BASE/stage4.status"
  echo "===== Stage 4 loss-weight END status=$STAGE4_STATUS $(date '+%F %T') ====="
  if [ "$STAGE4_STATUS" -ne 0 ]; then
    exit "$STAGE4_STATUS"
  fi
fi

echo "===== Tiger remaining chain END status=0 $(date '+%F %T') ====="
exit 0

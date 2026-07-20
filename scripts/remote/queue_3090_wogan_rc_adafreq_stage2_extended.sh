#!/usr/bin/env bash
set -u

REPO=/root/Fruit_reid_transformer
STAGE1_PID_FILE=$REPO/outputs/AdaFreq/wogan_rc_adafreq_stage1_3090/stage1_master.pid
STAGE2_LOG=$REPO/outputs/AdaFreq/wogan_rc_adafreq_stage2_extended_3090/stage2_master.log
STAGE2_PID_FILE=$REPO/outputs/AdaFreq/wogan_rc_adafreq_stage2_extended_3090/stage2_master.pid

mkdir -p "$(dirname "$STAGE2_LOG")"
echo $$ > "$STAGE2_PID_FILE"

echo "===== STAGE2 QUEUE START $(date '+%F %T') ====="
echo "queue_pid=$$"
echo "stage1_pid_file=$STAGE1_PID_FILE"

if [ -f "$STAGE1_PID_FILE" ]; then
  STAGE1_PID=$(cat "$STAGE1_PID_FILE")
  while kill -0 "$STAGE1_PID" 2>/dev/null; do
    echo "===== WAIT stage1 pid=$STAGE1_PID still running $(date '+%F %T') ====="
    sleep 300
  done
  echo "===== stage1 pid=$STAGE1_PID finished or not visible $(date '+%F %T') ====="
else
  echo "===== no stage1 pid file, start stage2 immediately $(date '+%F %T') ====="
fi

cd "$REPO"
echo "===== START STAGE2 SCRIPT $(date '+%F %T') ====="
bash scripts/remote/run_3090_wogan_rc_adafreq_stage2_extended.sh
STATUS=$?
echo "===== STAGE2 QUEUE END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

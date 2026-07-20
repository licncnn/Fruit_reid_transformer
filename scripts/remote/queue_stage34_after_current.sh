#!/usr/bin/env bash
set -u

REPO=${REPO:-/root/Fruit_reid_transformer}
DATASETS_STR=${DATASETS:-"WHALESHARK LEOPARD SEATURTLE"}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wildlife_hfa_rw_variant_ablation_stage34_extended}
SEED=${SEED:-2027}
LOG_TAG=${LOG_TAG:-stage34_queue}
POLL_SECONDS=${POLL_SECONDS:-180}

cd "$REPO" || exit 1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

current_busy() {
  pgrep -af "python train.py" | grep -v grep >/dev/null && return 0
  pgrep -af "run_wogan_stage32_ra_param_oldaug_2gallery.sh" | grep -v grep >/dev/null && return 0
  pgrep -af "run_wildlife_hfa_rw_variant_ablation_stage33.sh" | grep -v grep >/dev/null && return 0
  return 1
}

echo "===== ${LOG_TAG} wait queue START $(date '+%F %T') ====="
while current_busy; do
  echo "===== ${LOG_TAG} waiting for current training $(date '+%F %T') ====="
  {
    pgrep -af "python train.py" || true
    pgrep -af "run_wogan_stage32_ra_param_oldaug_2gallery.sh" || true
    pgrep -af "run_wildlife_hfa_rw_variant_ablation_stage33.sh" || true
  } | grep -v grep | head -8 || true
  sleep "$POLL_SECONDS"
done

echo "===== ${LOG_TAG} launch stage34 $(date '+%F %T') datasets=${DATASETS_STR} ====="
DATASETS="$DATASETS_STR" SEED="$SEED" BASE_OUT="$BASE_OUT" \
  bash scripts/remote/run_wildlife_hfa_rw_variant_ablation_stage34_extended.sh
status=$?
echo "===== ${LOG_TAG} END status=${status} $(date '+%F %T') ====="
exit "$status"

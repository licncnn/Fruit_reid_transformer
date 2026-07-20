#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
PREV_OUT=$REPO/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090
BASE_OUT=$REPO/outputs/RotTrans/apple_dual_expert_fusion_stage14b_3090
FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ROT_WEIGHT=$FULL_OUT/01_rottrans_baseline_b16_lr2e3_e20/transformer_20.pth

mkdir -p "$BASE_OUT"

wait_for_stage14() {
  if [ ! -f "$PREV_OUT/stage14.pid" ]; then
    echo "===== no stage14 pid found, starting follow-up immediately ====="
    return 0
  fi
  local PID
  PID=$(cat "$PREV_OUT/stage14.pid")
  while ps -p "$PID" >/dev/null 2>&1; do
    echo "===== waiting for stage14 pid=$PID $(date '+%F %T') ====="
    sleep 60
  done
  echo "===== stage14 pid=$PID finished, starting stage14b $(date '+%F %T') ====="
}

train_rot_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ] || [ -f "$OUT/transformer_30.pth" ]; then
    echo "===== SKIP TRAIN existing checkpoint in $OUT ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_if_needed() {
  local OUT="$1"
  shift
  cd "$REPO"
  for E in "$@"; do
    local JSON="$OUT/apple_normal_hard_mixed_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL $(basename "$OUT") epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $(basename "$OUT") epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

common_rot_opts() {
  local SEED="$1"
  local EPOCHS="$2"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$EPOCHS" \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32
}

hf_base_opts() {
  echo \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21,21]" \
    MODEL.HF_ID_WEIGHT 0.08 \
    MODEL.HF_TRIPLET_WEIGHT 0.02 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.20 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_DIFFICULTY_WEIGHTING True \
    MODEL.HF_DIFFICULTY_MODE ce_minmax \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off
}

run_variant() {
  local NAME="$1"
  local SEED="$2"
  local EPOCHS="$3"
  local EASY_WEIGHT="$4"
  local OUT="$BASE_OUT/${NAME}_seed${SEED}_e${EPOCHS}"

  echo "===== TRAIN $NAME seed=$SEED epochs=$EPOCHS easy_weight=$EASY_WEIGHT START $(date '+%F %T') ====="
  if [ "$EASY_WEIGHT" = "0" ]; then
    train_rot_if_needed "$OUT" \
      --config_file "$HF_CONFIG" \
      $(common_rot_opts "$SEED" "$EPOCHS") \
      $(hf_base_opts) \
      OUTPUT_DIR "$OUT"
  else
    train_rot_if_needed "$OUT" \
      --config_file "$HF_CONFIG" \
      $(common_rot_opts "$SEED" "$EPOCHS") \
      $(hf_base_opts) \
      MODEL.EASY_PROTECT_DISTILL_WEIGHT "$EASY_WEIGHT" \
      MODEL.EASY_PROTECT_TEACHER_PATH "$ROT_WEIGHT" \
      MODEL.EASY_PROTECT_MODE ce_inverse_minmax \
      OUTPUT_DIR "$OUT"
  fi
  local STATUS=$?
  echo "===== TRAIN $NAME seed=$SEED epochs=$EPOCHS END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi

  if [ "$EPOCHS" -gt 20 ]; then
    eval_if_needed "$OUT" 10 15 20 25 30
  else
    eval_if_needed "$OUT" 10 15 20
  fi
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

stage14 = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090')
base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_dual_expert_fusion_stage14b_3090')
full = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_full_ablation_3090')
method_dirs = [
    ('RotTrans baseline', full / '01_rottrans_baseline_b16_lr2e3_e20'),
    ('AdaFreq baseline', full / '02_freqtrans_adafreq_baseline_b16_lr2e3_e20'),
]
for root in [stage14, base]:
    if root.exists():
        for path in sorted(root.glob('*')):
            if path.is_dir() and path.name[:2].isdigit():
                method_dirs.append((path.name, path))

rows = []
for method, out in method_dirs:
    for path in sorted(out.glob('apple_normal_hard_mixed_eval_e*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        epoch = int(path.stem.split('_e')[-1])
        for split, metrics in data['results'].items():
            rows.append({
                'method': method,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'],
                'rank1': metrics['rank1'],
                'mINP': metrics['mINP'],
                'json': str(path),
            })

best = []
for method in sorted({row['method'] for row in rows}):
    for split in ['normal', 'hard', 'mixed']:
        candidates = [row for row in rows if row['method'] == method and row['split'] == split]
        if candidates:
            best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))

base.mkdir(parents=True, exist_ok=True)
(base / 'summary_all_epochs_with_stage14.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'summary_best_by_split_with_stage14.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== STAGE14B BEST BY SPLIT WITH STAGE14 =====')
print('method\tepoch\tsplit\tmAP\tRank-1\tmINP')
for row in best:
    print(f"{row['method']}\t{row['epoch']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== APPLE DUAL-EXPERT FUSION STAGE14B FOLLOW-UP START $(date '+%F %T') ====="
nvidia-smi || true
wait_for_stage14

for SEED in 2027 3407; do
  if [ "$STATUS" -eq 0 ]; then run_variant "21_hard_aware_hf_reliability" "$SEED" 20 0 || STATUS=$?; fi
  write_summary || true
  if [ "$STATUS" -eq 0 ]; then run_variant "22_hard_hf_easyprotect_w005" "$SEED" 20 0.05 || STATUS=$?; fi
  write_summary || true
  if [ "$STATUS" -eq 0 ]; then run_variant "23_hard_hf_easyprotect_w010" "$SEED" 20 0.10 || STATUS=$?; fi
  write_summary || true
done

if [ "$STATUS" -eq 0 ]; then run_variant "31_hard_aware_hf_reliability_long" 1234 30 0 || STATUS=$?; fi
write_summary || true
if [ "$STATUS" -eq 0 ]; then run_variant "32_hard_hf_easyprotect_w005_long" 1234 30 0.05 || STATUS=$?; fi
write_summary || true
if [ "$STATUS" -eq 0 ]; then run_variant "33_hard_hf_easyprotect_w010_long" 1234 30 0.10 || STATUS=$?; fi
write_summary || true

echo "===== APPLE DUAL-EXPERT FUSION STAGE14B FOLLOW-UP END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

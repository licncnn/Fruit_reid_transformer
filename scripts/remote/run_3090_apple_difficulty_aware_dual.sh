#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_difficulty_aware_dual_3090
FULL_ABLATION_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

mkdir -p "$BASE_OUT"

train_rot_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local OUT="$3"
  shift 3
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/apple_normal_hard_mixed_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL $FRAMEWORK $(basename "$OUT") epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "$@" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $FRAMEWORK $(basename "$OUT") epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

common_rot_opts() {
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED 1234 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32
}

run_difficulty_aware_dual() {
  local OUT="$BASE_OUT/09_difficulty_aware_dual_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_ceminmax_b16_lr2e3_e20"
  echo "===== TRAIN Apple 09 difficulty-aware dual reliability START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts) \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_DIFFICULTY_WEIGHTING True \
    MODEL.HF_DIFFICULTY_MODE ce_minmax \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off \
    MODEL.HF_REGION_ROT_TEXTURE_MODE soft \
    MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75 \
    MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20 \
    MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True \
    MODEL.HF_REGION_ROT_WARMUP_MODE step \
    MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11 \
    MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11 \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN Apple 09 difficulty-aware dual reliability END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed rottrans "$HF_CONFIG" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_difficulty_aware_dual_3090')
full = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_full_ablation_3090')
methods = [
    ('RotTrans baseline', full / '01_rottrans_baseline_b16_lr2e3_e20'),
    ('FreqTrans/AdaFreq baseline', full / '02_freqtrans_adafreq_baseline_b16_lr2e3_e20'),
    ('Dual reliability', full / '08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20'),
    ('Difficulty-aware dual reliability', base / '09_difficulty_aware_dual_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_ceminmax_b16_lr2e3_e20'),
]

rows = []
for method, out in methods:
    for path in sorted(out.glob('apple_normal_hard_mixed_eval_e*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        epoch = int(path.stem.split('_e')[-1])
        for split, metrics in data['results'].items():
            rows.append({
                'dataset': 'apple350',
                'protocol': 'normal_train_normal_hard_mixed_eval',
                'method': method,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'],
                'rank1': metrics['rank1'],
                'mINP': metrics['mINP'],
                'json': str(path),
            })

best_rows = []
for method, _ in methods:
    for split in ['normal', 'hard', 'mixed']:
        candidates = [r for r in rows if r['method'] == method and r['split'] == split]
        if candidates:
            best_rows.append(max(candidates, key=lambda r: (r['mAP'], r['mINP'], r['rank1'])))

base.mkdir(parents=True, exist_ok=True)
(base / 'summary_all_epochs.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'summary_best_by_split.json').write_text(json.dumps(best_rows, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== APPLE DIFFICULTY-AWARE COMPARISON ALL EPOCHS =====')
print('method\tepoch\tsplit\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['method']}\t{row['epoch']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
print('===== APPLE DIFFICULTY-AWARE COMPARISON BEST BY SPLIT =====')
print('method\tbest_epoch\tsplit\tmAP\tRank-1\tmINP')
for row in best_rows:
    print(f"{row['method']}\t{row['epoch']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== APPLE DIFFICULTY-AWARE DUAL 3090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
echo "MANIFEST=$MANIFEST"
echo "PRETRAIN=$PRETRAIN"
nvidia-smi || true

run_difficulty_aware_dual || STATUS=$?
write_summary || true

echo "===== APPLE DIFFICULTY-AWARE DUAL 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

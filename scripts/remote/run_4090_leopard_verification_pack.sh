#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/leopard_verification_pack_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/leopardid2022_seed42_linux_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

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

train_ada_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_self_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local OUT="$3"
  local PREFIX="$4"
  shift 4
  local EXTRA_OPTS=("$@")
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split leopard \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "${EXTRA_OPTS[@]}" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

run_rottrans() {
  local OUT="$BASE_OUT/L0_rottrans_pure_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN L0 Leopard pure RotTrans START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT leopard \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local TRAIN_STATUS=$?
  echo "===== TRAIN L0 Leopard pure RotTrans END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$OUT" leopard
}

run_adafreq() {
  local OUT="$BASE_OUT/L1_adafreq_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN L1 Leopard AdaFreq START $(date '+%F %T') ====="
  train_ada_if_needed "$OUT" \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT leopard \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT"
  local TRAIN_STATUS=$?
  echo "===== TRAIN L1 Leopard AdaFreq END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$OUT" leopard \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    TEST.NECK_FEAT after
}

run_hf() {
  local EXP_ID="$1"
  local LABEL="$2"
  local REGION_WEIGHT="$3"
  local VALID_MASK="$4"
  local OUT="$BASE_OUT/${EXP_ID}_${LABEL}_freq_r050_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $EXP_ID Leopard $LABEL rrc=$REGION_WEIGHT valid=$VALID_MASK START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT leopard \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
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
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK "$VALID_MASK" \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local TRAIN_STATUS=$?
  echo "===== TRAIN $EXP_ID Leopard $LABEL END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$OUT" leopard
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/leopard_verification_pack_4090')
settings = [
    ('L0', 'RotTrans baseline', base / 'L0_rottrans_pure_b16_lr2e3_e20'),
    ('L1', 'AdaFreq baseline', base / 'L1_adafreq_b16_lr2e3_e20'),
    ('L2', 'Masked HF + RotTrans, no region-rot', base / 'L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20'),
    ('L3', 'Masked HF + coarse region-rot=0.01', base / 'L3_hf_coarse_freq_r050_rrc001_validFalse_b16_lr2e3_e20'),
    ('L4', 'Masked HF + valid-mask region-rot=0.01', base / 'L4_hf_valid_freq_r050_rrc001_validTrue_b16_lr2e3_e20'),
]
rows = []
for exp_id, setting, out in settings:
    for epoch in [10, 15, 20]:
        path = out / f'leopard_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'experiment': exp_id,
            'dataset': 'LeopardID2022',
            'split': 'leopard',
            'setting': setting,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

best = []
for exp_id in ['L0', 'L1', 'L2', 'L3', 'L4']:
    candidates = [row for row in rows if row['experiment'] == exp_id]
    if candidates:
        best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== LEOPARD BEST SUMMARY =====')
print('exp\tepoch\tmAP\tRank-1\tmINP\tsetting')
for row in best:
    print(
        f"{row['experiment']}\t{row['epoch']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\t{row['setting']}"
    )
PY
}

STATUS=0
echo "===== LEOPARD VERIFICATION PACK START $(date '+%F %T') ====="
run_rottrans || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_adafreq || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_hf L2 hf_no_region 0.0 False || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_hf L3 hf_coarse 0.01 False || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_hf L4 hf_valid 0.01 True || STATUS=$?; fi
write_summary || true
echo "===== LEOPARD VERIFICATION PACK END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

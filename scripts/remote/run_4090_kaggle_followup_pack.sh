#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/kaggle_followup_species_pack_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml
CURRENT_PACK_PID_FILE=$REPO/outputs/RotTrans/leopard_verification_pack_4090/leopard_pack.pid

mkdir -p "$BASE_OUT"

wait_for_current_pack() {
  if [ -f "$CURRENT_PACK_PID_FILE" ]; then
    local PID
    PID=$(cat "$CURRENT_PACK_PID_FILE")
    while ps -p "$PID" >/dev/null 2>&1; do
      echo "===== waiting for current Leopard pack pid=$PID $(date '+%F %T') ====="
      sleep 60
    done
  fi
}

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
  local MANIFEST="$3"
  local SPLIT="$4"
  local OUT="$5"
  local PREFIX="$6"
  shift 6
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
      --split "$SPLIT" \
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
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L0_rottrans_pure_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $TAG L0 pure RotTrans START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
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
  echo "===== TRAIN $TAG L0 pure RotTrans END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_adafreq() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L1_adafreq_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $TAG L1 AdaFreq START $(date '+%F %T') ====="
  train_ada_if_needed "$OUT" \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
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
  echo "===== TRAIN $TAG L1 AdaFreq END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    TEST.NECK_FEAT after
}

run_hf() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local EXP="$4"
  local LABEL="$5"
  local REGION_WEIGHT="$6"
  local VALID_MASK="$7"
  local OUT="$BASE_OUT/${TAG}_${EXP}_${LABEL}_freq_r050_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $TAG $EXP $LABEL rrc=$REGION_WEIGHT valid=$VALID_MASK START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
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
  echo "===== TRAIN $TAG $EXP $LABEL END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then return "$TRAIN_STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_dataset_pack() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local STATUS=0
  echo "===== DATASET PACK $TAG START manifest=$MANIFEST split=$SPLIT $(date '+%F %T') ====="
  run_rottrans "$TAG" "$SPLIT" "$MANIFEST" || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then run_adafreq "$TAG" "$SPLIT" "$MANIFEST" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$TAG" "$SPLIT" "$MANIFEST" L2 hf_no_region 0.0 False || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$TAG" "$SPLIT" "$MANIFEST" L3 hf_coarse 0.01 False || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_hf "$TAG" "$SPLIT" "$MANIFEST" L4 hf_valid 0.01 True || STATUS=$?; fi
  echo "===== DATASET PACK $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/kaggle_followup_species_pack_4090')
settings = [
    ('L0', 'RotTrans baseline'),
    ('L1', 'AdaFreq baseline'),
    ('L2', 'Masked HF + RotTrans, no region-rot'),
    ('L3', 'Masked HF + coarse region-rot=0.01'),
    ('L4', 'Masked HF + valid-mask region-rot=0.01'),
]
rows = []
for out in sorted(base.glob('*_e20')):
    name = out.name
    parts = name.split('_')
    tag = parts[0]
    exp = next((p for p in parts if p in {'L0', 'L1', 'L2', 'L3', 'L4'}), None)
    if not exp:
        continue
    split = {'KLEOPARD': 'leopard_kaggle', 'SEAL': 'seal', 'ZEBRA': 'zebra'}.get(tag, tag.lower())
    prefix = split
    for epoch in [10, 15, 20]:
        path = out / f'{prefix}_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'tag': tag,
            'experiment': exp,
            'setting': dict(settings).get(exp, exp),
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

best = []
for tag in ['KLEOPARD', 'SEAL', 'ZEBRA']:
    for exp, _ in settings:
        candidates = [row for row in rows if row['tag'] == tag and row['experiment'] == exp]
        if candidates:
            best.append(max(candidates, key=lambda row: (row['mAP'], row['mINP'], row['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== KAGGLE FOLLOWUP BEST SUMMARY =====')
print('tag\texp\tepoch\tmAP\tRank-1\tmINP\tsetting')
for row in best:
    print(
        f"{row['tag']}\t{row['experiment']}\t{row['epoch']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\t{row['setting']}"
    )
PY
}

STATUS=0
echo "===== KAGGLE FOLLOWUP PACK START $(date '+%F %T') ====="
echo "NOTE: Elephant is not present in Kaggle wildlifedatasets/wildlifereid-10k; this pack runs Kaggle Leopard, Seal, and Zebra-only."
wait_for_current_pack

run_dataset_pack KLEOPARD leopard_kaggle "$REPO/data/adafreq_wildlife/manifests/kaggle_leopardid2022_seed42_self_removal.json" || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  run_dataset_pack SEAL seal "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" || STATUS=$?
fi
if [ "$STATUS" -eq 0 ]; then
  run_dataset_pack ZEBRA zebra "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" || STATUS=$?
fi

write_summary || true
echo "===== KAGGLE FOLLOWUP PACK END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

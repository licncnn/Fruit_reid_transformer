#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
KAGGLE_ROOT=/home/aa/datasets/wildlifereid-10k/extracted
METADATA=$KAGGLE_ROOT/metadata.csv
BASE_OUT=$REPO/outputs/RotTrans/kaggle7_selfremoval_seed2027_stage26_4090
MANIFEST_DIR=$REPO/data/adafreq_wildlife/manifests/kaggle7_stage26
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

SEED=${SEED:-2027}
ROT_EPOCHS=${ROT_EPOCHS:-20}
HF_EPOCHS=${HF_EPOCHS:-20}
ADAFREQ_EPOCHS=${ADAFREQ_EPOCHS:-20}
BATCH=${BATCH:-16}
LR=${LR:-0.002}
NUM_INSTANCE=${NUM_INSTANCE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
EVAL_PERIOD=${EVAL_PERIOD:-10}
CHECKPOINT_PERIOD=${CHECKPOINT_PERIOD:-10}

mkdir -p "$BASE_OUT" "$MANIFEST_DIR"

make_manifest() {
  local TAG="$1" DATASET="$2" SPECIES="$3" DOMAIN="$4"
  local OUT="$MANIFEST_DIR/${TAG,,}_seed${SEED}_self_removal.json"
  if [ -f "$OUT" ]; then
    echo "===== SKIP MANIFEST existing $OUT ====="
    echo "$OUT"
    return 0
  fi
  cd "$REPO"
  echo "===== BUILD MANIFEST $TAG dataset=$DATASET species=${SPECIES:-all} seed=$SEED START $(date '+%F %T') =====" >&2
  local SPECIES_ARGS=()
  if [ -n "$SPECIES" ]; then
    SPECIES_ARGS=(--species "$SPECIES")
  fi
  python scripts/build_kaggle_wildlifereid_manifest.py \
    --metadata "$METADATA" \
    --root "$KAGGLE_ROOT" \
    --dataset "$DATASET" \
    "${SPECIES_ARGS[@]}" \
    --domain "$DOMAIN" \
    --seed "$SEED" \
    --train-ratio 0.7 \
    --gallery-shots 1 \
    --eval-protocol self_removal \
    --out "$OUT" 2>&1 | tee -a "$BASE_OUT/build_manifests.log" >&2
  local STATUS=${PIPESTATUS[0]}
  echo "===== BUILD MANIFEST $TAG END status=$STATUS $(date '+%F %T') =====" >&2
  if [ "$STATUS" -ne 0 ]; then
    return "$STATUS"
  fi
  echo "$OUT"
}

train_rot_if_needed() {
  local OUT="$1" FINAL="$2"
  shift 2
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN existing $FINAL ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

train_ada_if_needed() {
  local OUT="$1" FINAL="$2"
  shift 2
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN existing $FINAL ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_self_if_needed() {
  local FRAMEWORK="$1" CONFIG="$2" MANIFEST="$3" SPLIT="$4" OUT="$5" PREFIX="$6"
  shift 6
  local EXTRA_OPTS=("$@")
  cd "$REPO"
  local E
  for E in 10 20; do
    local WEIGHT="$OUT/transformer_${E}.pth"
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
    if [ ! -f "$WEIGHT" ]; then
      continue
    fi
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
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "${EXTRA_OPTS[@]}" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then
      return "$STATUS"
    fi
  done
}

run_rottrans() {
  local TAG="$1" SPLIT="$2" MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_rottrans_seed${SEED}_e${ROT_EPOCHS}"
  echo "===== TRAIN $TAG RotTrans seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" "$OUT/transformer_${ROT_EPOCHS}.pth" \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$ROT_EPOCHS" \
    SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" \
    SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_adafreq() {
  local TAG="$1" SPLIT="$2" MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_adafreq_seed${SEED}_e${ADAFREQ_EPOCHS}"
  echo "===== TRAIN $TAG AdaFreq seed=$SEED START $(date '+%F %T') ====="
  train_ada_if_needed "$OUT" "$OUT/transformer_${ADAFREQ_EPOCHS}.pth" \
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
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$ADAFREQ_EPOCHS" \
    SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" \
    SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 \
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \
    MODEL.JPM True \
    MODEL.NO_MARGIN True \
    MODEL.IF_LABELSMOOTH off \
    TEST.NECK_FEAT after
}

run_hf() {
  local MODE="$1" TAG="$2" SPLIT="$3" MANIFEST="$4"
  local REL="False" SUFFIX="hf_no_region"
  if [ "$MODE" = "rel" ]; then
    REL="True"
    SUFFIX="hf_reliability_only"
  fi
  local OUT="$BASE_OUT/${TAG}_${SUFFIX}_seed${SEED}_e${HF_EPOCHS}"
  echo "===== TRAIN $TAG $SUFFIX seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" "$OUT/transformer_${HF_EPOCHS}.pth" \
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
    MODEL.HF_RELIABILITY_WEIGHTING "$REL" \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK False \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$HF_EPOCHS" \
    SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" \
    SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $TAG $SUFFIX seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/kaggle7_selfremoval_seed2027_stage26_4090')
rows = []
for path in sorted(base.glob('*/*_self_eval_e*.json')):
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    metrics = data.get('metrics', {})
    split = data.get('split') or data.get('domain') or path.name.split('_self_eval_')[0]
    method_dir = path.parent.name
    epoch = int(path.stem.rsplit('_e', 1)[1])
    rows.append({
        'split': split,
        'method_dir': method_dir,
        'epoch': epoch,
        'mAP': float(metrics.get('mAP', 0)) * 100,
        'rank1': float(metrics.get('rank1', metrics.get('Rank-1', 0))) * 100,
        'mINP': float(metrics.get('mINP', 0)) * 100,
        'json': str(path),
    })

def method_name(method_dir: str) -> str:
    if '_rottrans_' in method_dir:
        return 'RotTrans'
    if '_adafreq_' in method_dir:
        return 'AdaFreq'
    if '_hf_no_region_' in method_dir:
        return 'HF no region'
    if '_hf_reliability_only_' in method_dir:
        return 'HF reliability only'
    return method_dir

for r in rows:
    r['method'] = method_name(r['method_dir'])
    r['dataset'] = r['method_dir'].split('_', 1)[0]

best = {}
for r in rows:
    key = (r['dataset'], r['split'], r['method'])
    if key not in best or (r['mAP'], r['rank1'], r['mINP']) > (best[key]['mAP'], best[key]['rank1'], best[key]['mINP']):
        best[key] = r

all_path = base / 'kaggle7_selfremoval_seed2027_all_rows.tsv'
best_path = base / 'kaggle7_selfremoval_seed2027_best_rows.tsv'
with all_path.open('w', encoding='utf-8') as f:
    f.write('dataset\tsplit\tmethod\tmethod_dir\tepoch\tmAP\trank1\tmINP\tjson\n')
    for r in sorted(rows, key=lambda x: (x['dataset'], x['method'], x['epoch'])):
        f.write(f"{r['dataset']}\t{r['split']}\t{r['method']}\t{r['method_dir']}\t{r['epoch']}\t{r['mAP']:.2f}\t{r['rank1']:.2f}\t{r['mINP']:.2f}\t{r['json']}\n")
with best_path.open('w', encoding='utf-8') as f:
    f.write('dataset\tsplit\tmethod\tmethod_dir\tepoch\tmAP\trank1\tmINP\tjson\n')
    for r in sorted(best.values(), key=lambda x: (x['dataset'], x['method'])):
        f.write(f"{r['dataset']}\t{r['split']}\t{r['method']}\t{r['method_dir']}\t{r['epoch']}\t{r['mAP']:.2f}\t{r['rank1']:.2f}\t{r['mINP']:.2f}\t{r['json']}\n")
print(best_path.read_text(encoding='utf-8'))
PY
}

run_dataset() {
  local TAG="$1" DATASET="$2" SPECIES="$3" SPLIT="$4"
  local MANIFEST
  MANIFEST=$(make_manifest "$TAG" "$DATASET" "$SPECIES" "$SPLIT") || return $?
  echo "===== DATASET $TAG START split=$SPLIT manifest=$MANIFEST $(date '+%F %T') ====="
  run_rottrans "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  run_adafreq "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  run_hf noreg "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  run_hf rel "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  write_summary
  echo "===== DATASET $TAG END $(date '+%F %T') ====="
}

echo "===== KAGGLE7 SELF-REMOVAL STAGE26 START seed=$SEED $(date '+%F %T') ====="
echo "protocol=Kaggle WildLifeReID-10K ID-disjoint self-removal, train_ratio=0.7"
echo "epochs: rot=$ROT_EPOCHS adafreq=$ADAFREQ_EPOCHS hf=$HF_EPOCHS"

run_dataset GIRAFFE GiraffeZebraID giraffe giraffe || exit 1
run_dataset ZEBRA GiraffeZebraID zebra zebra || exit 1
run_dataset SEAL SealID "" seal || exit 1
run_dataset WHALESHARK WhaleSharkID "" whaleshark || exit 1
run_dataset LEOPARD LeopardID2022 "" leopard || exit 1
run_dataset ATRW ATRW "" atrw || exit 1
run_dataset IPANDA IPanda50 "" ipanda || exit 1

write_summary
echo "===== KAGGLE7 SELF-REMOVAL STAGE26 END $(date '+%F %T') ====="

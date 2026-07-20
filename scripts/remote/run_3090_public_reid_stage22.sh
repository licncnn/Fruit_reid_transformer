#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /home/bb/fruit_reid_venv_cloud/bin/activate

REPO=/home/bb/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/public_reid_stage22_3090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml
SEED=${SEED:-2027}
EPOCHS=${EPOCHS:-20}
ADA_EPOCHS=${ADA_EPOCHS:-30}
BATCH=${BATCH:-16}
LR=${LR:-0.002}

mkdir -p "$BASE_OUT"

wait_for_file_size() {
  local FILE="$1"
  local SIZE="$2"
  while true; do
    if [ -f "$FILE" ]; then
      local ACTUAL
      ACTUAL=$(stat -c %s "$FILE")
      if [ "$ACTUAL" = "$SIZE" ]; then
        return 0
      fi
      echo "===== wait file $FILE actual=$ACTUAL expected=$SIZE $(date '+%F %T') ====="
    else
      echo "===== wait file $FILE missing $(date '+%F %T') ====="
    fi
    sleep 300
  done
}

ensure_common() {
  wait_for_file_size "$PRETRAIN" 346292833
}

ensure_market() {
  ensure_common
  cd "$REPO/data"
  wait_for_file_size market1501.tar.gz 108945322
  [ -d market1501 ] || tar -xzf market1501.tar.gz
  cd "$REPO"
  python scripts/build_public_reid_manifests.py --data-root "$REPO/data" --datasets market 2>&1 | tee -a "$BASE_OUT/build_manifests.log"
}

ensure_prai() {
  ensure_common
  cd "$REPO/data"
  wait_for_file_size PRAI-1581.tar.gz 68443759
  [ -d PRAI-1581 ] || tar -xzf PRAI-1581.tar.gz
  cd "$REPO"
  python scripts/build_public_reid_manifests.py --data-root "$REPO/data" --datasets prai 2>&1 | tee -a "$BASE_OUT/build_manifests.log"
}

ensure_vrai() {
  ensure_common
  cd "$REPO/data"
  wait_for_file_size VRAI-20260615T152550Z-3-001.zip 1575205778
  mkdir -p VRAI
  if [ ! -f VRAI/VRAI/train_annotation.pkl ]; then
    unzip -oq VRAI-20260615T152550Z-3-001.zip -d VRAI
  fi
  cd VRAI/VRAI
  [ -d images_train ] || tar -xf images_train.tar
  [ -d images_dev ] || tar -xf images_dev.tar
  cd "$REPO"
  python scripts/build_public_reid_manifests.py --data-root "$REPO/data" --datasets vrai 2>&1 | tee -a "$BASE_OUT/build_manifests.log"
}

train_rot() {
  local TAG="$1" SPLIT="$2" MANIFEST="$3" OUT="$BASE_OUT/${TAG}_rottrans_seed${SEED}_e${EPOCHS}"
  if [ ! -f "$OUT/transformer_${EPOCHS}.pth" ]; then
    mkdir -p "$OUT"
    cd "$REPO/third_party/RotTrans"
    python train.py \
      --config_file "$ROT_CONFIG" \
      DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
      MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False \
      SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
      DATALOADER.NUM_INSTANCE 4 DATALOADER.NUM_WORKERS 4 SOLVER.LOG_PERIOD 50 SOLVER.EVAL_PERIOD 10 SOLVER.CHECKPOINT_PERIOD 10 \
      TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT" 2>&1 | tee -a "$OUT/run_console.log"
    local STATUS=${PIPESTATUS[0]}; [ "$STATUS" -eq 0 ] || return "$STATUS"
  fi
  eval_one rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$TAG" ""
}

train_ada() {
  local TAG="$1" SPLIT="$2" MANIFEST="$3" OUT="$BASE_OUT/${TAG}_adafreq_seed${SEED}_e${ADA_EPOCHS}"
  if [ ! -f "$OUT/transformer_${ADA_EPOCHS}.pth" ]; then
    mkdir -p "$OUT"
    cd "$REPO/third_party/AdaFreq"
    python train.py \
      --config_file "$ADAFREQ_CONFIG" \
      DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
      MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" MODEL.JPM True MODEL.NO_MARGIN True MODEL.IF_LABELSMOOTH off \
      SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$ADA_EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
      DATALOADER.NUM_INSTANCE 4 DATALOADER.NUM_WORKERS 4 SOLVER.LOG_PERIOD 50 SOLVER.EVAL_PERIOD 10 SOLVER.CHECKPOINT_PERIOD 10 \
      TEST.IMS_PER_BATCH 32 TEST.NECK_FEAT after OUTPUT_DIR "$OUT" 2>&1 | tee -a "$OUT/run_console.log"
    local STATUS=${PIPESTATUS[0]}; [ "$STATUS" -eq 0 ] || return "$STATUS"
  fi
  eval_one adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$TAG" "MODEL.JPM True MODEL.NO_MARGIN True MODEL.IF_LABELSMOOTH off TEST.NECK_FEAT after"
}

train_hf() {
  local MODE="$1" TAG="$2" SPLIT="$3" MANIFEST="$4"
  local REL="False" SUFFIX="hf_no_region"
  if [ "$MODE" = "rel" ]; then REL="True"; SUFFIX="hf_reliability"; fi
  local OUT="$BASE_OUT/${TAG}_${SUFFIX}_seed${SEED}_e${EPOCHS}"
  if [ ! -f "$OUT/transformer_${EPOCHS}.pth" ]; then
    mkdir -p "$OUT"
    cd "$REPO/third_party/RotTrans"
    python train.py \
      --config_file "$HF_CONFIG" \
      DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
      MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" \
      MODEL.HF_BRANCH True MODEL.HF_MASK_BRANCH True MODEL.HF_ATTENTION_MASK_BRANCH False MODEL.HF_MASK_STRATEGY frequency \
      MODEL.HF_MASK_RATIO 0.50 MODEL.HF_MASK_GRID "[21, 21]" MODEL.HF_ID_WEIGHT 0.05 MODEL.HF_TRIPLET_WEIGHT 0.05 \
      MODEL.HF_EXTRA_WEIGHT 0.05 MODEL.HF_CONSISTENCY_WEIGHT 0.03 MODEL.HF_CONSISTENCY_DETACH True \
      MODEL.HF_RELIABILITY_WEIGHTING "$REL" MODEL.HF_RELIABILITY_MIN_SCALE 0.25 MODEL.HF_RELIABILITY_GATE_MODE off \
      MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True MODEL.HF_REGION_ROT_VALID_MASK False \
      SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
      DATALOADER.NUM_INSTANCE 4 DATALOADER.NUM_WORKERS 4 SOLVER.LOG_PERIOD 50 SOLVER.EVAL_PERIOD 10 SOLVER.CHECKPOINT_PERIOD 10 \
      TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT" 2>&1 | tee -a "$OUT/run_console.log"
    local STATUS=${PIPESTATUS[0]}; [ "$STATUS" -eq 0 ] || return "$STATUS"
  fi
  eval_one rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$TAG" ""
}

eval_one() {
  local FRAMEWORK="$1" CONFIG="$2" MANIFEST="$3" SPLIT="$4" OUT="$5" TAG="$6" EXTRA="$7"
  cd "$REPO"
  for E in 10 20 30; do
    [ -f "$OUT/transformer_${E}.pth" ] || continue
    local JSON="$OUT/${TAG}_${SPLIT}_eval_e${E}.json"
    [ -f "$JSON" ] && continue
    # shellcheck disable=SC2086
    python scripts/eval_transformer_single_manifest.py \
      --framework "$FRAMEWORK" --repo-root "$REPO" --config-file "$CONFIG" --manifest "$MANIFEST" --split "$SPLIT" \
      --weight "$OUT/transformer_${E}.pth" --pretrain "$PRETRAIN" --batch-size 64 --device-id 0 --out "$JSON" $EXTRA \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}; [ "$STATUS" -eq 0 ] || return "$STATUS"
  done
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path
base = Path('/home/bb/Fruit_reid_transformer/outputs/RotTrans/public_reid_stage22_3090')
rows = []
for path in sorted(base.glob('*/*_eval_e*.json')):
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    m = data['metrics']
    method_dir = path.parent.name
    epoch = int(path.stem.rsplit('_e', 1)[1])
    rows.append((data['split'], method_dir, epoch, m['mAP']*100, m['rank1']*100, m['mINP']*100, str(path)))
best = {}
for r in rows:
    key = (r[0], r[1])
    if key not in best or (r[3], r[4], r[5]) > (best[key][3], best[key][4], best[key][5]):
        best[key] = r
with (base/'stage22_all_rows.tsv').open('w') as f:
    f.write('split\tmethod_dir\tepoch\tmAP\trank1\tmINP\tjson\n')
    for r in rows:
        f.write(f'{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.2f}\t{r[4]:.2f}\t{r[5]:.2f}\t{r[6]}\n')
with (base/'stage22_best_rows.tsv').open('w') as f:
    f.write('split\tmethod_dir\tepoch\tmAP\trank1\tmINP\tjson\n')
    for r in best.values():
        f.write(f'{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.2f}\t{r[4]:.2f}\t{r[5]:.2f}\t{r[6]}\n')
print((base/'stage22_best_rows.tsv').read_text())
PY
}

run_dataset() {
  local TAG="$1" SPLIT="$2" MANIFEST="$3"
  echo "===== RUN $TAG $(date '+%F %T') ====="
  train_rot "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  train_ada "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  train_hf noreg "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  train_hf rel "$TAG" "$SPLIT" "$MANIFEST" || { write_summary; return 1; }
  write_summary
}

echo "===== PUBLIC REID STAGE22 START $(date '+%F %T') ====="
ensure_market
run_dataset MARKET market1501 "$REPO/data/public_reid_manifests/market1501_standard_manifest.json" || exit 1
ensure_prai
run_dataset PRAI prai1581 "$REPO/data/public_reid_manifests/prai1581_official_partition_manifest.json" || exit 1
ensure_vrai
run_dataset VRAI vrai_dev "$REPO/data/public_reid_manifests/vrai_dev_manifest.json" || exit 1
echo "===== PUBLIC REID STAGE22 END $(date '+%F %T') ====="

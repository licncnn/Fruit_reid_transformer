#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/protocol_split_stage21_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

SEED=${SEED:-2027}
ROT_EPOCHS=${ROT_EPOCHS:-20}
HF_EPOCHS=${HF_EPOCHS:-20}
ADAFREQ_EPOCHS=${ADAFREQ_EPOCHS:-40}
CHECKPOINT_PERIOD=${CHECKPOINT_PERIOD:-10}
EVAL_PERIOD=${EVAL_PERIOD:-10}
BATCH=${BATCH:-16}
NUM_INSTANCE=${NUM_INSTANCE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
LR=${LR:-0.002}

mkdir -p "$BASE_OUT"

echo "===== STAGE21 PROTOCOL SPLIT START $(date '+%F %T') ====="
echo "repo=$REPO seed=$SEED rot_epochs=$ROT_EPOCHS hf_epochs=$HF_EPOCHS adafreq_epochs=$ADAFREQ_EPOCHS"
cd "$REPO"
python scripts/build_protocol_stage21_manifests.py --repo-root "$REPO" --seed 42 2>&1 | tee "$BASE_OUT/build_manifests.log"

ATRW_MANIFEST=$REPO/data/adafreq_wildlife/manifests/stage21_atrw_official_train_metadata_test_self_removal.json
IPANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/stage21_ipanda50_split0_self_removal.json
WHALE_ID_MANIFEST=$REPO/data/adafreq_wildlife/manifests/stage21_whalesharkid_iddisjoint_seed42_self_removal.json
WHALE_META_MANIFEST=$REPO/data/adafreq_wildlife/manifests/stage21_whalesharkid_kaggle_metadata_split_self_removal.json

train_rot_if_needed() {
  local OUT="$1"
  shift
  local FINAL="$OUT/transformer_${ROT_EPOCHS}.pth"
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN RotTrans existing $FINAL ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

train_hf_if_needed() {
  local OUT="$1"
  shift
  local FINAL="$OUT/transformer_${HF_EPOCHS}.pth"
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN HF existing $FINAL ====="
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
  local FINAL="$OUT/transformer_${ADAFREQ_EPOCHS}.pth"
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN AdaFreq existing $FINAL ====="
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
  for E in 10 20 30 40; do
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
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_rottrans() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L0_rottrans_seed${SEED}_b${BATCH}_lr2e3_e${ROT_EPOCHS}"
  echo "===== TRAIN $TAG RotTrans seed=$SEED START $(date '+%F %T') ====="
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
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L1_adafreq_seed${SEED}_b${BATCH}_lr2e3_e${ADAFREQ_EPOCHS}"
  echo "===== TRAIN $TAG AdaFreq seed=$SEED START $(date '+%F %T') ====="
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

run_hf_no_region() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L2_hf_no_region_seed${SEED}_r050_b${BATCH}_lr2e3_e${HF_EPOCHS}"
  echo "===== TRAIN $TAG HF no region seed=$SEED START $(date '+%F %T') ====="
  train_hf_if_needed "$OUT" \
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
    MODEL.HF_RELIABILITY_WEIGHTING False \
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
  echo "===== TRAIN $TAG HF no region seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_hf_reliability() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local OUT="$BASE_OUT/${TAG}_L3_hf_reliability_seed${SEED}_r050_min025_b${BATCH}_lr2e3_e${HF_EPOCHS}"
  echo "===== TRAIN $TAG HF reliability seed=$SEED START $(date '+%F %T') ====="
  train_hf_if_needed "$OUT" \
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
    MODEL.HF_RELIABILITY_WEIGHTING True \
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
  echo "===== TRAIN $TAG HF reliability seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_dataset() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  echo "===== DATASET $TAG split=$SPLIT manifest=$MANIFEST START $(date '+%F %T') ====="
  run_rottrans "$TAG" "$SPLIT" "$MANIFEST" || return $?
  run_adafreq "$TAG" "$SPLIT" "$MANIFEST" || return $?
  run_hf_no_region "$TAG" "$SPLIT" "$MANIFEST" || return $?
  run_hf_reliability "$TAG" "$SPLIT" "$MANIFEST" || return $?
  echo "===== DATASET $TAG END $(date '+%F %T') ====="
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

repo = Path("/root/Fruit_reid_transformer")
base = repo / "outputs/RotTrans/protocol_split_stage21_4090"
seed = 2027
datasets = [
    ("ATRW_OFFICIAL", "atrw_official"),
    ("IPANDA_SPLIT0", "ipanda50_split0"),
    ("WHALE_IDDISJOINT", "whaleshark_iddisjoint"),
    ("WHALE_METADATA", "whaleshark_metadata"),
]
methods = [
    ("RotTrans", "L0_rottrans"),
    ("AdaFreq", "L1_adafreq"),
    ("HF no region", "L2_hf_no_region"),
    ("HF reliability only", "L3_hf_reliability"),
]

def rows_for(tag, split, method, key):
    rows = []
    for out in sorted(base.glob(f"{tag}_{key}_seed{seed}_*")):
        for path in sorted(out.glob(f"{split}_self_eval_e*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            epoch = int(path.stem.rsplit("_e", 1)[1])
            m = data["metrics"]
            rows.append(
                {
                    "dataset": tag,
                    "split": split,
                    "method": method,
                    "epoch": epoch,
                    "mAP": m["mAP"] * 100,
                    "rank1": m["rank1"] * 100,
                    "mINP": m["mINP"] * 100,
                    "json": str(path),
                }
            )
    return rows

all_rows = []
best_rows = []
for tag, split in datasets:
    for method, key in methods:
        rows = rows_for(tag, split, method, key)
        all_rows.extend(rows)
        if rows:
            best_rows.append(max(rows, key=lambda r: (r["mAP"], r["rank1"], r["mINP"])))

def write_tsv(path, rows):
    headers = ["dataset", "split", "method", "epoch", "mAP", "rank1", "mINP", "json"]
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(headers) + "\n")
        for r in rows:
            f.write(
                "\t".join(
                    [
                        str(r[h]) if h not in {"mAP", "rank1", "mINP"} else f"{r[h]:.2f}"
                        for h in headers
                    ]
                )
                + "\n"
            )

write_tsv(base / "stage21_all_eval_rows.tsv", all_rows)
write_tsv(base / "stage21_best_eval_rows.tsv", best_rows)
print("===== stage21_best_eval_rows.tsv =====")
print((base / "stage21_best_eval_rows.tsv").read_text(encoding="utf-8"))
PY
}

run_dataset ATRW_OFFICIAL atrw_official "$ATRW_MANIFEST" || { write_summary; exit 1; }
write_summary
run_dataset IPANDA_SPLIT0 ipanda50_split0 "$IPANDA_MANIFEST" || { write_summary; exit 1; }
write_summary
run_dataset WHALE_IDDISJOINT whaleshark_iddisjoint "$WHALE_ID_MANIFEST" || { write_summary; exit 1; }
write_summary
run_dataset WHALE_METADATA whaleshark_metadata "$WHALE_META_MANIFEST" || { write_summary; exit 1; }
write_summary

echo "===== STAGE21 PROTOCOL SPLIT END $(date '+%F %T') ====="

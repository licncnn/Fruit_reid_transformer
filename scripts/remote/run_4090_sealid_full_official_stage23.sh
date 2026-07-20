#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/sealid_full_official_stage23_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml
MANIFEST=$REPO/data/adafreq_wildlife/manifests/sealid_full_official_database_query.json
SPLIT=seal_full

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

eval_manifest_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local OUT="$3"
  local PREFIX="$4"
  shift 4
  local EXTRA_OPTS=("$@")
  cd "$REPO"
  for E in 10 20 30 40; do
    local WEIGHT="$OUT/transformer_${E}.pth"
    local JSON="$OUT/${PREFIX}_eval_e${E}.json"
    if [ ! -f "$WEIGHT" ]; then
      continue
    fi
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    python scripts/eval_transformer_single_manifest.py \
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
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_rottrans() {
  local OUT="$BASE_OUT/SEAL_FULL_L0_rottrans_seed${SEED}_b${BATCH}_lr2e3_e${ROT_EPOCHS}"
  echo "===== TRAIN SEAL_FULL RotTrans seed=$SEED START $(date '+%F %T') ====="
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
    SOLVER.LOG_PERIOD 20 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" \
    SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN SEAL_FULL RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_manifest_if_needed rottrans "$ROT_CONFIG" "$OUT" "$SPLIT"
}

run_adafreq() {
  local OUT="$BASE_OUT/SEAL_FULL_L1_adafreq_seed${SEED}_b${BATCH}_lr2e3_e${ADAFREQ_EPOCHS}"
  echo "===== TRAIN SEAL_FULL AdaFreq seed=$SEED START $(date '+%F %T') ====="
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
    SOLVER.LOG_PERIOD 20 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" \
    SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 \
    TEST.NECK_FEAT after \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN SEAL_FULL AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_manifest_if_needed adafreq "$ADAFREQ_CONFIG" "$OUT" "$SPLIT" \
    MODEL.JPM True MODEL.NO_MARGIN True MODEL.IF_LABELSMOOTH off TEST.NECK_FEAT after
}

run_hf_no_region() {
  local OUT="$BASE_OUT/SEAL_FULL_L2_hf_no_region_seed${SEED}_r050_b${BATCH}_lr2e3_e${HF_EPOCHS}"
  echo "===== TRAIN SEAL_FULL HF no region seed=$SEED START $(date '+%F %T') ====="
  train_hf_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True MODEL.HF_MASK_BRANCH True MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency MODEL.HF_MASK_RATIO 0.50 MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 MODEL.HF_TRIPLET_WEIGHT 0.05 MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING False \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK False MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$HF_EPOCHS" SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS "$NUM_WORKERS" SOLVER.LOG_PERIOD 20 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN SEAL_FULL HF no region seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_manifest_if_needed rottrans "$HF_CONFIG" "$OUT" "$SPLIT"
}

run_hf_reliability() {
  local OUT="$BASE_OUT/SEAL_FULL_L3_hf_reliability_seed${SEED}_r050_min025_b${BATCH}_lr2e3_e${HF_EPOCHS}"
  echo "===== TRAIN SEAL_FULL HF reliability seed=$SEED START $(date '+%F %T') ====="
  train_hf_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True MODEL.HF_MASK_BRANCH True MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency MODEL.HF_MASK_RATIO 0.50 MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 MODEL.HF_TRIPLET_WEIGHT 0.05 MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True MODEL.HF_RELIABILITY_MIN_SCALE 0.25 MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK False MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$HF_EPOCHS" SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS "$NUM_WORKERS" SOLVER.LOG_PERIOD 20 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
    TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN SEAL_FULL HF reliability seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_manifest_if_needed rottrans "$HF_CONFIG" "$OUT" "$SPLIT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path("/root/Fruit_reid_transformer/outputs/RotTrans/sealid_full_official_stage23_4090")
methods = [
    ("RotTrans", "L0_rottrans"),
    ("AdaFreq", "L1_adafreq"),
    ("HF no region", "L2_hf_no_region"),
    ("HF reliability only", "L3_hf_reliability"),
]
rows = []
for method, key in methods:
    for out in sorted(base.glob(f"SEAL_FULL_{key}_seed2027_*")):
        for path in sorted(out.glob("seal_full_eval_e*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            epoch = int(path.stem.rsplit("_e", 1)[1])
            m = data["metrics"]
            rows.append({
                "dataset": "SEAL_FULL_OFFICIAL",
                "split": "seal_full",
                "method": method,
                "epoch": epoch,
                "mAP": m["mAP"] * 100,
                "rank1": m["rank1"] * 100,
                "mINP": m["mINP"] * 100,
                "rank5": m.get("rank5", 0) * 100,
                "rank10": m.get("rank10", 0) * 100,
                "json": str(path),
            })
best = []
for method, _key in methods:
    cand = [row for row in rows if row["method"] == method]
    if cand:
        best.append(max(cand, key=lambda r: (r["mAP"], r["rank1"], r["mINP"])))

headers = ["dataset", "split", "method", "epoch", "mAP", "rank1", "rank5", "rank10", "mINP", "json"]
def write(path, data):
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(headers) + "\n")
        for r in data:
            f.write("\t".join(str(r[h]) if h not in {"mAP", "rank1", "rank5", "rank10", "mINP"} else f"{r[h]:.2f}" for h in headers) + "\n")
write(base / "seal_full_stage23_all_eval_rows.tsv", rows)
write(base / "seal_full_stage23_best_eval_rows.tsv", best)
print((base / "seal_full_stage23_best_eval_rows.tsv").read_text(encoding="utf-8"))
PY
}

echo "===== SEALID FULL OFFICIAL STAGE23 START $(date '+%F %T') ====="
cd "$REPO"
python scripts/build_sealid_full_manifest.py \
  --root "$REPO/data/sealid_full_official/full images" \
  --out "$MANIFEST" 2>&1 | tee "$BASE_OUT/build_manifest.log"
run_rottrans || { write_summary; exit 1; }
write_summary
run_adafreq || { write_summary; exit 1; }
write_summary
run_hf_no_region || { write_summary; exit 1; }
write_summary
run_hf_reliability || { write_summary; exit 1; }
write_summary
echo "===== SEALID FULL OFFICIAL STAGE23 END $(date '+%F %T') ====="

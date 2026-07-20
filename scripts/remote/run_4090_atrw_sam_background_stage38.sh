#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

source /root/fruit_reid_venv_cloud/bin/activate

REPO=${REPO:-/root/Fruit_reid_transformer}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/atrw_sam_background_stage38_4090}
STAGE26_OUT=$REPO/outputs/RotTrans/kaggle7_selfremoval_seed2027_stage26_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle7_stage26/atrw_seed2027_self_removal.json
SPLIT=atrw
IMAGE_ROOT=/home/aa/datasets/wildlifereid-10k/extracted/images/ATRW/atrw_reid_train
MASK_ROOT=${MASK_ROOT:-$REPO/data/adafreq_wildlife/atrw_object_masks_sam_vit_b_centerfix}
SAM_CKPT=$REPO/weights/SAM/sam_vit_b_01ec64.pth
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml

SEED=${SEED:-2027}
MAX_EPOCHS=${MAX_EPOCHS:-20}
BATCH=${BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-64}
LR=${LR:-0.002}
NUM_INSTANCE=${NUM_INSTANCE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
EVAL_PERIOD=${EVAL_PERIOD:-10}
CHECKPOINT_PERIOD=${CHECKPOINT_PERIOD:-10}

mkdir -p "$BASE_OUT" "$MASK_ROOT"

ensure_masks() {
  local MANIFEST_JSON="$MASK_ROOT/mask_manifest.json"
  if [ -f "$MANIFEST_JSON" ]; then
    cd "$REPO" || return 1
    MASK_MANIFEST="$MANIFEST_JSON" python3 - <<'PY'
import json
import os
from pathlib import Path
p = Path(os.environ["MASK_MANIFEST"])
try:
    d = json.loads(p.read_text(encoding="utf-8"))
    ok = int(d.get("count", 0)) >= 5000 and d.get("foreground_convention") == "white_is_object_foreground"
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
    if [ $? -eq 0 ]; then
      echo "===== SKIP ATRW SAM masks existing $MANIFEST_JSON ====="
      return 0
    fi
  fi
  cd "$REPO" || return 1
  echo "===== GENERATE ATRW SAM MASKS START $(date '+%F %T') ====="
  python3 scripts/generate_manifest_sam_masks.py \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --out-dir "$MASK_ROOT" \
    --sam-checkpoint "$SAM_CKPT" \
    --sam-model-type vit_b \
    --device auto \
    --include-train \
    --include-eval \
    --centerfix \
    2>&1 | tee "$BASE_OUT/sam_mask_generation.log"
  local status=${PIPESTATUS[0]}
  echo "===== GENERATE ATRW SAM MASKS END status=$status $(date '+%F %T') ====="
  return "$status"
}

hf_base_opts=(
  MODEL.HF_BRANCH True
  MODEL.HF_MASK_BRANCH True
  MODEL.HF_ATTENTION_MASK_BRANCH False
  MODEL.HF_MASK_STRATEGY frequency
  MODEL.HF_MASK_RATIO 0.50
  MODEL.HF_MASK_GRID "[21, 21]"
  MODEL.HF_ID_WEIGHT 0.05
  MODEL.HF_TRIPLET_WEIGHT 0.05
  MODEL.HF_EXTRA_WEIGHT 0.05
  MODEL.HF_CONSISTENCY_WEIGHT 0.03
  MODEL.HF_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK False
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_REGION_ROT_WARMUP_MODE constant
  MODEL.HF_IDENTITY_RELIABILITY_MODE off
  MODEL.HF_RELIABILITY_PERSISTENCE_MODE off
)

common_train_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$MANIFEST"
  DATASETS.EVAL_SPLIT "$SPLIT"
  MODEL.PRETRAIN_PATH "$PRETRAIN"
  MODEL.DEVICE_ID "'0'"
  SOLVER.SEED "$SEED"
  SOLVER.MAX_EPOCHS "$MAX_EPOCHS"
  SOLVER.BASE_LR "$LR"
  SOLVER.IMS_PER_BATCH "$BATCH"
  DATALOADER.NUM_INSTANCE "$NUM_INSTANCE"
  DATALOADER.NUM_WORKERS "$NUM_WORKERS"
  SOLVER.LOG_PERIOD 50
  SOLVER.EVAL_PERIOD "$EVAL_PERIOD"
  SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD"
  TEST.IMS_PER_BATCH 32
)

object_opts=(
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_OBJECT_INNER_ERODE 1
  MODEL.HF_OBJECT_EDGE_WEIGHT 0.50
  MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00
)

train_variant_if_needed() {
  local NAME="$1"
  shift 1
  local OUT="$BASE_OUT/ATRW_${NAME}_seed${SEED}_e${MAX_EPOCHS}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME existing $OUT/transformer_${MAX_EPOCHS}.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN ATRW $NAME START $(date '+%F %T') ====="
  python3 train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local status=${PIPESTATUS[0]}
  echo "===== TRAIN ATRW $NAME END status=$status $(date '+%F %T') ====="
  return "$status"
}

eval_self_if_needed() {
  local NAME="$1"
  local OUT="$BASE_OUT/ATRW_${NAME}_seed${SEED}_e${MAX_EPOCHS}"
  local JSON="$OUT/atrw_self_eval_e${MAX_EPOCHS}.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP EVAL $NAME existing $JSON ====="
    return 0
  fi
  cd "$REPO" || return 1
  echo "===== EVAL ATRW $NAME START $(date '+%F %T') ====="
  python3 scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --weight "$OUT/transformer_${MAX_EPOCHS}.pth" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$JSON" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee "$OUT/self_eval_e${MAX_EPOCHS}.log"
  local status=${PIPESTATUS[0]}
  echo "===== EVAL ATRW $NAME END status=$status $(date '+%F %T') ====="
  return "$status"
}

run_diagnostic() {
  local LABEL="$1"
  local FRAMEWORK="$2"
  local CONFIG="$3"
  local WEIGHT="$4"
  shift 4
  local EXTRA_OPTS=("$@")
  local SAFE_LABEL
  SAFE_LABEL=$(echo "$LABEL" | tr ' /+' '___')
  local OUT="$BASE_OUT/diagnostics/${SAFE_LABEL}.json"
  if [ -f "$OUT" ]; then
    echo "===== SKIP DIAG $LABEL existing $OUT ====="
    return 0
  fi
  mkdir -p "$BASE_OUT/diagnostics"
  cd "$REPO" || return 1
  echo "===== DIAG $LABEL START $(date '+%F %T') ====="
  python3 scripts/eval_manifest_mask_background_diagnostic.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
    --manifest "$MANIFEST" \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --split "$SPLIT" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT" \
    "${EXTRA_OPTS[@]}" \
    2>&1 | tee "$BASE_OUT/diagnostics/${SAFE_LABEL}.log"
  local status=${PIPESTATUS[0]}
  echo "===== DIAG $LABEL END status=$status $(date '+%F %T') ====="
  return "$status"
}

write_summary() {
  cd "$REPO" || return 1
  BASE_OUT="$BASE_OUT" STAGE26_OUT="$STAGE26_OUT" python3 - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["BASE_OUT"])
stage26 = Path(os.environ["STAGE26_OUT"])
items = [
    ("Baseline", stage26 / "ATRW_rottrans_seed2027_e20" / "atrw_self_eval_e20.json"),
    ("HFA-NoRW", stage26 / "ATRW_hf_no_region_seed2027_e20" / "atrw_self_eval_e20.json"),
    ("HFA-RW", stage26 / "ATRW_hf_reliability_only_seed2027_e20" / "atrw_self_eval_e20.json"),
    ("SAM-old", base / "ATRW_sam_old_reliability_seed2027_e20" / "atrw_self_eval_e20.json"),
    ("RA-v1 outside penalty", base / "ATRW_ra_v1_outside_penalty_seed2027_e20" / "atrw_self_eval_e20.json"),
]
rows = []
for name, path in items:
    row = {"method": name, "json": str(path)}
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        m = d.get("metrics") or d.get("results", {}).get("atrw") or d.get("results", {}).get("normal") or {}
        row.update({
            "mAP": float(m.get("mAP", 0.0)) * 100.0,
            "rank1": float(m.get("rank1", m.get("Rank-1", 0.0))) * 100.0,
            "mINP": float(m.get("mINP", 0.0)) * 100.0,
        })
    else:
        row["missing"] = str(path)
    rows.append(row)

out = base / "atrw_stage38_standard_reid_summary.tsv"
with out.open("w", encoding="utf-8") as f:
    f.write("method\tmAP\trank1\tmINP\tjson\tmissing\n")
    for r in rows:
        f.write(f"{r['method']}\t{r.get('mAP','')}\t{r.get('rank1','')}\t{r.get('mINP','')}\t{r['json']}\t{r.get('missing','')}\n")
print(out.read_text(encoding="utf-8"))

diag_rows = []
for path in sorted((base / "diagnostics").glob("*.json")):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    for row in d.get("results", []):
        row = dict(row)
        row["method_file"] = path.stem
        diag_rows.append(row)
diag = base / "atrw_stage38_diagnostics_summary.tsv"
if diag_rows:
    fields = ["method_file", "variant", "mAP", "rank1", "mINP", "mAP_drop", "rank1_drop", "mINP_drop", "eval_mode", "num_query", "num_gallery"]
    with diag.open("w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for r in diag_rows:
            f.write("\t".join(str(r.get(k, "")) for k in fields) + "\n")
    print(diag.read_text(encoding="utf-8"))
PY
}

echo "===== ATRW SAM BACKGROUND STAGE38 START $(date '+%F %T') ====="
echo "repo=$REPO manifest=$MANIFEST split=$SPLIT mask_root=$MASK_ROOT"

ensure_masks || { write_summary; exit 1; }

train_variant_if_needed sam_old_reliability \
  MODEL.HF_RELIABILITY_WEIGHTING True \
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
  MODEL.HF_RELIABILITY_GATE_MODE off \
  MODEL.HF_OBJECT_MASK_MODE old_reliability \
  "${object_opts[@]}" || { write_summary; exit 1; }
eval_self_if_needed sam_old_reliability || { write_summary; exit 1; }

train_variant_if_needed ra_v1_outside_penalty \
  MODEL.HF_RELIABILITY_WEIGHTING True \
  MODEL.HF_RELIABILITY_SCORE_MODE object_outside_only \
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
  MODEL.HF_RELIABILITY_GATE_MODE off \
  MODEL.HF_OBJECT_MASK_MODE region_aware \
  "${object_opts[@]}" || { write_summary; exit 1; }
eval_self_if_needed ra_v1_outside_penalty || { write_summary; exit 1; }

run_diagnostic Baseline rottrans "$ROT_CONFIG" "$STAGE26_OUT/ATRW_rottrans_seed2027_e20/transformer_20.pth" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || { write_summary; exit 1; }
run_diagnostic HFA-NoRW rottrans "$HF_CONFIG" "$STAGE26_OUT/ATRW_hf_no_region_seed2027_e20/transformer_20.pth" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || { write_summary; exit 1; }
run_diagnostic HFA-RW rottrans "$HF_CONFIG" "$STAGE26_OUT/ATRW_hf_reliability_only_seed2027_e20/transformer_20.pth" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || { write_summary; exit 1; }
run_diagnostic SAM-old rottrans "$HF_CONFIG" "$BASE_OUT/ATRW_sam_old_reliability_seed2027_e20/transformer_20.pth" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || { write_summary; exit 1; }
run_diagnostic RA-v1 rottrans "$HF_CONFIG" "$BASE_OUT/ATRW_ra_v1_outside_penalty_seed2027_e20/transformer_20.pth" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || { write_summary; exit 1; }

write_summary
echo "===== ATRW SAM BACKGROUND STAGE38 END $(date '+%F %T') ====="

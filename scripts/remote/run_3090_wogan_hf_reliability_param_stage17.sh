#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_linux_deranged.json
BASE_OUT=$REPO/outputs/RotTrans/wogan_hf_reliability_param_stage17_3090
SEED=2027

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

common_train_opts() {
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 64
}

hf_reliability_base_opts=(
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
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

build_manifest_if_needed() {
  if [ -f "$MANIFEST" ]; then
    echo "===== SKIP manifest existing $MANIFEST ====="
    return 0
  fi
  cd "$REPO"
  python scripts/build_wogan_manifest.py \
    --root "$IMAGE_ROOT" \
    --out "$MANIFEST" \
    --remote-root "$IMAGE_ROOT" \
    --seed 42 \
    --train-shots 2 \
    --gallery-shots 2 \
    --derange-gallery
}

train_variant_if_needed() {
  local LABEL="$1"
  local OUT="$2"
  shift 2
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN $LABEL existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN $LABEL START $(date '+%F %T') ====="
  python train.py \
    --config_file "$HF_CONFIG" \
    $(common_train_opts) \
    "${hf_reliability_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $LABEL END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local LABEL="$1"
  local OUT="$2"
  local OUT_JSON="$3"
  shift 3
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL existing $OUT_JSON ====="
    return 0
  fi
  cd "$REPO"
  echo "===== EVAL $LABEL START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --weight "$OUT/transformer_20.pth" \
    --pretrain "$PRETRAIN" \
    --batch-size 96 \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    "${hf_reliability_base_opts[@]}" \
    "$@" \
    2>&1 | tee "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $LABEL END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  PARAM_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["PARAM_OUT"])
rows = []
for path in sorted(base.glob("*__seed*_eval_e20.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["results"]["normal"]
    parts = path.stem.split("__")
    rows.append({
        "experiment": parts[0],
        "seed": parts[1].replace("seed", "").replace("_eval_e20", "") if len(parts) > 1 else "",
        "mAP": metrics["mAP"] * 100.0,
        "rank1": metrics["rank1"] * 100.0,
        "mINP": metrics["mINP"] * 100.0,
        "num_query": metrics.get("num_query", ""),
        "num_gallery": metrics.get("num_gallery", ""),
        "source": str(path),
    })

fields = ["experiment", "seed", "mAP", "rank1", "mINP", "num_query", "num_gallery", "source"]
with (base / "wogan_param_stage17_rows.tsv").open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    groups[row["experiment"]].append(row)
summary_fields = ["experiment", "n", "mAP_mean", "rank1_mean", "mINP_mean"]
with (base / "wogan_param_stage17_summary.tsv").open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for exp, vals in sorted(groups.items()):
        row = {
            "experiment": exp,
            "n": len(vals),
            "mAP_mean": sum(v["mAP"] for v in vals) / len(vals),
            "rank1_mean": sum(v["rank1"] for v in vals) / len(vals),
            "mINP_mean": sum(v["mINP"] for v in vals) / len(vals),
        }
        handle.write("\t".join(str(row[field]) for field in summary_fields) + "\n")

print((base / "wogan_param_stage17_summary.tsv").read_text(encoding="utf-8"))
PY
}

run_min_scale_sweep() {
  for SCALE in 0.00 0.50 1.00; do
    local TAG=${SCALE/./}
    local OUT="$BASE_OUT/minscale_${TAG}_seed${SEED}"
    train_variant_if_needed "min_scale=$SCALE" "$OUT" MODEL.HF_RELIABILITY_MIN_SCALE "$SCALE" || return $?
    eval_variant_if_needed "min_scale=$SCALE" "$OUT" "$BASE_OUT/minscale_${TAG}__seed${SEED}_eval_e20.json" MODEL.HF_RELIABILITY_MIN_SCALE "$SCALE" || return $?
    write_summary || true
  done
}

run_score_mode_sweep() {
  for MODE in area connectivity area_x_connectivity; do
    local OUT="$BASE_OUT/score_${MODE}_seed${SEED}"
    train_variant_if_needed "score_mode=$MODE" "$OUT" MODEL.HF_RELIABILITY_SCORE_MODE "$MODE" || return $?
    eval_variant_if_needed "score_mode=$MODE" "$OUT" "$BASE_OUT/score_${MODE}__seed${SEED}_eval_e20.json" MODEL.HF_RELIABILITY_SCORE_MODE "$MODE" || return $?
    write_summary || true
  done
}

run_hf_weight_sweep() {
  for W in 0.03 0.10; do
    local TAG=${W/./}
    local OUT="$BASE_OUT/hfweight_${TAG}_seed${SEED}"
    train_variant_if_needed "hf_weight=$W" "$OUT" \
      MODEL.HF_ID_WEIGHT "$W" \
      MODEL.HF_TRIPLET_WEIGHT "$W" \
      MODEL.HF_EXTRA_WEIGHT "$W" || return $?
    eval_variant_if_needed "hf_weight=$W" "$OUT" "$BASE_OUT/hfweight_${TAG}__seed${SEED}_eval_e20.json" \
      MODEL.HF_ID_WEIGHT "$W" \
      MODEL.HF_TRIPLET_WEIGHT "$W" \
      MODEL.HF_EXTRA_WEIGHT "$W" || return $?
    write_summary || true
  done
}

STATUS=0
echo "===== WOGAN HF RELIABILITY PARAM STAGE17 3090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
nvidia-smi || true
build_manifest_if_needed || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_min_scale_sweep || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_score_mode_sweep || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_hf_weight_sweep || STATUS=$?; fi
write_summary || true
echo "===== WOGAN HF RELIABILITY PARAM STAGE17 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

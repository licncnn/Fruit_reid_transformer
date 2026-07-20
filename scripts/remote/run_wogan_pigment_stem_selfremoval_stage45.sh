#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
ROLE=${1:-pigment}
SERVER_TAG=${SERVER_TAG:-stage45}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_pigment_stem_selfremoval_stage45_${SERVER_TAG}_${ROLE}}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT=${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
if [ ! -d "$MASK_ROOT" ]; then
  MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b
fi
if [ ! -d "$MASK_ROOT" ]; then
  MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks
fi
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

STEM_DATA_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1_stem_crops_stage45
STEM_IMAGE_ROOT=$STEM_DATA_ROOT/images
STEM_SPLIT_DIR=$STEM_DATA_ROOT/splits
STEM_TRAIN_MANIFEST=$STEM_SPLIT_DIR/wogan_stem_crops_stage45_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
STEM_TEST_MANIFEST=$STEM_SPLIT_DIR/wogan_stem_crops_stage45_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

SEEDS_STR=${SEEDS:-"2027"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
RUN_DIAG=${RUN_DIAG:-1}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

build_self_manifest_if_needed() {
  cd "$REPO" || return 1
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    return 0
  fi
  python scripts/build_wogan_open_set_self_removal_manifest.py \
    --root "$IMAGE_ROOT" \
    --out-train "$TRAIN_MANIFEST" \
    --out-test "$TEST_MANIFEST" \
    --remote-root "$IMAGE_ROOT" \
    --seed 42 \
    --train-ids 97 \
    --val-ids 21 \
    --test-ids 21
}

build_stem_dataset_if_needed() {
  cd "$REPO" || return 1
  if [ ! -f "$STEM_DATA_ROOT/stem_crop_summary.json" ]; then
    python scripts/build_wogan_stem_crop_dataset_stage45.py \
      --image-root "$IMAGE_ROOT" \
      --mask-root "$MASK_ROOT" \
      --out-root "$STEM_DATA_ROOT" \
      --crop-size 160 \
      --visual-cases 60
  fi
  mkdir -p "$STEM_SPLIT_DIR"
  if [ -f "$STEM_TRAIN_MANIFEST" ] && [ -f "$STEM_TEST_MANIFEST" ]; then
    return 0
  fi
  python scripts/build_wogan_open_set_self_removal_manifest.py \
    --root "$STEM_IMAGE_ROOT" \
    --out-train "$STEM_TRAIN_MANIFEST" \
    --out-test "$STEM_TEST_MANIFEST" \
    --remote-root "$STEM_IMAGE_ROOT" \
    --seed 42 \
    --train-ids 97 \
    --val-ids 21 \
    --test-ids 21
}

common_train_opts=()
set_common_train_opts() {
  local SEED="$1"
  local MANIFEST="$2"
  common_train_opts=(
    DATASETS.NAMES apple_manifest_reid
    DATASETS.ROOT_DIR "$REPO/data"
    DATASETS.SPLIT_FILE "$MANIFEST"
    DATASETS.EVAL_SPLIT normal
    MODEL.PRETRAIN_PATH "$PRETRAIN"
    MODEL.DEVICE_ID "'0'"
    SOLVER.SEED "$SEED"
    SOLVER.MAX_EPOCHS "$MAX_EPOCHS"
    SOLVER.BASE_LR 0.002
    SOLVER.IMS_PER_BATCH "$TRAIN_BATCH"
    DATALOADER.NUM_INSTANCE 4
    DATALOADER.NUM_WORKERS 4
    SOLVER.LOG_PERIOD 50
    SOLVER.EVAL_PERIOD 5
    SOLVER.CHECKPOINT_PERIOD 5
    TEST.IMS_PER_BATCH "$EVAL_BATCH"
    INPUT.PADDING 10
    INPUT.RE_PROB 0.5
  )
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
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_IDENTITY_RELIABILITY_MODE off
  MODEL.HF_RELIABILITY_PERSISTENCE_MODE off
)

rw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
)

object_clean_opts=(
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY ones
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 8
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS True
  MODEL.HF_PIGMENT_HIGHLIGHT_VALUE_THRESHOLD 0.92
  MODEL.HF_PIGMENT_HIGHLIGHT_SATURATION_THRESHOLD 0.30
)

train_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  local MANIFEST="$3"
  local USE_HF="$4"
  shift 4
  local OUT="$BASE_OUT/${NAME}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED" "$MANIFEST"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN $NAME seed=$SEED role=$ROLE START $(date '+%F %T') ====="
  if [ "$USE_HF" = "1" ]; then
    python train.py --config_file "$HF_CONFIG" \
      "${common_train_opts[@]}" \
      "${hf_base_opts[@]}" \
      "$@" \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  else
    python train.py --config_file "$HF_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.HF_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $NAME seed=$SEED role=$ROLE END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  local MANIFEST="$3"
  local TEST_IMAGE_ROOT="$4"
  local OUT_JSON="$BASE_OUT/${NAME}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $NAME seed=$SEED existing ====="
    return 0
  fi
  local WEIGHT="$BASE_OUT/${NAME}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL $NAME seed=$SEED selfremoval START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --split normal \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $NAME seed=$SEED selfremoval END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

run_variant() {
  local SEED="$1"
  local NAME="$2"
  local MANIFEST="$3"
  local USE_HF="$4"
  shift 4
  train_variant_if_needed "$SEED" "$NAME" "$MANIFEST" "$USE_HF" "$@" || return 1
  eval_variant_if_needed "$SEED" "$NAME" "$TEST_MANIFEST" "$IMAGE_ROOT" || return 1
}

run_stem_variant() {
  local SEED="$1"
  local NAME="$2"
  train_variant_if_needed "$SEED" "$NAME" "$STEM_TRAIN_MANIFEST" 0 || return 1
  eval_variant_if_needed "$SEED" "$NAME" "$STEM_TEST_MANIFEST" "$STEM_IMAGE_ROOT" || return 1
}

run_diag_if_needed() {
  if [ "$RUN_DIAG" != "1" ]; then
    return 0
  fi
  local OUT_DIR="$BASE_OUT/pigment_variants_selfremoval"
  if [ -f "$OUT_DIR/wogan_pigment_variant_similarity_summary.tsv" ]; then
    echo "===== SKIP P0-P5 diagnostic existing ====="
    return 0
  fi
  cd "$REPO" || return 1
  echo "===== P0-P5 PIGMENT DIAGNOSTIC selfremoval START $(date '+%F %T') ====="
  python scripts/analyze_wogan_pigment_variants_stage44.py \
    --repo-root "$REPO" \
    --manifest "$TEST_MANIFEST" \
    --split normal \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --out-dir "$OUT_DIR" \
    --max-visual-cases 30 \
    --pairs-per-id 3 \
    --negatives-per-id 3 \
    --blackhat-kernel 15 \
    --inner-erode-px 8 \
    2>&1 | tee -a "$OUT_DIR.log"
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_EPOCH="$MAX_EPOCHS" SUMMARY_SEEDS="$SEEDS_STR" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
epoch = os.environ["SUMMARY_EPOCH"]
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
methods = [
    ("HFA-RW", "hfa_rw"),
    ("Pigment-only P4 blackhat", "pigment_only_p4_blackhat"),
    ("Pigment-only P5 clean", "pigment_only_p5_clean"),
    ("HFA + P4 mix 0.10", "hf_p4_mix010"),
    ("HFA + P5 mix 0.10", "hf_p5_mix010"),
    ("HFA + P4 blindspot 0.10", "hf_p4_blindspot_g010"),
    ("HFA + P4 blindspot 0.20", "hf_p4_blindspot_g020"),
    ("Stem-only RotTrans", "stem_only_rottrans"),
]
rows = []
for seed in seeds:
    for label, key in methods:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload["metrics"]
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "source", "missing"]
seed_path = base / f"wogan_stage45_selfremoval_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["key"])].append(row)

def mean(vals):
    return sum(vals) / len(vals)

def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

summary_path = base / "wogan_stage45_selfremoval_mean_std.tsv"
summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for label, key in methods:
        vals = groups.get((label, key), [])
        if not vals:
            continue
        out = {
            "method": label,
            "key": key,
            "n": len(vals),
            "seeds": ",".join(str(v["seed"]) for v in vals),
            "mAP_mean": mean([v["mAP"] for v in vals]),
            "mAP_std": std([v["mAP"] for v in vals]),
            "rank1_mean": mean([v["rank1"] for v in vals]),
            "rank1_std": std([v["rank1"] for v in vals]),
            "mINP_mean": mean([v["mINP"] for v in vals]),
            "mINP_std": std([v["mINP"] for v in vals]),
        }
        handle.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN PIGMENT/STEM STAGE45 role=$ROLE START $(date '+%F %T') ====="
build_self_manifest_if_needed || exit 1
run_diag_if_needed || true

case "$ROLE" in
  pigment)
    for SEED in $SEEDS_STR; do
      run_variant "$SEED" hfa_rw "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE high_frequency || exit 1
      run_variant "$SEED" pigment_only_p4_blackhat "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE pigment_blackhat \
        MODEL.HF_PIGMENT_MAP_MODE blackhat \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 || exit 1
      run_variant "$SEED" pigment_only_p5_clean "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE pigment_blackhat_clean \
        MODEL.HF_PIGMENT_MAP_MODE blackhat_clean \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 \
        "${object_clean_opts[@]}" || exit 1
      run_variant "$SEED" hf_p4_mix010 "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE high_plus_pigment_blackhat \
        MODEL.HF_PIGMENT_MAP_MODE blackhat \
        MODEL.HF_PIGMENT_MIX_WEIGHT 0.10 \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 || exit 1
      run_variant "$SEED" hf_p5_mix010 "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE high_plus_pigment_blackhat_clean \
        MODEL.HF_PIGMENT_MAP_MODE blackhat_clean \
        MODEL.HF_PIGMENT_MIX_WEIGHT 0.10 \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 \
        "${object_clean_opts[@]}" || exit 1
      run_variant "$SEED" hf_p4_blindspot_g010 "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE high_frequency \
        MODEL.HF_PIGMENT_MAP_MODE blackhat \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 \
        MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.10 \
        MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.10 || exit 1
      run_variant "$SEED" hf_p4_blindspot_g020 "$TRAIN_MANIFEST" 1 \
        "${rw_opts[@]}" \
        MODEL.HF_OBJECT_MASK_MODE off \
        MODEL.HF_AUX_MAP_MODE high_frequency \
        MODEL.HF_PIGMENT_MAP_MODE blackhat \
        MODEL.HF_PIGMENT_BLACKHAT_KERNEL 15 \
        MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.20 \
        MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.10 || exit 1
      write_summary
    done
    ;;
  stem)
    build_stem_dataset_if_needed || exit 1
    for SEED in $SEEDS_STR; do
      run_stem_variant "$SEED" stem_only_rottrans || exit 1
      write_summary
    done
    ;;
  *)
    echo "Unknown role: $ROLE. Use pigment or stem." >&2
    exit 2
    ;;
esac

write_summary
echo "===== WOGAN PIGMENT/STEM STAGE45 role=$ROLE END $(date '+%F %T') ====="

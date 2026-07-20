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
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
CKPT_BASE=${CKPT_BASE:-$REPO/outputs/RotTrans/wogan_open_set_stage19_multiseed}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_open_set_self_removal_stage25}
SEEDS_STR=${SEEDS:-"1234 2027 3407 42 777"}
EVAL_BATCH=${EVAL_BATCH:-64}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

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
)

hf_no_region_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

hf_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

build_manifest() {
  cd "$REPO"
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

eval_self_if_needed() {
  local LABEL="$1"
  local SEED="$2"
  local FRAMEWORK="$3"
  local CONFIG="$4"
  local WEIGHT="$5"
  local OUT_JSON="$6"
  shift 6
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $LABEL seed=$SEED: $WEIGHT ====="
    return 2
  fi
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP SELF EVAL $LABEL seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$(dirname "$OUT_JSON")"
  cd "$REPO"
  echo "===== SELF EVAL $LABEL seed=$SEED START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
    --manifest "$TEST_MANIFEST" \
    --split normal \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    "$@" \
    2>&1 | tee "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== SELF EVAL $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

run_seed() {
  local SEED="$1"
  eval_self_if_needed \
    RotTrans "$SEED" rottrans "$ROT_CONFIG" \
    "$CKPT_BASE/rottrans_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/RotTrans__seed${SEED}_self_e20.json" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False || true

  eval_self_if_needed \
    AdaFreq "$SEED" adafreq "$ADAFREQ_CONFIG" \
    "$CKPT_BASE/adafreq_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/AdaFreq__seed${SEED}_self_e20.json" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False || true

  eval_self_if_needed \
    "HF no region" "$SEED" rottrans "$HF_CONFIG" \
    "$CKPT_BASE/hf_no_region_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/HF_no_region__seed${SEED}_self_e20.json" \
    "${hf_base_opts[@]}" \
    "${hf_no_region_opts[@]}" || true

  eval_self_if_needed \
    "HF reliability only" "$SEED" rottrans "$HF_CONFIG" \
    "$CKPT_BASE/hf_reliability_seed${SEED}/transformer_20.pth" \
    "$BASE_OUT/HF_reliability_only__seed${SEED}_self_e20.json" \
    "${hf_base_opts[@]}" \
    "${hf_reliability_opts[@]}" || true
}

write_summary() {
  cd "$REPO"
  SELF_OUT="$BASE_OUT" SELF_SEEDS="$SEEDS_STR" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SELF_OUT"])
seeds = [item for item in os.environ["SELF_SEEDS"].split() if item.strip()]
methods = [
    ("RotTrans", "baseline", "RotTrans__seed{seed}_self_e20.json"),
    ("AdaFreq", "baseline", "AdaFreq__seed{seed}_self_e20.json"),
    ("HF no region", "component", "HF_no_region__seed{seed}_self_e20.json"),
    ("HF reliability only", "main", "HF_reliability_only__seed{seed}_self_e20.json"),
]
rows = []
for seed in seeds:
    for method, group, pattern in methods:
        path = base / pattern.format(seed=seed)
        row = {"method": method, "group": group, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload["metrics"]
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
                "rank5": metrics.get("rank5", 0.0) * 100.0,
                "rank10": metrics.get("rank10", 0.0) * 100.0,
                "valid_queries": metrics.get("valid_queries", ""),
                "num_images": payload.get("num_images", ""),
                "effective_gallery_per_query": max(0, int(payload.get("num_images", 1)) - 1),
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "group", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "valid_queries", "num_images", "effective_gallery_per_query", "source", "missing"]
seed_path = base / "wogan_open_set_self_removal_stage25_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["group"])].append(row)

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

summary_fields = ["method", "group", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std", "rank5_mean", "rank10_mean"]
summary_path = base / "wogan_open_set_self_removal_stage25_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for (method, group), items in groups.items():
        out = {
            "method": method,
            "group": group,
            "n": len(items),
            "seeds": ",".join(str(item["seed"]) for item in items),
            "mAP_mean": mean([item["mAP"] for item in items]),
            "mAP_std": std([item["mAP"] for item in items]),
            "rank1_mean": mean([item["rank1"] for item in items]),
            "rank1_std": std([item["rank1"] for item in items]),
            "mINP_mean": mean([item["mINP"] for item in items]),
            "mINP_std": std([item["mINP"] for item in items]),
            "rank5_mean": mean([item["rank5"] for item in items]),
            "rank10_mean": mean([item["rank10"] for item in items]),
        }
        handle.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

main() {
  build_manifest || exit 1
  for SEED in $SEEDS_STR; do
    echo "===== WOGAN OPEN SET SELF REMOVAL seed=$SEED START $(date '+%F %T') ====="
    run_seed "$SEED"
    write_summary
    echo "===== WOGAN OPEN SET SELF REMOVAL seed=$SEED END $(date '+%F %T') ====="
  done
  write_summary
}

main "$@"

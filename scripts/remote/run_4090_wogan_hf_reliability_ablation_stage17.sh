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

PREV_OUT=$REPO/outputs/RotTrans/wogan_followup_blur_split_4090/split_2train_2gallery_restquery
BASE_OUT=$REPO/outputs/RotTrans/wogan_hf_reliability_stage17_4090
SEEDS=(1234 2027 3407)

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

common_train_opts() {
  local SEED="$1"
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

hf_base_opts=(
  MODEL.HF_BRANCH True
  MODEL.HF_MASK_BRANCH True
  MODEL.HF_ATTENTION_MASK_BRANCH False
  MODEL.HF_MASK_STRATEGY frequency
  MODEL.HF_MASK_GRID "[21, 21]"
  MODEL.HF_ID_WEIGHT 0.05
  MODEL.HF_TRIPLET_WEIGHT 0.05
  MODEL.HF_EXTRA_WEIGHT 0.05
  MODEL.HF_CONSISTENCY_WEIGHT 0.03
  MODEL.HF_CONSISTENCY_DETACH True
)

no_region_opts=(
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

rotation_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK True
  MODEL.HF_REGION_ROT_ADAPTIVE False
  MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off
  MODEL.HF_REGION_ROT_TEXTURE_MODE soft
  MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75
  MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20
  MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True
  MODEL.HF_REGION_ROT_WARMUP_MODE step
  MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11
  MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11
)

dual_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK True
  MODEL.HF_REGION_ROT_ADAPTIVE False
  MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off
  MODEL.HF_REGION_ROT_TEXTURE_MODE soft
  MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75
  MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20
  MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True
  MODEL.HF_REGION_ROT_WARMUP_MODE step
  MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11
  MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11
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

train_rot_variant_if_needed() {
  local LABEL="$1"
  local SEED="$2"
  local OUT="$3"
  shift 3
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN $LABEL seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN $LABEL seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$SEED") \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local LABEL="$1"
  local WEIGHT="$2"
  local OUT_JSON="$3"
  shift 3
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL existing $OUT_JSON ====="
    return 0
  fi
  mkdir -p "$(dirname "$OUT_JSON")"
  cd "$REPO"
  echo "===== EVAL $LABEL START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size 96 \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    "${hf_base_opts[@]}" \
    "$@" \
    2>&1 | tee "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $LABEL END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  STAGE17_OUT="$BASE_OUT" PREV_OUT="$PREV_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE17_OUT"])
prev = Path(os.environ["PREV_OUT"])
seeds = ["1234", "2027", "3407"]

main_specs = [
    ("RotTrans", "baseline", prev, "RotTrans__seed{seed}_eval_e20.json"),
    ("AdaFreq", "baseline", prev, "AdaFreq__seed{seed}_eval_e20.json"),
    ("HF reliability only", "main", prev, "HF_reliability_only__seed{seed}_eval_e20.json"),
    ("HF no region", "component", base, "HF_no_region__seed{seed}_eval_e20.json"),
    ("rotation reliability only", "component", base, "rotation_reliability_only__seed{seed}_eval_e20.json"),
    ("dual reliability", "component", base, "dual_reliability__seed{seed}_eval_e20.json"),
]
ratio_specs = [
    ("0.25", base, "HF_reliability_r025__seed{seed}_eval_e20.json"),
    ("0.50", prev, "HF_reliability_only__seed{seed}_eval_e20.json"),
    ("0.75", base, "HF_reliability_r075__seed{seed}_eval_e20.json"),
]

def load_metrics(path: Path):
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["results"]["normal"]
    return {
        "mAP": metrics["mAP"] * 100.0,
        "rank1": metrics["rank1"] * 100.0,
        "mINP": metrics["mINP"] * 100.0,
        "num_query": metrics.get("num_query", ""),
        "num_gallery": metrics.get("num_gallery", ""),
    }

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

main_rows = []
for method, group, root, pattern in main_specs:
    for seed in seeds:
        path = root / pattern.format(seed=seed)
        metrics = load_metrics(path)
        if metrics is None:
            main_rows.append({"seed": seed, "method": method, "group": group, "missing": str(path)})
            continue
        main_rows.append({"seed": seed, "method": method, "group": group, **metrics, "source": str(path)})

ratio_rows = []
for ratio, root, pattern in ratio_specs:
    for seed in seeds:
        path = root / pattern.format(seed=seed)
        metrics = load_metrics(path)
        if metrics is None:
            ratio_rows.append({"seed": seed, "ratio": ratio, "method": "HF reliability", "missing": str(path)})
            continue
        ratio_rows.append({"seed": seed, "ratio": ratio, "method": "HF reliability", **metrics, "source": str(path)})

def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

def write_summary(path, rows, key_fields):
    groups = defaultdict(list)
    for row in rows:
        if "mAP" not in row:
            continue
        groups[tuple(row[field] for field in key_fields)].append(row)
    fields = list(key_fields) + ["n", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")
        for key, vals in sorted(groups.items()):
            maps = [float(v["mAP"]) for v in vals]
            r1s = [float(v["rank1"]) for v in vals]
            minps = [float(v["mINP"]) for v in vals]
            row = dict(zip(key_fields, key))
            row.update({
                "n": len(vals),
                "mAP_mean": mean(maps),
                "mAP_std": std(maps),
                "rank1_mean": mean(r1s),
                "rank1_std": std(r1s),
                "mINP_mean": mean(minps),
                "mINP_std": std(minps),
            })
            handle.write("\t".join(str(row[field]) for field in fields) + "\n")

base.mkdir(parents=True, exist_ok=True)
write_rows(
    base / "wogan_2train_2gallery_stage17_seed_rows.tsv",
    main_rows,
    ["seed", "group", "method", "mAP", "rank1", "mINP", "num_query", "num_gallery", "missing", "source"],
)
write_summary(
    base / "wogan_2train_2gallery_stage17_mean_std.tsv",
    main_rows,
    ["group", "method"],
)
write_rows(
    base / "wogan_hf_mask_ratio_stage17_seed_rows.tsv",
    ratio_rows,
    ["seed", "method", "ratio", "mAP", "rank1", "mINP", "num_query", "num_gallery", "missing", "source"],
)
write_summary(
    base / "wogan_hf_mask_ratio_stage17_mean_std.tsv",
    ratio_rows,
    ["method", "ratio"],
)
for name in [
    "wogan_2train_2gallery_stage17_mean_std.tsv",
    "wogan_hf_mask_ratio_stage17_mean_std.tsv",
]:
    print(f"===== {name} =====")
    print((base / name).read_text(encoding="utf-8"))
PY
}

run_main_ablation() {
  for SEED in "${SEEDS[@]}"; do
    local OUT
    OUT="$BASE_OUT/hf_no_region_seed${SEED}"
    train_rot_variant_if_needed "HF no region" "$SEED" "$OUT" MODEL.HF_MASK_RATIO 0.50 "${no_region_opts[@]}" || return $?
    eval_variant_if_needed "HF no region seed=$SEED" "$OUT/transformer_20.pth" "$BASE_OUT/HF_no_region__seed${SEED}_eval_e20.json" MODEL.HF_MASK_RATIO 0.50 "${no_region_opts[@]}" || return $?
    write_summary || true

    OUT="$BASE_OUT/rotation_reliability_seed${SEED}"
    train_rot_variant_if_needed "rotation reliability only" "$SEED" "$OUT" MODEL.HF_MASK_RATIO 0.50 "${rotation_reliability_opts[@]}" || return $?
    eval_variant_if_needed "rotation reliability only seed=$SEED" "$OUT/transformer_20.pth" "$BASE_OUT/rotation_reliability_only__seed${SEED}_eval_e20.json" MODEL.HF_MASK_RATIO 0.50 "${rotation_reliability_opts[@]}" || return $?
    write_summary || true

    OUT="$BASE_OUT/dual_reliability_seed${SEED}"
    train_rot_variant_if_needed "dual reliability" "$SEED" "$OUT" MODEL.HF_MASK_RATIO 0.50 "${dual_reliability_opts[@]}" || return $?
    eval_variant_if_needed "dual reliability seed=$SEED" "$OUT/transformer_20.pth" "$BASE_OUT/dual_reliability__seed${SEED}_eval_e20.json" MODEL.HF_MASK_RATIO 0.50 "${dual_reliability_opts[@]}" || return $?
    write_summary || true
  done
}

run_ratio_sweep() {
  for SEED in "${SEEDS[@]}"; do
    local OUT
    OUT="$BASE_OUT/hf_reliability_r025_seed${SEED}"
    train_rot_variant_if_needed "HF reliability ratio=0.25" "$SEED" "$OUT" MODEL.HF_MASK_RATIO 0.25 "${hf_reliability_opts[@]}" || return $?
    eval_variant_if_needed "HF reliability ratio=0.25 seed=$SEED" "$OUT/transformer_20.pth" "$BASE_OUT/HF_reliability_r025__seed${SEED}_eval_e20.json" MODEL.HF_MASK_RATIO 0.25 "${hf_reliability_opts[@]}" || return $?
    write_summary || true

    OUT="$BASE_OUT/hf_reliability_r075_seed${SEED}"
    train_rot_variant_if_needed "HF reliability ratio=0.75" "$SEED" "$OUT" MODEL.HF_MASK_RATIO 0.75 "${hf_reliability_opts[@]}" || return $?
    eval_variant_if_needed "HF reliability ratio=0.75 seed=$SEED" "$OUT/transformer_20.pth" "$BASE_OUT/HF_reliability_r075__seed${SEED}_eval_e20.json" MODEL.HF_MASK_RATIO 0.75 "${hf_reliability_opts[@]}" || return $?
    write_summary || true
  done
}

STATUS=0
echo "===== WOGAN HF RELIABILITY STAGE17 4090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
nvidia-smi || true
build_manifest_if_needed || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_main_ablation || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_ratio_sweep || STATUS=$?; fi
write_summary || true
echo "===== WOGAN HF RELIABILITY STAGE17 4090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

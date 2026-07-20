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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_stage36_selfremoval_ra_v1_centerfix}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
RAW_MASK_ROOT=${RAW_MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b}
MASK_ROOT=${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
SEEDS_STR=${SEEDS:-"1234 2027 777"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-12}
EVAL_BATCH=${EVAL_BATCH:-64}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

ensure_centerfix_masks() {
  local MANIFEST=$MASK_ROOT/mask_manifest.json
  if [ -f "$MANIFEST" ]; then
    cd "$REPO" || return 1
    MASK_MANIFEST="$MANIFEST" python - <<'PY'
import json
import os
from pathlib import Path

p = Path(os.environ["MASK_MANIFEST"])
try:
    d = json.loads(p.read_text(encoding="utf-8"))
    ok = d.get("foreground_convention") == "white_is_fruit_foreground" and int(d.get("count", 0)) > 0
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
    if [ $? -eq 0 ]; then
      echo "===== SKIP centerfix SAM masks existing $MANIFEST ====="
      return 0
    fi
  fi
  cd "$REPO" || return 1
  python scripts/fix_wogan_sam_mask_polarity.py \
    --src-dir "$RAW_MASK_ROOT" \
    --dst-dir "$MASK_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --force
}

build_manifest_if_needed() {
  if [ -f "$TRAIN_MANIFEST" ] && [ -f "$TEST_MANIFEST" ]; then
    echo "===== SKIP selfremoval manifest existing ====="
    return 0
  fi
  cd "$REPO" || return 1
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

common_train_opts=()
set_common_train_opts() {
  local SEED="$1"
  common_train_opts=(
    DATASETS.NAMES apple_manifest_reid
    DATASETS.ROOT_DIR "$REPO/data"
    DATASETS.SPLIT_FILE "$TRAIN_MANIFEST"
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

object_opts=(
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_OBJECT_INNER_ERODE 1
)

train_variant_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/ra_v1_outside_penalty_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN RA-v1 seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN STAGE36 selfremoval RA-v1 seed=$SEED START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_SCORE_MODE object_outside_only \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_OBJECT_MASK_MODE region_aware \
    MODEL.HF_OBJECT_EDGE_WEIGHT 0.50 \
    MODEL.HF_OBJECT_OUTSIDE_PENALTY 1.00 \
    "${object_opts[@]}" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local status=${PIPESTATUS[0]}
  echo "===== TRAIN STAGE36 selfremoval RA-v1 seed=$SEED END status=$status $(date '+%F %T') ====="
  return "$status"
}

eval_variant_if_needed() {
  local SEED="$1"
  local OUT_JSON="$BASE_OUT/ra_v1_outside_penalty__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL RA-v1 seed=$SEED existing ====="
    return 0
  fi
  local WEIGHT="$BASE_OUT/ra_v1_outside_penalty_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  cd "$REPO" || return 1
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$TEST_MANIFEST" \
    --split normal \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_SEEDS="$SEEDS_STR" SUMMARY_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
epoch = os.environ["SUMMARY_EPOCH"]
rows = []
for seed in seeds:
    path = base / f"ra_v1_outside_penalty__seed{seed}_selfremoval_e{epoch}.json"
    row = {"method": "RA-v1 outside penalty", "key": "ra_v1_outside_penalty", "seed": seed, "source": str(path)}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        row.update({
            "mAP": metrics["mAP"] * 100.0,
            "rank1": metrics["rank1"] * 100.0,
            "mINP": metrics["mINP"] * 100.0,
            "rank5": metrics.get("rank5", 0.0) * 100.0,
            "rank10": metrics.get("rank10", 0.0) * 100.0,
        })
    else:
        row["missing"] = str(path)
    rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "source", "missing"]
seed_path = base / "wogan_stage36_selfremoval_ra_v1_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

items = [row for row in rows if "mAP" in row]
summary_path = base / "wogan_stage36_selfremoval_ra_v1_mean_std.tsv"
def mean(values): return sum(values) / len(values)
def std(values):
    values = list(values)
    if len(values) < 2: return 0.0
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5
with summary_path.open("w", encoding="utf-8") as f:
    f.write("method\tkey\tn\tseeds\tmAP_mean\tmAP_std\trank1_mean\trank1_std\tmINP_mean\tmINP_std\n")
    if items:
        f.write(
            "RA-v1 outside penalty\tra_v1_outside_penalty\t{n}\t{seeds}\t{mapm}\t{maps}\t{r1m}\t{r1s}\t{minpm}\t{minps}\n".format(
                n=len(items),
                seeds=",".join(str(item["seed"]) for item in items),
                mapm=mean(item["mAP"] for item in items),
                maps=std(item["mAP"] for item in items),
                r1m=mean(item["rank1"] for item in items),
                r1s=std(item["rank1"] for item in items),
                minpm=mean(item["mINP"] for item in items),
                minps=std(item["mINP"] for item in items),
            )
        )
print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN STAGE36 SELFREMOVAL RA-v1 START $(date '+%F %T') ====="
ensure_centerfix_masks || exit 1
build_manifest_if_needed || exit 1
write_summary || true
for SEED in $SEEDS_STR; do
  train_variant_if_needed "$SEED" || exit 1
  eval_variant_if_needed "$SEED" || exit 1
  write_summary || true
done
write_summary || true
echo "===== WOGAN STAGE36 SELFREMOVAL RA-v1 END $(date '+%F %T') ====="

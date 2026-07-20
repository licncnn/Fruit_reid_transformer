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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_raw_selfremoval_stage59_transreid}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

SEEDS_STR=${SEEDS:-"1234 2027 777"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

build_manifest_if_needed() {
  mkdir -p "$SPLIT_DIR"
  cd "$REPO" || return 1
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21
  fi
}

verify_inputs() {
  if [ ! -d "$IMAGE_ROOT" ]; then
    echo "IMAGE_ROOT missing: $IMAGE_ROOT"
    return 2
  fi
  if [ ! -f "$PRETRAIN" ]; then
    echo "PRETRAIN missing: $PRETRAIN"
    return 2
  fi
  cd "$REPO" || return 1
  WOGAN_IMAGE_ROOT="$IMAGE_ROOT" python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["WOGAN_IMAGE_ROOT"])
images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
ids = {p.relative_to(root).parts[0] for p in images if len(p.relative_to(root).parts) >= 2}
print(f"wogan_stage59_input_check images={len(images)} ids={len(ids)}")
if len(images) < 2 or len(ids) < 2:
    raise SystemExit(3)
PY
}

train_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/vit_plain_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN TransReID raw seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN Wogan raw TransReID seed=$SEED START $(date '+%F %T') ====="
  python train.py --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TRAIN_MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.JPM False \
    MODEL.RE_ARRANGE True \
    MODEL.STRIDE_SIZE "[16,16]" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$MAX_EPOCHS" \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH "$TRAIN_BATCH" \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 99 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH "$EVAL_BATCH" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan raw TransReID seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local SEED="$1"
  local WEIGHT="$BASE_OUT/vit_plain_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  local OUT_JSON="$BASE_OUT/vit_plain__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL TransReID raw seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL Wogan raw TransReID seed=$SEED START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$ROT_CONFIG" \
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
    MODEL.JPM False \
    MODEL.RE_ARRANGE True \
    MODEL.STRIDE_SIZE "[16,16]" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL Wogan raw TransReID seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE59_OUT="$BASE_OUT" STAGE59_SEEDS="$SEEDS_STR" STAGE59_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["STAGE59_OUT"])
seeds = [s for s in os.environ["STAGE59_SEEDS"].split() if s]
epoch = os.environ["STAGE59_EPOCH"]
rows = []
for seed in seeds:
    path = base / f"vit_plain__seed{seed}_selfremoval_e{epoch}.json"
    row = {"method": "TransReID", "key": "vit_plain", "seed": seed, "source": str(path)}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        row.update({
            "mAP": metrics["mAP"] * 100.0,
            "rank1": metrics["rank1"] * 100.0,
            "rank5": metrics.get("rank5", 0.0) * 100.0,
            "rank10": metrics.get("rank10", 0.0) * 100.0,
            "mINP": metrics["mINP"] * 100.0,
            "valid_queries": metrics.get("valid_queries", ""),
            "num_images": payload.get("num_images", ""),
            "num_ids": payload.get("num_ids", ""),
        })
    else:
        row["missing"] = str(path)
    rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "rank5", "rank10", "mINP", "valid_queries", "num_images", "num_ids", "source", "missing"]
seed_path = base / "wogan_raw_selfremoval_stage59_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

valid = [row for row in rows if "mAP" in row]
def mean(values):
    return sum(values) / len(values)
def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((value - m) ** 2 for value in values) / (len(values) - 1)) ** 0.5
summary_path = base / "wogan_raw_selfremoval_stage59_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("method\tkey\tn\tseeds\tmAP_mean\tmAP_std\trank1_mean\trank1_std\tmINP_mean\tmINP_std\n")
    if valid:
        handle.write(
            "\t".join([
                "TransReID",
                "vit_plain",
                str(len(valid)),
                ",".join(row["seed"] for row in valid),
                str(mean([row["mAP"] for row in valid])),
                str(std([row["mAP"] for row in valid])),
                str(mean([row["rank1"] for row in valid])),
                str(std([row["rank1"] for row in valid])),
                str(mean([row["mINP"] for row in valid])),
                str(std([row["mINP"] for row in valid])),
            ])
            + "\n"
        )
print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN RAW SELFREMOVAL STAGE59 START $(date '+%F %T') ====="
mkdir -p "$BASE_OUT"
verify_inputs || exit 1
build_manifest_if_needed || exit 1

for SEED in $SEEDS_STR; do
  train_if_needed "$SEED" || exit 1
  eval_if_needed "$SEED" || exit 1
  write_summary
done

write_summary
echo "===== WOGAN RAW SELFREMOVAL STAGE59 END $(date '+%F %T') ====="

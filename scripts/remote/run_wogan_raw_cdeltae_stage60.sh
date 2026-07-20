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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_raw_cdeltae_stage60}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

SEEDS_STR=${SEEDS:-"1234 2027 777"}
GAMMAS_STR=${GAMMAS:-"0.10 0.30"}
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
print(f"wogan_stage60_input_check images={len(images)} ids={len(ids)}")
if len(images) < 2 or len(ids) < 2:
    raise SystemExit(3)
PY
}

gamma_key() {
  echo "$1" | sed 's/0\.//; s/\.//g'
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
    SOLVER.EVAL_PERIOD 99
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
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_AUX_MAP_MODE high_frequency
  MODEL.HF_OBJECT_MASK_MODE off
)

cdeltae_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.03
  MODEL.HF_PIGMENT_DARK_WEIGHT 0.40
  MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
)

train_if_needed() {
  local SEED="$1"
  local GAMMA="$2"
  local KEY
  KEY=$(gamma_key "$GAMMA")
  local NAME="hfa_rw_cdeltae_g${KEY}"
  local OUT="$BASE_OUT/${NAME}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN Wogan raw $NAME seed=$SEED START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "${cdeltae_opts[@]}" \
    MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan raw $NAME seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local SEED="$1"
  local GAMMA="$2"
  local KEY
  KEY=$(gamma_key "$GAMMA")
  local NAME="hfa_rw_cdeltae_g${KEY}"
  local WEIGHT="$BASE_OUT/${NAME}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  local OUT_JSON="$BASE_OUT/${NAME}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $NAME seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL Wogan raw $NAME seed=$SEED START $(date '+%F %T') ====="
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
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL Wogan raw $NAME seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE60_OUT="$BASE_OUT" STAGE60_SEEDS="$SEEDS_STR" STAGE60_GAMMAS="$GAMMAS_STR" STAGE60_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE60_OUT"])
seeds = [s for s in os.environ["STAGE60_SEEDS"].split() if s]
gammas = [g for g in os.environ["STAGE60_GAMMAS"].split() if g]
epoch = os.environ["STAGE60_EPOCH"]

rows = []
for gamma in gammas:
    key = "hfa_rw_cdeltae_g" + gamma.replace("0.", "").replace(".", "")
    label = f"YOLO/raw bbox + HFA-RW + C_deltaE no-mask gamma={gamma}"
    for seed in seeds:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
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
seed_path = base / "wogan_raw_cdeltae_stage60_seed_rows.tsv"
seed_path.parent.mkdir(parents=True, exist_ok=True)
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["method"], row["key"])].append(row)

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((value - m) ** 2 for value in values) / (len(values) - 1)) ** 0.5

summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / "wogan_raw_cdeltae_stage60_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for gamma in gammas:
        key = "hfa_rw_cdeltae_g" + gamma.replace("0.", "").replace(".", "")
        label = f"YOLO/raw bbox + HFA-RW + C_deltaE no-mask gamma={gamma}"
        items = groups.get((label, key), [])
        if not items:
            continue
        out = {
            "method": label,
            "key": key,
            "n": len(items),
            "seeds": ",".join(str(item["seed"]) for item in items),
            "mAP_mean": mean([item["mAP"] for item in items]),
            "mAP_std": std([item["mAP"] for item in items]),
            "rank1_mean": mean([item["rank1"] for item in items]),
            "rank1_std": std([item["rank1"] for item in items]),
            "mINP_mean": mean([item["mINP"] for item in items]),
            "mINP_std": std([item["mINP"] for item in items]),
        }
        handle.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")
print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN RAW CDELTAE STAGE60 START $(date '+%F %T') ====="
mkdir -p "$BASE_OUT"
verify_inputs || exit 1
build_manifest_if_needed || exit 1

for SEED in $SEEDS_STR; do
  for GAMMA in $GAMMAS_STR; do
    train_if_needed "$SEED" "$GAMMA" || exit 1
    eval_if_needed "$SEED" "$GAMMA" || exit 1
    write_summary
  done
done

write_summary
echo "===== WOGAN RAW CDELTAE STAGE60 END $(date '+%F %T') ====="

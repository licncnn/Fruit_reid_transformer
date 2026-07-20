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
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
TRAIN_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_raw_rottrans_adafreq_selfremoval_stage63_4090}
SEEDS_STR=${SEEDS:-"222 333 777 999 2026"}
METHODS_STR=${METHODS:-"rottrans adafreq"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

method_enabled() {
  case " $METHODS_STR " in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

build_manifests_if_needed() {
  cd "$REPO" || return 1
  if [ ! -f "$TRAIN_MANIFEST" ]; then
    python scripts/build_wogan_open_set_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$SPLIT_DIR/stage63_tmp_2gallery_test.json" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 \
      --gallery-shots 2 \
      --derange-gallery
  fi
  if [ ! -f "$TEST_MANIFEST" ]; then
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$SPLIT_DIR/stage63_tmp_self_trainval.json" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21
  fi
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

train_if_needed() {
  local METHOD="$1"
  local SEED="$2"
  local OUT="$BASE_OUT/${METHOD}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN raw $METHOD seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  if [ "$METHOD" = "adafreq" ]; then
    cd "$REPO/third_party/AdaFreq" || return 1
    echo "===== TRAIN Wogan raw AdaFreq seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ADAFREQ_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.SIE_CAMERA False \
      MODEL.SIE_VIEW False \
      DATALOADER.SAMPLER softmax_triplet \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  else
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN Wogan raw RotTrans seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan raw $METHOD seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local METHOD="$1"
  local SEED="$2"
  local LABEL="RotTrans"
  local FRAMEWORK="rottrans"
  local CONFIG="$ROT_CONFIG"
  local EXTRA_OPTS=(MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
  if [ "$METHOD" = "adafreq" ]; then
    LABEL="AdaFreq"
    FRAMEWORK="adafreq"
    CONFIG="$ADAFREQ_CONFIG"
    EXTRA_OPTS=(MODEL.SIE_CAMERA False MODEL.SIE_VIEW False)
  fi
  local WEIGHT="$BASE_OUT/${METHOD}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  local OUT_JSON="$BASE_OUT/${METHOD}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL raw $LABEL seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT raw $LABEL seed=$SEED: $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL Wogan raw $LABEL seed=$SEED START $(date '+%F %T') ====="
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
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    "${EXTRA_OPTS[@]}" \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL Wogan raw $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_SEEDS="$SEEDS_STR" SUMMARY_METHODS="$METHODS_STR" SUMMARY_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
enabled = set(s for s in os.environ["SUMMARY_METHODS"].split() if s.strip())
epoch = os.environ["SUMMARY_EPOCH"]
methods = []
if "rottrans" in enabled:
    methods.append(("RotTrans", "rottrans"))
if "adafreq" in enabled:
    methods.append(("AdaFreq", "adafreq"))
rows = []
for seed in seeds:
    for label, key in methods:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics") or payload["results"]["normal"]
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
                "rank5": metrics.get("rank5", 0.0) * 100.0,
                "rank10": metrics.get("rank10", 0.0) * 100.0,
                "num_query": metrics.get("valid_queries", metrics.get("num_query", "")),
                "num_gallery": max(0, int(payload.get("num_images", 1)) - 1) if "metrics" in payload else metrics.get("num_gallery", ""),
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "num_query", "num_gallery", "source", "missing"]
seed_path = base / "wogan_raw_rottrans_adafreq_selfremoval_stage63_seed_rows.tsv"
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

summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / "wogan_raw_rottrans_adafreq_selfremoval_stage63_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for label, key in methods:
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

print(seed_path)
print(summary_path)
PY
}

run_one() {
  local METHOD="$1"
  local SEED="$2"
  train_if_needed "$METHOD" "$SEED" || return 1
  eval_if_needed "$METHOD" "$SEED" || return 1
  write_summary
}

main() {
  build_manifests_if_needed || exit 1
  for SEED in $SEEDS_STR; do
    if method_enabled rottrans; then
      run_one rottrans "$SEED" || exit 1
    fi
    if method_enabled adafreq; then
      run_one adafreq "$SEED" || exit 1
    fi
  done
  write_summary
}

main "$@"

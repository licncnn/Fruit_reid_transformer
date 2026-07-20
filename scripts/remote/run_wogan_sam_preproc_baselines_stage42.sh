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
MASK_ROOT=${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
if [ ! -d "$MASK_ROOT" ]; then
  MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks
fi
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
SAM_SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits_sam_preproc_stage42
SAM_DATA_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1_sam_preproc_stage42
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_sam_preproc_baselines_stage42}

VARIANT=${VARIANT:-foreground-white}
METHODS_STR=${METHODS:-"vit_plain rottrans adafreq"}
SEEDS_STR=${SEEDS:-"1234 2027 777"}
PROTOCOLS_STR=${PROTOCOLS:-"2gallery"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
IMS_PER_BATCH=${IMS_PER_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

TRAIN_2G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_2G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
TRAIN_1G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_1gallery_seed42_trainval_linux_deranged.json
TEST_1G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_1gallery_seed42_test_linux_deranged.json
TRAIN_SELF_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_SELF_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

safe_variant() {
  echo "$VARIANT" | tr '-' '_'
}

variant_root() {
  echo "$SAM_DATA_ROOT/$VARIANT/images"
}

manifest_path() {
  local PROTOCOL="$1"
  local KIND="$2"
  echo "$SAM_SPLIT_DIR/$VARIANT/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_${PROTOCOL}_seed42_${KIND}_sam_${VARIANT}.json"
}

build_original_manifests_if_needed() {
  mkdir -p "$SPLIT_DIR"
  cd "$REPO" || exit 1
  if [ ! -f "$TRAIN_2G_ORIG" ] || [ ! -f "$TEST_2G_ORIG" ]; then
    python scripts/build_wogan_open_set_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_2G_ORIG" \
      --out-test "$TEST_2G_ORIG" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 \
      --gallery-shots 2 \
      --derange-gallery
  fi
  if [ ! -f "$TRAIN_1G_ORIG" ] || [ ! -f "$TEST_1G_ORIG" ]; then
    python scripts/build_wogan_open_set_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_1G_ORIG" \
      --out-test "$TEST_1G_ORIG" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21 \
      --gallery-shots 1 \
      --derange-gallery
  fi
  if [ ! -f "$TRAIN_SELF_ORIG" ] || [ ! -f "$TEST_SELF_ORIG" ]; then
    python scripts/build_wogan_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_SELF_ORIG" \
      --out-test "$TEST_SELF_ORIG" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-ids 97 \
      --val-ids 21 \
      --test-ids 21
  fi
}

build_sam_preproc_if_needed() {
  local OUT_ROOT
  OUT_ROOT=$(variant_root)
  local TRAIN_2G
  local TEST_2G
  local TRAIN_1G
  local TEST_1G
  local TRAIN_SELF
  local TEST_SELF
  TRAIN_2G=$(manifest_path 2gallery trainval)
  TEST_2G=$(manifest_path 2gallery test)
  TRAIN_1G=$(manifest_path 1gallery trainval)
  TEST_1G=$(manifest_path 1gallery test)
  TRAIN_SELF=$(manifest_path selfremoval trainval)
  TEST_SELF=$(manifest_path selfremoval test)

  mkdir -p "$BASE_OUT/$VARIANT"
  cd "$REPO" || exit 1
  echo "===== BUILD SAM PREPROC variant=$VARIANT START $(date '+%F %T') ====="
  python scripts/build_wogan_sam_preprocessed_dataset.py \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --out-root "$OUT_ROOT" \
    --remote-out-root "$OUT_ROOT" \
    --variant "$VARIANT" \
    --skip-existing \
    --manifest-pair "$TRAIN_2G_ORIG" "$TRAIN_2G" \
    --manifest-pair "$TEST_2G_ORIG" "$TEST_2G" \
    --manifest-pair "$TRAIN_1G_ORIG" "$TRAIN_1G" \
    --manifest-pair "$TEST_1G_ORIG" "$TEST_1G" \
    --manifest-pair "$TRAIN_SELF_ORIG" "$TRAIN_SELF" \
    --manifest-pair "$TEST_SELF_ORIG" "$TEST_SELF" \
    2>&1 | tee "$BASE_OUT/$VARIANT/build_preproc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== BUILD SAM PREPROC variant=$VARIANT END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_manifest_for_protocol() {
  local PROTOCOL="$1"
  if [ "$PROTOCOL" = "selfremoval" ]; then
    manifest_path selfremoval trainval
  else
    manifest_path 2gallery trainval
  fi
}

test_manifest_for_protocol() {
  local PROTOCOL="$1"
  case "$PROTOCOL" in
    2gallery) manifest_path 2gallery test ;;
    1gallery) manifest_path 1gallery test ;;
    selfremoval) manifest_path selfremoval test ;;
    *) echo "unknown protocol: $PROTOCOL" >&2; return 1 ;;
  esac
}

method_framework() {
  case "$1" in
    vit_plain) echo rottrans ;;
    rottrans) echo rottrans ;;
    adafreq) echo adafreq ;;
    *) echo "unknown method: $1" >&2; return 1 ;;
  esac
}

method_config() {
  case "$1" in
    vit_plain) echo "$ROT_CONFIG" ;;
    rottrans) echo "$ROT_CONFIG" ;;
    adafreq) echo "$ADAFREQ_CONFIG" ;;
    *) echo "unknown method: $1" >&2; return 1 ;;
  esac
}

method_label() {
  case "$1" in
    vit_plain) echo TransReID ;;
    rottrans) echo RotTrans ;;
    adafreq) echo AdaFreq ;;
    *) echo "$1" ;;
  esac
}

common_train_opts() {
  local MANIFEST="$1"
  local SEED="$2"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS "$MAX_EPOCHS" \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH "$IMS_PER_BATCH" \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH "$EVAL_BATCH"
}

train_if_needed() {
  local METHOD="$1"
  local TRAIN_PROTOCOL="$2"
  local SEED="$3"
  local LABEL
  local TRAIN_MANIFEST
  local OUT
  LABEL=$(method_label "$METHOD")
  TRAIN_MANIFEST=$(train_manifest_for_protocol "$TRAIN_PROTOCOL")
  OUT="$BASE_OUT/$VARIANT/${METHOD}_${TRAIN_PROTOCOL}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $LABEL variant=$VARIANT protocol=$TRAIN_PROTOCOL seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$OUT"
  if [ "$METHOD" = "adafreq" ]; then
    cd "$REPO/third_party/AdaFreq" || return 1
    echo "===== TRAIN $LABEL variant=$VARIANT protocol=$TRAIN_PROTOCOL seed=$SEED START $(date '+%F %T') ====="
    python train.py \
      --config_file "$ADAFREQ_CONFIG" \
      $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
      MODEL.SIE_CAMERA False \
      MODEL.SIE_VIEW False \
      DATALOADER.SAMPLER softmax_triplet \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  elif [ "$METHOD" = "vit_plain" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $LABEL variant=$VARIANT protocol=$TRAIN_PROTOCOL seed=$SEED START $(date '+%F %T') ====="
    python train.py \
      --config_file "$ROT_CONFIG" \
      $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
      MODEL.JPM False \
      MODEL.RE_ARRANGE True \
      MODEL.STRIDE_SIZE "[16,16]" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  else
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $LABEL variant=$VARIANT protocol=$TRAIN_PROTOCOL seed=$SEED START $(date '+%F %T') ====="
    python train.py \
      --config_file "$ROT_CONFIG" \
      $(common_train_opts "$TRAIN_MANIFEST" "$SEED") \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $LABEL variant=$VARIANT protocol=$TRAIN_PROTOCOL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local METHOD="$1"
  local TRAIN_PROTOCOL="$2"
  local EVAL_PROTOCOL="$3"
  local SEED="$4"
  local FRAMEWORK
  local CONFIG
  local LABEL
  local TEST_MANIFEST
  local WEIGHT
  local OUT_JSON
  FRAMEWORK=$(method_framework "$METHOD")
  CONFIG=$(method_config "$METHOD")
  LABEL=$(method_label "$METHOD")
  TEST_MANIFEST=$(test_manifest_for_protocol "$EVAL_PROTOCOL")
  WEIGHT="$BASE_OUT/$VARIANT/${METHOD}_${TRAIN_PROTOCOL}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  OUT_JSON="$BASE_OUT/$VARIANT/${LABEL}__train_${TRAIN_PROTOCOL}__eval_${EVAL_PROTOCOL}__seed${SEED}_e${MAX_EPOCHS}.json"
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $LABEL variant=$VARIANT train=$TRAIN_PROTOCOL eval=$EVAL_PROTOCOL seed=$SEED: $WEIGHT ====="
    return 2
  fi
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $LABEL variant=$VARIANT train=$TRAIN_PROTOCOL eval=$EVAL_PROTOCOL seed=$SEED existing ====="
    return 0
  fi
  mkdir -p "$(dirname "$OUT_JSON")"
  cd "$REPO" || return 1
  echo "===== EVAL $LABEL variant=$VARIANT train=$TRAIN_PROTOCOL eval=$EVAL_PROTOCOL seed=$SEED START $(date '+%F %T') ====="
  if [ "$EVAL_PROTOCOL" = "selfremoval" ]; then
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
      $(method_eval_opts "$METHOD") \
      2>&1 | tee "${OUT_JSON%.json}.log"
  else
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$TEST_MANIFEST" \
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size "$EVAL_BATCH" \
      --device-id 0 \
      --out "$OUT_JSON" \
      DATASETS.NAMES apple_manifest_reid \
      DATASETS.ROOT_DIR "$REPO/data" \
      DATASETS.SPLIT_FILE "$TEST_MANIFEST" \
      DATASETS.EVAL_SPLIT normal \
      $(method_eval_opts "$METHOD") \
      2>&1 | tee "${OUT_JSON%.json}.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $LABEL variant=$VARIANT train=$TRAIN_PROTOCOL eval=$EVAL_PROTOCOL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

method_eval_opts() {
  local METHOD="$1"
  if [ "$METHOD" = "adafreq" ]; then
    echo MODEL.SIE_CAMERA False MODEL.SIE_VIEW False
  elif [ "$METHOD" = "vit_plain" ]; then
    echo MODEL.JPM False MODEL.RE_ARRANGE True MODEL.STRIDE_SIZE "[16,16]" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False
  else
    echo MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False
  fi
}

write_summary() {
  cd "$REPO" || return 1
  STAGE42_OUT="$BASE_OUT/$VARIANT" STAGE42_VARIANT="$VARIANT" STAGE42_SEEDS="$SEEDS_STR" STAGE42_EPOCHS="$MAX_EPOCHS" STAGE42_TRAIN_PROTOCOLS="$PROTOCOLS_STR" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE42_OUT"])
variant = os.environ["STAGE42_VARIANT"]
seeds = [item for item in os.environ["STAGE42_SEEDS"].split() if item.strip()]
epochs = os.environ["STAGE42_EPOCHS"]
methods = ["TransReID", "RotTrans", "AdaFreq"]
train_protocols = [item for item in os.environ["STAGE42_TRAIN_PROTOCOLS"].split() if item.strip()]
eval_protocols = ["2gallery", "1gallery", "selfremoval"]

rows = []
for train_protocol in train_protocols:
    for eval_protocol in eval_protocols:
        for method in methods:
            for seed in seeds:
                path = base / f"{method}__train_{train_protocol}__eval_{eval_protocol}__seed{seed}_e{epochs}.json"
                row = {
                    "variant": variant,
                    "method": method,
                    "train_protocol": train_protocol,
                    "eval_protocol": eval_protocol,
                    "seed": seed,
                    "source": str(path),
                }
                if path.exists():
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if eval_protocol == "selfremoval":
                        metrics = payload["metrics"]
                        row.update(
                            {
                                "mAP": metrics["mAP"] * 100.0,
                                "rank1": metrics["rank1"] * 100.0,
                                "mINP": metrics["mINP"] * 100.0,
                                "num_query": payload.get("num_images", ""),
                                "num_gallery": payload.get("num_images", ""),
                            }
                        )
                    else:
                        metrics = payload["results"]["normal"]
                        row.update(
                            {
                                "mAP": metrics["mAP"] * 100.0,
                                "rank1": metrics["rank1"] * 100.0,
                                "mINP": metrics["mINP"] * 100.0,
                                "num_query": metrics.get("num_query", ""),
                                "num_gallery": metrics.get("num_gallery", ""),
                            }
                        )
                else:
                    row["missing"] = str(path)
                rows.append(row)

fields = [
    "variant",
    "method",
    "train_protocol",
    "eval_protocol",
    "seed",
    "mAP",
    "rank1",
    "mINP",
    "num_query",
    "num_gallery",
    "source",
    "missing",
]
seed_path = base / "wogan_sam_preproc_stage42_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["variant"], row["method"], row["train_protocol"], row["eval_protocol"])].append(row)

def mean(values):
    return sum(values) / len(values)

def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

summary_fields = [
    "variant",
    "method",
    "train_protocol",
    "eval_protocol",
    "n",
    "seeds",
    "mAP_mean",
    "mAP_std",
    "rank1_mean",
    "rank1_std",
    "mINP_mean",
    "mINP_std",
]
summary_path = base / "wogan_sam_preproc_stage42_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(summary_fields) + "\n")
    for key, items in sorted(groups.items()):
        variant, method, train_protocol, eval_protocol = key
        out = {
            "variant": variant,
            "method": method,
            "train_protocol": train_protocol,
            "eval_protocol": eval_protocol,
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

run_one() {
  local METHOD="$1"
  local TRAIN_PROTOCOL="$2"
  local SEED="$3"
  train_if_needed "$METHOD" "$TRAIN_PROTOCOL" "$SEED" || return 1
  eval_if_needed "$METHOD" "$TRAIN_PROTOCOL" "$TRAIN_PROTOCOL" "$SEED" || return 1
  if [ "$TRAIN_PROTOCOL" = "2gallery" ]; then
    eval_if_needed "$METHOD" "$TRAIN_PROTOCOL" 1gallery "$SEED" || true
    eval_if_needed "$METHOD" "$TRAIN_PROTOCOL" selfremoval "$SEED" || true
  fi
  write_summary
}

main() {
  mkdir -p "$BASE_OUT/$VARIANT"
  build_original_manifests_if_needed || exit 1
  build_sam_preproc_if_needed || exit 1
  for TRAIN_PROTOCOL in $PROTOCOLS_STR; do
    for METHOD in $METHODS_STR; do
      for SEED in $SEEDS_STR; do
        echo "===== STAGE42 variant=$VARIANT method=$METHOD train_protocol=$TRAIN_PROTOCOL seed=$SEED START $(date '+%F %T') ====="
        run_one "$METHOD" "$TRAIN_PROTOCOL" "$SEED" || exit 1
        echo "===== STAGE42 variant=$VARIANT method=$METHOD train_protocol=$TRAIN_PROTOCOL seed=$SEED END $(date '+%F %T') ====="
      done
    done
  done
  write_summary
}

main "$@"

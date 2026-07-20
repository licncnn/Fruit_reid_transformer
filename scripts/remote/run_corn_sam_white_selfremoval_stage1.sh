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
IMAGE_ROOT=${IMAGE_ROOT:-$REPO/data/corn91_dataset/images}
MASK_ROOT=${MASK_ROOT:-$REPO/data/corn91_dataset/object_masks_sam_vit_b_centerfix}
SPLIT_DIR=$REPO/data/corn91_dataset/splits
SAM_SPLIT_DIR=$REPO/data/corn91_dataset/splits_sam_white_stage1
SAM_DATA_ROOT=$REPO/data/corn91_dataset_sam_white_stage1
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/corn_sam_white_selfremoval_stage1}
SAM_CKPT=${SAM_CKPT:-$REPO/weights/SAM/sam_vit_b_01ec64.pth}
SAM_URL=${SAM_URL:-https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth}

VARIANT=${VARIANT:-foreground-white}
SEEDS_STR=${SEEDS:-"2027"}
METHODS_STR=${METHODS:-"rottrans adafreq hfa_rw cdark"}
GAMMAS_STR=${GAMMAS:-"0.10 0.30"}
CCR_GAMMAS_STR=${CCR_GAMMAS:-"0.30"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
TRAIN_IDS=${TRAIN_IDS:-63}
VAL_IDS=${VAL_IDS:-14}
TEST_IDS=${TEST_IDS:-14}
SPLIT_SEED=${SPLIT_SEED:-42}

TRAIN_ORIG=$SPLIT_DIR/corn91_open_set_${TRAIN_IDS}train_${VAL_IDS}val_${TEST_IDS}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json
TEST_ORIG=$SPLIT_DIR/corn91_open_set_${TRAIN_IDS}train_${VAL_IDS}val_${TEST_IDS}test_selfremoval_seed${SPLIT_SEED}_test_linux.json

manifest_path() {
  local KIND="$1"
  echo "$SAM_SPLIT_DIR/$VARIANT/corn91_open_set_${TRAIN_IDS}train_${VAL_IDS}val_${TEST_IDS}test_selfremoval_seed${SPLIT_SEED}_${KIND}_sam_${VARIANT}.json"
}

TRAIN_MANIFEST=$(manifest_path trainval)
TEST_MANIFEST=$(manifest_path test)

method_enabled() {
  local NEEDLE="$1"
  case " $METHODS_STR " in
    *" $NEEDLE "*) return 0 ;;
    *) return 1 ;;
  esac
}

gamma_key() {
  echo "$1" | sed 's/0\.//; s/\.//g'
}

download_sam_if_needed() {
  mkdir -p "$(dirname "$SAM_CKPT")"
  local BYTES=0
  if [ -f "$SAM_CKPT" ]; then
    BYTES=$(stat -c%s "$SAM_CKPT" 2>/dev/null || echo 0)
  fi
  if [ "$BYTES" -gt 300000000 ]; then
    echo "===== SAM checkpoint exists: $SAM_CKPT bytes=$BYTES ====="
    return 0
  fi
  echo "===== DOWNLOAD SAM CHECKPOINT START $(date '+%F %T') ====="
  wget -c -O "$SAM_CKPT" "$SAM_URL" || curl -L -o "$SAM_CKPT" "$SAM_URL"
  echo "===== DOWNLOAD SAM CHECKPOINT END $(date '+%F %T') ====="
}

build_original_manifests_if_needed() {
  mkdir -p "$SPLIT_DIR"
  cd "$REPO" || exit 1
  if [ ! -f "$TRAIN_ORIG" ] || [ ! -f "$TEST_ORIG" ]; then
    python scripts/build_corn_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_ORIG" \
      --out-test "$TEST_ORIG" \
      --remote-root "$IMAGE_ROOT" \
      --seed "$SPLIT_SEED" \
      --train-ids "$TRAIN_IDS" \
      --val-ids "$VAL_IDS" \
      --test-ids "$TEST_IDS"
  fi
}

generate_sam_masks_if_needed() {
  local COUNT=0
  if [ -d "$MASK_ROOT" ]; then
    COUNT=$(find "$MASK_ROOT" -type f -name '*.png' | wc -l | tr -d ' ')
  fi
  if [ "$COUNT" -ge 455 ]; then
    echo "===== SKIP SAM masks existing count=$COUNT root=$MASK_ROOT ====="
    return 0
  fi
  download_sam_if_needed || return 1
  mkdir -p "$MASK_ROOT"
  cd "$REPO" || return 1
  echo "===== GENERATE CORN SAM MASKS TRAIN/VAL START $(date '+%F %T') ====="
  python scripts/generate_manifest_sam_masks.py \
    --manifest "$TRAIN_ORIG" \
    --out-dir "$MASK_ROOT" \
    --sam-checkpoint "$SAM_CKPT" \
    --sam-model-type vit_b \
    --device auto \
    --include-train \
    --include-eval \
    --centerfix \
    --min-coverage 0.02 \
    --max-coverage 0.98
  local STATUS=${PIPESTATUS[0]}
  echo "===== GENERATE CORN SAM MASKS TRAIN/VAL END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then
    return "$STATUS"
  fi
  echo "===== GENERATE CORN SAM MASKS TEST START $(date '+%F %T') ====="
  python scripts/generate_manifest_sam_masks.py \
    --manifest "$TEST_ORIG" \
    --out-dir "$MASK_ROOT" \
    --sam-checkpoint "$SAM_CKPT" \
    --sam-model-type vit_b \
    --device auto \
    --include-eval \
    --centerfix \
    --min-coverage 0.02 \
    --max-coverage 0.98
  STATUS=${PIPESTATUS[0]}
  echo "===== GENERATE CORN SAM MASKS TEST END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

verify_all_masks() {
  cd "$REPO" || return 1
  CORN_IMAGE_ROOT="$IMAGE_ROOT" CORN_MASK_ROOT="$MASK_ROOT" python - <<'PY'
import os
from pathlib import Path

image_root = Path(os.environ["CORN_IMAGE_ROOT"])
mask_root = Path(os.environ["CORN_MASK_ROOT"])
suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
missing = []
total = 0
for image in sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes):
    total += 1
    rel = image.relative_to(image_root)
    mask = mask_root / rel.parent / f"{image.stem}.png"
    if not mask.exists():
        missing.append(str(rel))
print(f"mask_alignment total_images={total} missing_masks={len(missing)}")
if missing:
    print("first_missing_masks=" + ";".join(missing[:20]))
    raise SystemExit(3)
PY
}

build_sam_white_if_needed() {
  local OUT_ROOT=$SAM_DATA_ROOT/$VARIANT/images
  mkdir -p "$BASE_OUT/$VARIANT"
  cd "$REPO" || exit 1
  verify_all_masks || return 1
  echo "===== BUILD CORN SAM-WHITE PREPROC START $(date '+%F %T') ====="
  python scripts/build_wogan_sam_preprocessed_dataset.py \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --out-root "$OUT_ROOT" \
    --remote-out-root "$OUT_ROOT" \
    --variant "$VARIANT" \
    --manifest-pair "$TRAIN_ORIG" "$TRAIN_MANIFEST" \
    --manifest-pair "$TEST_ORIG" "$TEST_MANIFEST" \
    2>&1 | tee "$BASE_OUT/$VARIANT/build_preproc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== BUILD CORN SAM-WHITE PREPROC END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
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
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_AUX_MAP_MODE high_frequency
  MODEL.HF_OBJECT_MASK_MODE off
)

cdark_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE dark_nonhf_clean
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.03
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
)

ccr_common_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.03
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
)

sam_mask_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE sam_mask_clean
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 1.0
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
)

train_variant_if_needed() {
  local SEED="$1"
  local METHOD="$2"
  local OUT="$BASE_OUT/$VARIANT/${METHOD}_seed${SEED}"
  shift 2
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $METHOD seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  if [ "$METHOD" = "adafreq" ]; then
    cd "$REPO/third_party/AdaFreq" || return 1
    echo "===== TRAIN $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ADAFREQ_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.SIE_CAMERA False \
      MODEL.SIE_VIEW False \
      DATALOADER.SAMPLER softmax_triplet \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  elif [ "$METHOD" = "rottrans" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  else
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$HF_CONFIG" \
      "${common_train_opts[@]}" \
      "${hf_base_opts[@]}" \
      "$@" \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $METHOD seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

framework_for_method() {
  case "$1" in
    adafreq) echo adafreq ;;
    *) echo rottrans ;;
  esac
}

config_for_method() {
  case "$1" in
    adafreq) echo "$ADAFREQ_CONFIG" ;;
    rottrans) echo "$ROT_CONFIG" ;;
    *) echo "$HF_CONFIG" ;;
  esac
}

eval_opts_for_method() {
  case "$1" in
    adafreq) echo MODEL.SIE_CAMERA False MODEL.SIE_VIEW False ;;
    *) echo MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False ;;
  esac
}

eval_variant_if_needed() {
  local SEED="$1"
  local METHOD="$2"
  local OUT_JSON="$BASE_OUT/$VARIANT/${METHOD}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  local WEIGHT="$BASE_OUT/$VARIANT/${METHOD}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $METHOD seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL $METHOD seed=$SEED selfremoval START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework "$(framework_for_method "$METHOD")" \
    --repo-root "$REPO" \
    --config-file "$(config_for_method "$METHOD")" \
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
    $(eval_opts_for_method "$METHOD") \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $METHOD seed=$SEED selfremoval END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  CORN_OUT="$BASE_OUT/$VARIANT" CORN_SEEDS="$SEEDS_STR" CORN_GAMMAS="$GAMMAS_STR" CORN_CCR_GAMMAS="$CCR_GAMMAS_STR" CORN_METHODS="$METHODS_STR" CORN_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["CORN_OUT"])
seeds = [s for s in os.environ["CORN_SEEDS"].split() if s]
gammas = [g for g in os.environ["CORN_GAMMAS"].split() if g]
ccr_gammas = [g for g in os.environ["CORN_CCR_GAMMAS"].split() if g]
enabled = set(s for s in os.environ["CORN_METHODS"].split() if s)
epoch = os.environ["CORN_EPOCH"]
methods = []
if "rottrans" in enabled:
    methods.append(("SAM-white + RotTrans", "rottrans"))
if "adafreq" in enabled:
    methods.append(("SAM-white + AdaFreq", "adafreq"))
if "hfa_rw" in enabled:
    methods.append(("SAM-white + HFA-RW", "hfa_rw"))
if "cdark" in enabled:
    for gamma in gammas:
        key = "hfa_rw_cdark_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"SAM-white + HFA-RW + C_dark gamma={gamma}", key))
if "cdark_shuffle" in enabled:
    for gamma in ccr_gammas:
        key = "hfa_rw_cdark_shuffle_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"SAM-white + HFA-RW + shuffled C_dark gamma={gamma}", key))
if "sam_mask" in enabled:
    for gamma in ccr_gammas:
        key = "hfa_rw_sam_mask_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"SAM-white + HFA-RW + SAM mask-only gamma={gamma}", key))
for method_name, label_name in [
    ("ccr_ab", "C_ab"),
    ("ccr_s", "C_s"),
    ("ccr_deltae", "C_deltaE"),
    ("ccr", "C_CCR"),
    ("ccr_deltae_shuffle", "shuffled C_deltaE"),
    ("ccr_shuffle", "shuffled C_CCR"),
]:
    if method_name in enabled:
        for gamma in ccr_gammas:
            key = f"hfa_rw_{method_name}_g" + gamma.replace("0.", "").replace(".", "")
            methods.append((f"SAM-white + HFA-RW + {label_name} gamma={gamma}", key))

rows = []
for label, key in methods:
    for seed in seeds:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload["metrics"]
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
                "num_images": payload.get("num_images", ""),
                "num_ids": payload.get("num_ids", ""),
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "num_images", "num_ids", "source", "missing"]
seed_path = base / "corn_sam_white_selfremoval_stage1_seed_rows.tsv"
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
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5

summary_fields = ["method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / "corn_sam_white_selfremoval_stage1_mean_std.tsv"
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

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

run_variant() {
  local SEED="$1"
  local METHOD="$2"
  shift 2
  train_variant_if_needed "$SEED" "$METHOD" "$@" || return 1
  eval_variant_if_needed "$SEED" "$METHOD" || return 1
  write_summary
}

echo "===== CORN SAM-WHITE SELFREMOVAL STAGE1 START $(date '+%F %T') ====="
mkdir -p "$BASE_OUT/$VARIANT"
if [ ! -d "$IMAGE_ROOT" ]; then
  echo "CORN IMAGE_ROOT missing: $IMAGE_ROOT"
  exit 2
fi
build_original_manifests_if_needed || exit 1
generate_sam_masks_if_needed || exit 1
verify_all_masks || exit 1
build_sam_white_if_needed || exit 1

for SEED in $SEEDS_STR; do
  if method_enabled rottrans; then
    run_variant "$SEED" rottrans || exit 1
  fi
  if method_enabled adafreq; then
    run_variant "$SEED" adafreq || exit 1
  fi
  if method_enabled hfa_rw; then
    run_variant "$SEED" hfa_rw || exit 1
  fi
  if method_enabled cdark; then
    for GAMMA in $GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_cdark_g${KEY}" \
        "${cdark_opts[@]}" \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled cdark_shuffle; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_cdark_shuffle_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE dark_nonhf_clean_batch_shuffle \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled sam_mask; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_sam_mask_g${KEY}" \
        "${sam_mask_opts[@]}" \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr_ab; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_ab_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE ab_nonhf_clean \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr_s; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_s_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE sat_nonhf_clean \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr_deltae; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_deltae_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr_deltae_shuffle; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_deltae_shuffle_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean_batch_shuffle \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE ccr_nonhf_clean \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
  if method_enabled ccr_shuffle; then
    for GAMMA in $CCR_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_ccr_shuffle_g${KEY}" \
        "${ccr_common_opts[@]}" \
        MODEL.HF_PIGMENT_MAP_MODE ccr_nonhf_clean_batch_shuffle \
        MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
  fi
done

write_summary
echo "===== CORN SAM-WHITE SELFREMOVAL STAGE1 END $(date '+%F %T') ====="

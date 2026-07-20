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
ROLE=${1:-2gallery}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_sam_white_cdark_blindspot_stage52_${ROLE}}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
MASK_ROOT=${MASK_ROOT:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
if [ ! -d "$MASK_ROOT" ]; then
  MASK_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b
fi
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
SAM_SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits_sam_white_stage52
SAM_DATA_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1_sam_white_stage52
VARIANT=${VARIANT:-foreground-white}

SEEDS_STR=${SEEDS:-"2027"}
GAMMAS_STR=${GAMMAS:-"0.05 0.10 0.20 0.30"}
METHODS_STR=${METHODS:-"baseline cdark"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}

TRAIN_2G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_trainval_linux_deranged.json
TEST_2G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
TRAIN_1G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_1gallery_seed42_trainval_linux_deranged.json
TEST_1G_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_1gallery_seed42_test_linux_deranged.json
TRAIN_SELF_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_trainval_linux.json
TEST_SELF_ORIG=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json

manifest_path() {
  local PROTOCOL="$1"
  local KIND="$2"
  echo "$SAM_SPLIT_DIR/$VARIANT/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_${PROTOCOL}_seed42_${KIND}_sam_${VARIANT}.json"
}

configure_protocol() {
  case "$ROLE" in
    1g|1gallery)
      PROTOCOL=1gallery
      TRAIN_MANIFEST=$(manifest_path 1gallery trainval)
      TEST_MANIFEST=$(manifest_path 1gallery test)
      EVAL_KIND=normal
      ;;
    self|selfremoval)
      PROTOCOL=selfremoval
      TRAIN_MANIFEST=$(manifest_path selfremoval trainval)
      TEST_MANIFEST=$(manifest_path selfremoval test)
      EVAL_KIND=selfremoval
      ;;
    *)
      PROTOCOL=2gallery
      TRAIN_MANIFEST=$(manifest_path 2gallery trainval)
      TEST_MANIFEST=$(manifest_path 2gallery test)
      EVAL_KIND=normal
      ;;
  esac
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

build_sam_white_if_needed() {
  local OUT_ROOT=$SAM_DATA_ROOT/$VARIANT/images
  mkdir -p "$BASE_OUT/$VARIANT"
  cd "$REPO" || exit 1
  echo "===== BUILD SAM-WHITE PREPROC START $(date '+%F %T') ====="
  python scripts/build_wogan_sam_preprocessed_dataset.py \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --out-root "$OUT_ROOT" \
    --remote-out-root "$OUT_ROOT" \
    --variant "$VARIANT" \
    --skip-existing \
    --manifest-pair "$TRAIN_2G_ORIG" "$(manifest_path 2gallery trainval)" \
    --manifest-pair "$TEST_2G_ORIG" "$(manifest_path 2gallery test)" \
    --manifest-pair "$TRAIN_1G_ORIG" "$(manifest_path 1gallery trainval)" \
    --manifest-pair "$TEST_1G_ORIG" "$(manifest_path 1gallery test)" \
    --manifest-pair "$TRAIN_SELF_ORIG" "$(manifest_path selfremoval trainval)" \
    --manifest-pair "$TEST_SELF_ORIG" "$(manifest_path selfremoval test)" \
    2>&1 | tee "$BASE_OUT/$VARIANT/build_preproc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== BUILD SAM-WHITE PREPROC END status=$STATUS $(date '+%F %T') ====="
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

cdark_shuffle_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE dark_nonhf_clean_batch_shuffle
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

color_aux_deltae_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE off
  MODEL.HF_AUX_MAP_MODE high_plus_pigment
  MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_MIX_WEIGHT 0.30
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
  MODEL.HF_PIGMENT_DARK_WEIGHT 0.40
  MODEL.HF_PIGMENT_LIGHT_WEIGHT 0.00
  MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40
)

color_aux_light_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE off
  MODEL.HF_AUX_MAP_MODE high_plus_pigment
  MODEL.HF_PIGMENT_MAP_MODE color_light_nonhf_clean
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_MIX_WEIGHT 0.30
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
  MODEL.HF_PIGMENT_DARK_WEIGHT 0.20
  MODEL.HF_PIGMENT_LIGHT_WEIGHT 0.25
  MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40
)

color_aux_light_rel_opts=(
  "${color_aux_light_opts[@]}"
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.03
)

sam_mask_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE sam_mask_clean
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 1.0
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
)

gamma_key() {
  echo "$1" | sed 's/0\.//; s/\.//g'
}

method_enabled() {
  local NEEDLE="$1"
  case " $METHODS_STR " in
    *" $NEEDLE "*) return 0 ;;
    *) return 1 ;;
  esac
}

train_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  shift 2
  local OUT="$BASE_OUT/$VARIANT/${NAME}_seed${SEED}"
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN $NAME seed=$SEED existing ====="
    return 0
  fi
  set_common_train_opts "$SEED"
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  echo "===== TRAIN $NAME protocol=$PROTOCOL seed=$SEED START $(date '+%F %T') ====="
  python train.py --config_file "$HF_CONFIG" \
    "${common_train_opts[@]}" \
    "${hf_base_opts[@]}" \
    "$@" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $NAME protocol=$PROTOCOL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local SEED="$1"
  local NAME="$2"
  local OUT_JSON="$BASE_OUT/$VARIANT/${NAME}__seed${SEED}_${PROTOCOL}_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $NAME seed=$SEED existing ====="
    return 0
  fi
  local WEIGHT="$BASE_OUT/$VARIANT/${NAME}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL $NAME protocol=$PROTOCOL seed=$SEED START $(date '+%F %T') ====="
  if [ "$EVAL_KIND" = "selfremoval" ]; then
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
  else
    python scripts/eval_transformer_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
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
      MODEL.DEVICE_ID "'0'" \
      MODEL.HF_BRANCH False \
      MODEL.HF_MASK_BRANCH False \
      2>&1 | tee -a "${OUT_JSON%.json}.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $NAME protocol=$PROTOCOL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE52_OUT="$BASE_OUT/$VARIANT" STAGE52_PROTOCOL="$PROTOCOL" STAGE52_SEEDS="$SEEDS_STR" STAGE52_GAMMAS="$GAMMAS_STR" STAGE52_METHODS="$METHODS_STR" STAGE52_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE52_OUT"])
protocol = os.environ["STAGE52_PROTOCOL"]
seeds = [s for s in os.environ["STAGE52_SEEDS"].split() if s]
gammas = [g for g in os.environ["STAGE52_GAMMAS"].split() if g]
enabled = set(s for s in os.environ["STAGE52_METHODS"].split() if s)
epoch = os.environ["STAGE52_EPOCH"]
methods = []
if "baseline" in enabled:
    methods.append(("SAM-white + HFA-RW", "hfa_rw"))
if "cdark" in enabled:
    for gamma in gammas:
        key = "hfa_rw_cdark_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"SAM-white + HFA-RW + C_dark blindspot gamma={gamma}", key))
if "shuffle" in enabled:
    methods.append(("SAM-white + HFA-RW + shuffled C_dark blindspot gamma=0.30", "hfa_rw_cdark_shuffle_g30"))
if "sam_mask" in enabled:
    methods.append(("SAM-white + HFA-RW + SAM mask-only blindspot gamma=0.30", "hfa_rw_sam_mask_g30"))
if "ccr_deltae" in enabled:
    for gamma in gammas:
        key = "hfa_rw_ccr_deltae_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"SAM-white + HFA-RW + C_deltaE blindspot gamma={gamma}", key))
if "ccr_deltae_shuffle" in enabled:
    methods.append(("SAM-white + HFA-RW + shuffled C_deltaE blindspot gamma=0.30", "hfa_rw_ccr_deltae_shuffle_g30"))
if "color_deltae_aux" in enabled:
    methods.append(("SAM-white + HFA-RW + spatial C_deltaE aux mix=0.30", "hfa_rw_color_deltae_aux_m30"))
if "color_light_aux" in enabled:
    methods.append(("SAM-white + HFA-RW + spatial C_color(light+ab+s) aux mix=0.30", "hfa_rw_color_light_aux_m30"))
if "color_light_aux_rel" in enabled:
    methods.append(("SAM-white + HFA-RW + spatial C_color aux + blindspot gamma=0.20", "hfa_rw_color_light_aux_rel_g20_m30"))

rows = []
for label, key in methods:
    for seed in seeds:
        path = base / f"{key}__seed{seed}_{protocol}_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics") or payload.get("results", {}).get("normal")
            row.update({
                "mAP": metrics["mAP"] * 100.0,
                "rank1": metrics["rank1"] * 100.0,
                "mINP": metrics["mINP"] * 100.0,
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "mINP", "source", "missing"]
seed_path = base / f"wogan_stage52_{protocol}_seed_rows.tsv"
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
summary_path = base / f"wogan_stage52_{protocol}_mean_std.tsv"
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
  local NAME="$2"
  shift 2
  train_variant_if_needed "$SEED" "$NAME" "$@" || return 1
  eval_variant_if_needed "$SEED" "$NAME" || return 1
  write_summary
}

configure_protocol
echo "===== WOGAN SAM-WHITE CDARK BLINDSPOT STAGE52 role=$ROLE protocol=$PROTOCOL START $(date '+%F %T') ====="
if [ ! -d "$MASK_ROOT" ]; then
  echo "SAM mask root missing: $MASK_ROOT"
  exit 2
fi
build_original_manifests_if_needed || exit 1
build_sam_white_if_needed || exit 1

for SEED in $SEEDS_STR; do
  if method_enabled baseline; then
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
  if method_enabled shuffle; then
    run_variant "$SEED" hfa_rw_cdark_shuffle_g30 \
      "${cdark_shuffle_opts[@]}" \
      MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.30 || exit 1
  fi
  if method_enabled sam_mask; then
    run_variant "$SEED" hfa_rw_sam_mask_g30 \
      "${sam_mask_opts[@]}" \
      MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.30 || exit 1
  fi
  if method_enabled ccr_deltae; then
    for GAMMA in $GAMMAS_STR; do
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
    run_variant "$SEED" hfa_rw_ccr_deltae_shuffle_g30 \
      "${ccr_common_opts[@]}" \
      MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean_batch_shuffle \
      MODEL.HF_PIGMENT_DARK_WEIGHT 0.40 \
      MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40 \
      MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.30 || exit 1
  fi
  if method_enabled color_deltae_aux; then
    run_variant "$SEED" hfa_rw_color_deltae_aux_m30 \
      "${color_aux_deltae_opts[@]}" || exit 1
  fi
  if method_enabled color_light_aux; then
    run_variant "$SEED" hfa_rw_color_light_aux_m30 \
      "${color_aux_light_opts[@]}" || exit 1
  fi
  if method_enabled color_light_aux_rel; then
    run_variant "$SEED" hfa_rw_color_light_aux_rel_g20_m30 \
      "${color_aux_light_rel_opts[@]}" \
      MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.20 || exit 1
  fi
done

write_summary
echo "===== WOGAN SAM-WHITE CDARK BLINDSPOT STAGE52 role=$ROLE protocol=$PROTOCOL END $(date '+%F %T') ====="

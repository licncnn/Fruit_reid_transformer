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
DATASET_ROOT=${DATASET_ROOT:-$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960}
IMAGE_ROOT=${IMAGE_ROOT:-$DATASET_ROOT/corn_visible_white/images}
MASK_ROOT=${MASK_ROOT:-$DATASET_ROOT/masks/corn_visible}
SPLIT_DIR=${SPLIT_DIR:-$DATASET_ROOT/splits_stage55}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/corn_yoloseg_selfremoval_stage55_4090}

PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

SEEDS_STR=${SEEDS:-"2027 1234 777"}
METHODS_STR=${METHODS:-"vit_plain rottrans adafreq hfa_rw cdeltae"}
CDELTAE_GAMMAS_STR=${CDELTAE_GAMMAS:-"0.10 0.30"}
MAX_EPOCHS=${MAX_EPOCHS:-${EPOCH:-20}}
RUN_COLOR_VIS=${RUN_COLOR_VIS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
TRAIN_IDS=${TRAIN_IDS:-63}
VAL_IDS=${VAL_IDS:-14}
TEST_IDS=${TEST_IDS:-14}
SPLIT_SEED=${SPLIT_SEED:-42}
VISUAL_SEED=${VISUAL_SEED:-2027}
VISUAL_GAMMA=${VISUAL_GAMMA:-0.30}

TRAIN_MANIFEST=$SPLIT_DIR/corn_yoloseg_visible_open_set_${TRAIN_IDS}train_${VAL_IDS}val_${TEST_IDS}test_selfremoval_seed${SPLIT_SEED}_trainval_linux.json
TEST_MANIFEST=$SPLIT_DIR/corn_yoloseg_visible_open_set_${TRAIN_IDS}train_${VAL_IDS}val_${TEST_IDS}test_selfremoval_seed${SPLIT_SEED}_test_linux.json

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

verify_inputs() {
  if [ ! -d "$IMAGE_ROOT" ]; then
    echo "IMAGE_ROOT missing: $IMAGE_ROOT"
    return 2
  fi
  if [ ! -d "$MASK_ROOT" ]; then
    echo "MASK_ROOT missing: $MASK_ROOT"
    return 2
  fi
  if [ ! -f "$PRETRAIN" ]; then
    echo "PRETRAIN missing: $PRETRAIN"
    return 2
  fi
  cd "$REPO" || return 1
  CORN_IMAGE_ROOT="$IMAGE_ROOT" CORN_MASK_ROOT="$MASK_ROOT" python - <<'PY'
import os
from pathlib import Path

image_root = Path(os.environ["CORN_IMAGE_ROOT"])
mask_root = Path(os.environ["CORN_MASK_ROOT"])
suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
images = sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
missing = []
ids = set()
for image in images:
    rel = image.relative_to(image_root)
    ids.add(rel.parts[0])
    mask = mask_root / rel.parent / f"{image.stem}.png"
    if not mask.exists():
        missing.append(str(rel))
print(f"stage55_input_check images={len(images)} ids={len(ids)} masks_missing={len(missing)}")
if len(images) < 2 or len(ids) < 2:
    raise SystemExit("not enough corn images/ids")
if missing:
    print("first_missing_masks=" + ";".join(missing[:20]))
    raise SystemExit(3)
PY
}

build_manifests_if_needed() {
  mkdir -p "$SPLIT_DIR"
  cd "$REPO" || return 1
  if [ ! -f "$TRAIN_MANIFEST" ] || [ ! -f "$TEST_MANIFEST" ]; then
    python scripts/build_corn_open_set_self_removal_manifest.py \
      --root "$IMAGE_ROOT" \
      --out-train "$TRAIN_MANIFEST" \
      --out-test "$TEST_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed "$SPLIT_SEED" \
      --train-ids "$TRAIN_IDS" \
      --val-ids "$VAL_IDS" \
      --test-ids "$TEST_IDS"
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

vit_plain_opts=(
  MODEL.JPM False
  MODEL.RE_ARRANGE True
  MODEL.STRIDE_SIZE "[16,16]"
  MODEL.HF_BRANCH False
  MODEL.HF_MASK_BRANCH False
)

rottrans_opts=(
  MODEL.HF_BRANCH False
  MODEL.HF_MASK_BRANCH False
)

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

hfa_norw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

cdeltae_opts=(
  MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
  MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean
  MODEL.HF_PIGMENT_BLUR_KERNEL 33
  MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO 0.03
  MODEL.HF_OBJECT_MASK_DIR "$MASK_ROOT"
  MODEL.HF_OBJECT_MASK_MISSING_POLICY error
  MODEL.HF_PIGMENT_CLEAN_INNER_ERODE 0
  MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS False
  MODEL.HF_PIGMENT_DARK_WEIGHT 0.40
  MODEL.HF_PIGMENT_COLOR_WEIGHT 0.40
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

framework_for_method() {
  case "$1" in
    adafreq) echo adafreq ;;
    *) echo rottrans ;;
  esac
}

config_for_method() {
  case "$1" in
    adafreq) echo "$ADAFREQ_CONFIG" ;;
    hfa_norw|hfa_rw|hfa_rw_cdeltae_*|hfa_rw_color_*) echo "$HF_CONFIG" ;;
    *) echo "$ROT_CONFIG" ;;
  esac
}

eval_opts_for_method() {
  case "$1" in
    adafreq) echo MODEL.SIE_CAMERA False MODEL.SIE_VIEW False ;;
    vit_plain) echo MODEL.JPM False MODEL.RE_ARRANGE True MODEL.STRIDE_SIZE "[16,16]" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False ;;
    *) echo MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False ;;
  esac
}

train_variant_if_needed() {
  local SEED="$1"
  local METHOD="$2"
  local OUT="$BASE_OUT/${METHOD}_seed${SEED}"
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
  elif [ "$METHOD" = "vit_plain" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      "${vit_plain_opts[@]}" \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  elif [ "$METHOD" = "rottrans" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      "${rottrans_opts[@]}" \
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

eval_variant_if_needed() {
  local SEED="$1"
  local METHOD="$2"
  local OUT_JSON="$BASE_OUT/${METHOD}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  local WEIGHT="$BASE_OUT/${METHOD}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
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
  STAGE55_OUT="$BASE_OUT" STAGE55_SEEDS="$SEEDS_STR" STAGE55_METHODS="$METHODS_STR" STAGE55_GAMMAS="$CDELTAE_GAMMAS_STR" STAGE55_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE55_OUT"])
seeds = [s for s in os.environ["STAGE55_SEEDS"].split() if s]
enabled = set(s for s in os.environ["STAGE55_METHODS"].split() if s)
gammas = [g for g in os.environ["STAGE55_GAMMAS"].split() if g]
epoch = os.environ["STAGE55_EPOCH"]

methods = []
if "vit_plain" in enabled:
    methods.append(("Plain ViT / TransReID global", "vit_plain"))
if "rottrans" in enabled:
    methods.append(("RotTrans", "rottrans"))
if "adafreq" in enabled:
    methods.append(("AdaFreq", "adafreq"))
if "hfa_norw" in enabled:
    methods.append(("HFA-NoRW", "hfa_norw"))
if "hfa_rw" in enabled:
    methods.append(("HFA-RW", "hfa_rw"))
if "cdeltae" in enabled:
    for gamma in gammas:
        key = "hfa_rw_cdeltae_g" + gamma.replace("0.", "").replace(".", "")
        methods.append((f"HFA-RW + C_deltaE blindspot gamma={gamma}", key))
if "color_deltae_aux" in enabled:
    methods.append(("HFA-RW + spatial C_deltaE aux mix=0.30", "hfa_rw_color_deltae_aux_m30"))
if "color_light_aux" in enabled:
    methods.append(("HFA-RW + spatial C_color(light+ab+s) aux mix=0.30", "hfa_rw_color_light_aux_m30"))
if "color_light_aux_rel" in enabled:
    methods.append(("HFA-RW + spatial C_color aux + blindspot gamma=0.20", "hfa_rw_color_light_aux_rel_g20_m30"))

rows = []
for label, key in methods:
    for seed in seeds:
        path = base / f"{key}__seed{seed}_selfremoval_e{epoch}.json"
        row = {"method": label, "key": key, "seed": seed, "source": str(path)}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics", {})
            row.update({
                "mAP": metrics.get("mAP", 0.0) * 100.0,
                "rank1": metrics.get("rank1", 0.0) * 100.0,
                "rank5": metrics.get("rank5", 0.0) * 100.0,
                "rank10": metrics.get("rank10", 0.0) * 100.0,
                "mINP": metrics.get("mINP", 0.0) * 100.0,
                "valid_queries": metrics.get("valid_queries", ""),
                "num_images": payload.get("num_images", ""),
                "num_ids": payload.get("num_ids", ""),
            })
        else:
            row["missing"] = str(path)
        rows.append(row)

fields = ["method", "key", "seed", "mAP", "rank1", "rank5", "rank10", "mINP", "valid_queries", "num_images", "num_ids", "source", "missing"]
seed_path = base / "corn_yoloseg_selfremoval_stage55_seed_rows.tsv"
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
summary_path = base / "corn_yoloseg_selfremoval_stage55_mean_std.tsv"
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

run_visualizations() {
  local GAMMA_KEY
  GAMMA_KEY=$(gamma_key "$VISUAL_GAMMA")
  local BASE_JSON="$BASE_OUT/hfa_rw__seed${VISUAL_SEED}_selfremoval_e${MAX_EPOCHS}.json"
  local COLOR_JSON="$BASE_OUT/hfa_rw_cdeltae_g${GAMMA_KEY}__seed${VISUAL_SEED}_selfremoval_e${MAX_EPOCHS}.json"
  local VIS_DIR="$BASE_OUT/visuals_seed${VISUAL_SEED}_cdeltae_g${GAMMA_KEY}"
  cd "$REPO" || return 1
  if [ -f "$BASE_JSON" ] && [ -f "$COLOR_JSON" ]; then
    python scripts/visualize_corn_reid_good_bad_stage55.py \
      --baseline-json "$BASE_JSON" \
      --color-json "$COLOR_JSON" \
      --image-root "$IMAGE_ROOT" \
      --mask-root "$MASK_ROOT" \
      --out-dir "$VIS_DIR" \
      --max-rows 12 || true
  fi
  python scripts/visualize_corn_cdeltae_stage.py \
    --image-root "$IMAGE_ROOT" \
    --mask-root "$MASK_ROOT" \
    --sam-white-root "$IMAGE_ROOT" \
    --out-dir "$BASE_OUT/cdeltae_map_diagnostics" \
    --kernel 33 \
    --nonhf-mode weak \
    --inner-radius 6 \
    --max-board-rows 12 || true
}

run_visualizations_if_enabled() {
  case "$RUN_COLOR_VIS" in
    1|true|TRUE|yes|YES|on|ON)
      run_visualizations || true
      ;;
    *)
      echo "===== SKIP COLOR VIS RUN_COLOR_VIS=$RUN_COLOR_VIS ====="
      ;;
  esac
}

echo "===== CORN YOLOSEG SELFREMOVAL STAGE55 START $(date '+%F %T') ====="
echo "config: MAX_EPOCHS=$MAX_EPOCHS RUN_COLOR_VIS=$RUN_COLOR_VIS METHODS=$METHODS_STR SEEDS=$SEEDS_STR"
mkdir -p "$BASE_OUT"
verify_inputs || exit 1
build_manifests_if_needed || exit 1

for SEED in $SEEDS_STR; do
  if method_enabled vit_plain; then
    run_variant "$SEED" vit_plain || exit 1
  fi
  if method_enabled rottrans; then
    run_variant "$SEED" rottrans || exit 1
  fi
  if method_enabled adafreq; then
    run_variant "$SEED" adafreq || exit 1
  fi
  if method_enabled hfa_norw; then
    run_variant "$SEED" hfa_norw "${hfa_norw_opts[@]}" || exit 1
  fi
  if method_enabled hfa_rw; then
    run_variant "$SEED" hfa_rw || exit 1
  fi
  if method_enabled cdeltae; then
    for GAMMA in $CDELTAE_GAMMAS_STR; do
      KEY=$(gamma_key "$GAMMA")
      run_variant "$SEED" "hfa_rw_cdeltae_g${KEY}" \
        "${cdeltae_opts[@]}" \
        MODEL.HF_PIGMENT_RELIABILITY_GAMMA "$GAMMA" || exit 1
    done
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
  run_visualizations_if_enabled
done

write_summary
run_visualizations_if_enabled
echo "===== CORN YOLOSEG SELFREMOVAL STAGE55 END $(date '+%F %T') ====="

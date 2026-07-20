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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/apple_mixed_selfremoval_stage58}
MANIFEST=${MANIFEST:-$REPO/data/apple350/splits/apple350_hard_mixed_selfremoval_seed42_linux.json}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

SEEDS_STR=${SEEDS:-"1234"}
METHODS_STR=${METHODS:-"vit_plain rottrans"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-96}
SPLIT=${SPLIT:-mixed_self}

method_enabled() {
  local NEEDLE="$1"
  case " $METHODS_STR " in
    *" $NEEDLE "*) return 0 ;;
    *) return 1 ;;
  esac
}

verify_inputs() {
  if [ ! -f "$MANIFEST" ]; then
    echo "MANIFEST missing: $MANIFEST"
    return 2
  fi
  if [ ! -f "$PRETRAIN" ]; then
    echo "PRETRAIN missing: $PRETRAIN"
    return 2
  fi
  cd "$REPO" || return 1
  APPLE_MANIFEST="$MANIFEST" APPLE_SPLIT="$SPLIT" python - <<'PY'
import json
import os
from pathlib import Path

manifest = Path(os.environ["APPLE_MANIFEST"])
split_name = os.environ["APPLE_SPLIT"]
payload = json.loads(manifest.read_text(encoding="utf-8"))
missing = []
for section in ["train"]:
    for row in payload.get(section, []):
        if not Path(row["path"]).exists():
            missing.append(row["path"])
for part in ["query", "gallery"]:
    for row in payload["eval"][split_name][part]:
        if not Path(row["path"]).exists():
            missing.append(row["path"])
print(
    "apple_stage58_input_check "
    f"train={len(payload.get('train', []))} "
    f"query={len(payload['eval'][split_name]['query'])} "
    f"gallery={len(payload['eval'][split_name]['gallery'])} "
    f"missing={len(missing)}"
)
if missing:
    print("first_missing=" + ";".join(missing[:20]))
    raise SystemExit(3)
PY
}

common_train_opts=()
set_common_train_opts() {
  local SEED="$1"
  common_train_opts=(
    DATASETS.NAMES apple_manifest_reid
    DATASETS.ROOT_DIR "$REPO/data"
    DATASETS.SPLIT_FILE "$MANIFEST"
    DATASETS.EVAL_SPLIT "$SPLIT"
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
  MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_AUX_MAP_MODE high_frequency
  MODEL.HF_OBJECT_MASK_MODE off
)

hfa_norw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
)

hfa_rw_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
)

framework_for_method() {
  case "$1" in
    adafreq) echo adafreq ;;
    vit_plain|rottrans) echo rottrans ;;
    *) echo rottrans ;;
  esac
}

config_for_method() {
  case "$1" in
    adafreq) echo "$ADAFREQ_CONFIG" ;;
    hfa_norw|hfa_rw) echo "$HF_CONFIG" ;;
    vit_plain|rottrans) echo "$ROT_CONFIG" ;;
    *) echo "$ROT_CONFIG" ;;
  esac
}

eval_opts_for_method() {
  case "$1" in
    adafreq) echo MODEL.SIE_CAMERA False MODEL.SIE_VIEW False ;;
    hfa_norw|hfa_rw) echo MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False ;;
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
    echo "===== TRAIN Apple mixed $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ADAFREQ_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.SIE_CAMERA False \
      MODEL.SIE_VIEW False \
      DATALOADER.SAMPLER softmax_triplet \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  elif [ "$METHOD" = "vit_plain" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN Apple mixed $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.JPM False MODEL.JPM_ROTATION False MODEL.RE_ARRANGE True MODEL.STRIDE_SIZE "[16,16]" \
      MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  elif [ "$METHOD" = "rottrans" ]; then
    cd "$REPO/third_party/RotTrans" || return 1
    echo "===== TRAIN Apple mixed $METHOD seed=$SEED START $(date '+%F %T') ====="
    python train.py --config_file "$ROT_CONFIG" \
      "${common_train_opts[@]}" \
      MODEL.JPM True MODEL.JPM_ROTATION True MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False \
      OUTPUT_DIR "$OUT" \
      2>&1 | tee -a "$OUT/run_console.log"
  else
    cd "$REPO/third_party/RotTrans" || return 1
    python train.py --config_file "$HF_CONFIG" "${common_train_opts[@]}" "${hf_base_opts[@]}" "$@" OUTPUT_DIR "$OUT" 2>&1 | tee -a "$OUT/run_console.log"
  fi
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Apple mixed $METHOD seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_variant_if_needed() {
  local SEED="$1"
  local METHOD="$2"
  local OUT_JSON="$BASE_OUT/${METHOD}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  local WEIGHT="$BASE_OUT/${METHOD}_seed${SEED}/transformer_${MAX_EPOCHS}.pth"
  local EVAL_EXTRA=()
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $METHOD seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT ====="
    return 2
  fi
  cd "$REPO" || return 1
  case "$METHOD" in
    adafreq)
      EVAL_EXTRA=(MODEL.SIE_CAMERA False MODEL.SIE_VIEW False)
      ;;
    vit_plain)
      EVAL_EXTRA=(MODEL.JPM False MODEL.JPM_ROTATION False MODEL.RE_ARRANGE True MODEL.STRIDE_SIZE "[16,16]" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
      ;;
    rottrans)
      EVAL_EXTRA=(MODEL.JPM True MODEL.JPM_ROTATION True MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
      ;;
    hfa_norw|hfa_rw)
      EVAL_EXTRA=(MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
      ;;
    *)
      EVAL_EXTRA=(MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
      ;;
  esac
  echo "===== EVAL Apple mixed $METHOD seed=$SEED selfremoval START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework "$(framework_for_method "$METHOD")" \
    --repo-root "$REPO" \
    --config-file "$(config_for_method "$METHOD")" \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.DEVICE_ID "'0'" \
    "${EVAL_EXTRA[@]}" \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL Apple mixed $METHOD seed=$SEED selfremoval END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE58_OUT="$BASE_OUT" STAGE58_SEEDS="$SEEDS_STR" STAGE58_METHODS="$METHODS_STR" STAGE58_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["STAGE58_OUT"])
seeds = [s for s in os.environ["STAGE58_SEEDS"].split() if s]
enabled = set(s for s in os.environ["STAGE58_METHODS"].split() if s)
epoch = os.environ["STAGE58_EPOCH"]
labels = {
    "adafreq": "AdaFreq",
    "hfa_norw": "HFA-NoRW",
    "hfa_rw": "HFA-RW",
    "vit_plain": "TransReID",
    "rottrans": "RotTrans",
}
methods = [(labels[key], key) for key in ["vit_plain", "rottrans", "adafreq", "hfa_norw", "hfa_rw"] if key in enabled]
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
seed_path = base / "apple_mixed_selfremoval_stage58_seed_rows.tsv"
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
summary_path = base / "apple_mixed_selfremoval_stage58_mean_std.tsv"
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

echo "===== APPLE MIXED SELFREMOVAL STAGE58 START $(date '+%F %T') ====="
mkdir -p "$BASE_OUT"
verify_inputs || exit 1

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
    run_variant "$SEED" hfa_rw "${hfa_rw_opts[@]}" || exit 1
  fi
done

write_summary
echo "===== APPLE MIXED SELFREMOVAL STAGE58 END $(date '+%F %T') ====="

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images

REST_BASE=$REPO/outputs/RotTrans/wogan_merged_restquery_fusion_multiseed_4090
FOLLOW_OUT=$REPO/outputs/RotTrans/wogan_followup_blur_split_4090
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
REST_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged.json
SPLIT2_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_linux_deranged.json

SEEDS=(1234 2027 3407)
mkdir -p "$FOLLOW_OUT" "$SPLIT_DIR"

common_rect_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.EVAL_SPLIT normal
)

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

hf_reliability_opts=(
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
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
)

rottrans_eval_opts=(MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False)
adafreq_eval_opts=(MODEL.SIE_CAMERA False MODEL.SIE_VIEW False)

train_rottrans_if_needed() {
  local MANIFEST="$1"
  local SEED="$2"
  local OUT="$3"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP RotTrans seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN RotTrans seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SEED") \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_adafreq_if_needed() {
  local MANIFEST="$1"
  local SEED="$2"
  local OUT="$3"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP AdaFreq seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN AdaFreq seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SEED") \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    DATALOADER.SAMPLER softmax_triplet \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_hf_reliability_if_needed() {
  local MANIFEST="$1"
  local SEED="$2"
  local OUT="$3"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP HF reliability seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN HF reliability seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SEED") \
    "${hf_reliability_opts[@]}" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN HF reliability seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_rect_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local MANIFEST="$3"
  local WEIGHT="$4"
  local OUT_JSON="$5"
  shift 5
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL existing $OUT_JSON ====="
    return 0
  fi
  mkdir -p "$(dirname "$OUT_JSON")"
  cd "$REPO"
  echo "===== EVAL $OUT_JSON START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework "$FRAMEWORK" \
    --repo-root "$REPO" \
    --config-file "$CONFIG" \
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
    "$@" \
    2>&1 | tee "${OUT_JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== EVAL $OUT_JSON END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

fusion_if_needed() {
  local MANIFEST="$1"
  local SEED="$2"
  local ROT_WEIGHT="$3"
  local ADA_WEIGHT="$4"
  local OUT_DIR="$5"
  local JSON="$6"
  if [ -f "$JSON" ]; then
    echo "===== SKIP FUSION existing $JSON ====="
    return 0
  fi
  mkdir -p "$OUT_DIR"
  cd "$REPO"
  echo "===== FUSION seed=$SEED $JSON START $(date '+%F %T') ====="
  python scripts/eval_arf_mc_dual_expert.py \
    --mode rect \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --splits normal \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$ROT_CONFIG" \
    --base-weight "$ROT_WEIGHT" \
    --base-opt MODEL.HF_BRANCH False \
    --base-opt MODEL.HF_MASK_BRANCH False \
    --aux-framework adafreq \
    --aux-config "$ADAFREQ_CONFIG" \
    --aux-weight "$ADA_WEIGHT" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 96 \
    --device-id 0 \
    --cache-dir "$OUT_DIR/feature_cache" \
    --meta-cache-dir "$OUT_DIR/meta_cache" \
    --meta-max-per-id 3 \
    --meta-seed "$SEED" \
    --alpha-min 0.0 \
    --alpha-max 1.0 \
    --tau 0.05 \
    --steps 300 \
    --lr 0.05 \
    --l2 0.001 \
    --arf-steps 800 \
    --arf-lr 0.03 \
    --arf-l2 0.001 \
    --neg-per-pos 16 \
    --rrf-k 60 \
    --topk 10 \
    --alphas 0.0,0.3,0.5,0.7,1.0 \
    --out "$JSON" \
    2>&1 | tee "${JSON%.json}.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== FUSION seed=$SEED $JSON END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

build_split_manifests() {
  cd "$REPO"
  if [ ! -f "$SPLIT2_MANIFEST" ]; then
    python scripts/build_wogan_manifest.py \
      --root "$IMAGE_ROOT" \
      --out "$SPLIT2_MANIFEST" \
      --remote-root "$IMAGE_ROOT" \
      --seed 42 \
      --train-shots 2 \
      --gallery-shots 2 \
      --derange-gallery
  fi

  for RADIUS in 1.0 2.0; do
    local TAG="blur_r${RADIUS/./}"
    local OUT_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1_eval_perturb/$TAG/images
    local OUT_MANIFEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged_${TAG}_evalboth.json
    if [ ! -f "$OUT_MANIFEST" ]; then
      python scripts/build_eval_perturb_manifest.py \
        --manifest "$REST_MANIFEST" \
        --source-root "$IMAGE_ROOT" \
        --out-image-root "$OUT_ROOT" \
        --out-manifest "$OUT_MANIFEST" \
        --mode gaussian_blur \
        --radius "$RADIUS" \
        --eval-target both
    fi
  done
}

write_blur_summary() {
  cd "$REPO"
  WOGAN_FOLLOW_OUT="$FOLLOW_OUT" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["WOGAN_FOLLOW_OUT"])
rows = []
for path in sorted((base / "blur_lowpass").glob("*.json")):
    name = path.stem
    payload = json.loads(path.read_text(encoding="utf-8"))
    for split, metrics in payload.get("results", {}).items():
        if split != "normal":
            continue
        parts = name.split("__")
        rows.append({
            "tag": parts[0],
            "method": parts[1] if len(parts) > 1 else name,
            "seed": parts[2].replace("seed", "") if len(parts) > 2 and parts[2].startswith("seed") else "",
            "strategy": "",
            "mAP": metrics["mAP"] * 100,
            "rank1": metrics["rank1"] * 100,
            "mINP": metrics["mINP"] * 100,
            "num_query": metrics["num_query"],
            "num_gallery": metrics["num_gallery"],
            "source": str(path),
        })
for path in sorted((base / "blur_lowpass").glob("*fusion*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    parts = path.stem.split("__")
    for row in payload.get("rows", []):
        if row.get("split") != "normal":
            continue
        if row.get("strategy") not in {"learnable_global_alpha", "base_alpha0.0", "aux_alpha1.0", "fixed_a0.5", "fixed_a0.7"}:
            continue
        rows.append({
            "tag": parts[0],
            "method": "RotTrans+AdaFreq",
            "seed": parts[2].replace("seed", "") if len(parts) > 2 and parts[2].startswith("seed") else "",
            "strategy": row.get("strategy"),
            "mAP": float(row["mAP"]) * 100,
            "rank1": float(row["rank1"]) * 100,
            "mINP": float(row["mINP"]) * 100,
            "num_query": "",
            "num_gallery": "",
            "source": str(path),
            "alpha_mean": row.get("alpha_mean", row.get("alpha", "")),
        })
fields = ["tag", "method", "seed", "strategy", "mAP", "rank1", "mINP", "num_query", "num_gallery", "alpha_mean", "source"]
out = base / "wogan_blur_lowpass_results.tsv"
with out.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")
print(out.read_text(encoding="utf-8"))
PY
}

write_split2_summary() {
  cd "$REPO"
  WOGAN_FOLLOW_OUT="$FOLLOW_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["WOGAN_FOLLOW_OUT"]) / "split_2train_2gallery_restquery"
rows = []
for path in sorted(base.glob("*_eval_e20.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    parts = path.stem.split("__")
    seed = ""
    if len(parts) > 1 and parts[1].startswith("seed"):
        seed = parts[1].split("_")[0].replace("seed", "")
    metrics = payload["results"]["normal"]
    rows.append({
        "seed": seed,
        "method": parts[0],
        "strategy": "expert",
        "mAP": metrics["mAP"] * 100,
        "rank1": metrics["rank1"] * 100,
        "mINP": metrics["mINP"] * 100,
        "num_query": metrics["num_query"],
        "num_gallery": metrics["num_gallery"],
        "alpha_mean": "",
        "source": str(path),
    })
for path in sorted(base.glob("*fusion*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    parts = path.stem.split("__")
    for row in payload.get("rows", []):
        if row.get("split") != "normal":
            continue
        if row.get("strategy") not in {"learnable_global_alpha", "base_alpha0.0", "aux_alpha1.0", "fixed_a0.5", "fixed_a0.7"}:
            continue
        rows.append({
            "seed": parts[1].replace("seed", "") if len(parts) > 1 else "",
            "method": "RotTrans+AdaFreq",
            "strategy": row.get("strategy"),
            "mAP": float(row["mAP"]) * 100,
            "rank1": float(row["rank1"]) * 100,
            "mINP": float(row["mINP"]) * 100,
            "num_query": "",
            "num_gallery": "",
            "alpha_mean": row.get("alpha_mean", row.get("alpha", "")),
            "source": str(path),
        })
fields = ["seed", "method", "strategy", "mAP", "rank1", "mINP", "num_query", "num_gallery", "alpha_mean", "source"]
seed_out = base / "wogan_2train_2gallery_restquery_seed_rows.tsv"
with seed_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

def mean(vals):
    return sum(vals) / len(vals)
def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
groups = defaultdict(list)
for row in rows:
    groups[(row["method"], row["strategy"])].append(row)
summary_fields = ["method", "strategy", "n", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_out = base / "wogan_2train_2gallery_restquery_mean_std.tsv"
with summary_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for (method, strategy), vals in sorted(groups.items()):
        maps = [float(v["mAP"]) for v in vals]
        r1s = [float(v["rank1"]) for v in vals]
        minps = [float(v["mINP"]) for v in vals]
        row = {
            "method": method,
            "strategy": strategy,
            "n": len(vals),
            "mAP_mean": mean(maps),
            "mAP_std": std(maps),
            "rank1_mean": mean(r1s),
            "rank1_std": std(r1s),
            "mINP_mean": mean(minps),
            "mINP_std": std(minps),
        }
        f.write("\t".join(str(row[field]) for field in summary_fields) + "\n")
print(seed_out.read_text(encoding="utf-8"))
print(summary_out.read_text(encoding="utf-8"))
PY
}

run_blur_lowpass() {
  echo "===== WOGAN BLUR/LOWPASS START $(date '+%F %T') ====="
  local BLUR_OUT=$FOLLOW_OUT/blur_lowpass
  mkdir -p "$BLUR_OUT"
  local TAGS=("orig:$REST_MANIFEST" "blur_r10:$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged_blur_r10_evalboth.json" "blur_r20:$SPLIT_DIR/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged_blur_r20_evalboth.json")
  for SEED in 3407 1234; do
    local ROT_WEIGHT=$REST_BASE/rottrans_seed${SEED}/transformer_20.pth
    local ADA_WEIGHT=$REST_BASE/adafreq_seed${SEED}/transformer_20.pth
    if [ "$SEED" = "1234" ] && [ -f "$REST_BASE/adafreq_seed1234_rerun1/transformer_20.pth" ]; then
      ADA_WEIGHT=$REST_BASE/adafreq_seed1234_rerun1/transformer_20.pth
    fi
    for ITEM in "${TAGS[@]}"; do
      local TAG=${ITEM%%:*}
      local MANIFEST=${ITEM#*:}
      eval_rect_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$ROT_WEIGHT" "$BLUR_OUT/${TAG}__RotTrans__seed${SEED}.json" "${rottrans_eval_opts[@]}" || return $?
      eval_rect_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$ADA_WEIGHT" "$BLUR_OUT/${TAG}__AdaFreq__seed${SEED}.json" "${adafreq_eval_opts[@]}" || return $?
      fusion_if_needed "$MANIFEST" "$SEED" "$ROT_WEIGHT" "$ADA_WEIGHT" "$BLUR_OUT/${TAG}__fusion__seed${SEED}" "$BLUR_OUT/${TAG}__fusion__seed${SEED}.json" || return $?
    done
  done

  local HF_OUT=$FOLLOW_OUT/hf_reliability_3train_seed3407
  train_hf_reliability_if_needed "$REST_MANIFEST" 3407 "$HF_OUT" || return $?
  for ITEM in "${TAGS[@]}"; do
    local TAG=${ITEM%%:*}
    local MANIFEST=${ITEM#*:}
    eval_rect_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$HF_OUT/transformer_20.pth" "$BLUR_OUT/${TAG}__HF_reliability_only__seed3407.json" "${hf_reliability_opts[@]}" || return $?
  done
  write_blur_summary || true
  echo "===== WOGAN BLUR/LOWPASS END $(date '+%F %T') ====="
}

run_split2_multiseed() {
  echo "===== WOGAN 2TRAIN 2GALLERY RESTQUERY START $(date '+%F %T') ====="
  local OUT_BASE=$FOLLOW_OUT/split_2train_2gallery_restquery
  mkdir -p "$OUT_BASE"
  for SEED in "${SEEDS[@]}"; do
    local ROT_OUT=$OUT_BASE/rottrans_seed${SEED}
    local ADA_OUT=$OUT_BASE/adafreq_seed${SEED}
    local HF_OUT=$OUT_BASE/hf_reliability_seed${SEED}
    train_rottrans_if_needed "$SPLIT2_MANIFEST" "$SEED" "$ROT_OUT" || return $?
    eval_rect_if_needed rottrans "$ROT_CONFIG" "$SPLIT2_MANIFEST" "$ROT_OUT/transformer_20.pth" "$OUT_BASE/RotTrans__seed${SEED}_eval_e20.json" "${rottrans_eval_opts[@]}" || return $?
    train_adafreq_if_needed "$SPLIT2_MANIFEST" "$SEED" "$ADA_OUT" || return $?
    eval_rect_if_needed adafreq "$ADAFREQ_CONFIG" "$SPLIT2_MANIFEST" "$ADA_OUT/transformer_20.pth" "$OUT_BASE/AdaFreq__seed${SEED}_eval_e20.json" "${adafreq_eval_opts[@]}" || return $?
    train_hf_reliability_if_needed "$SPLIT2_MANIFEST" "$SEED" "$HF_OUT" || return $?
    eval_rect_if_needed rottrans "$HF_CONFIG" "$SPLIT2_MANIFEST" "$HF_OUT/transformer_20.pth" "$OUT_BASE/HF_reliability_only__seed${SEED}_eval_e20.json" "${hf_reliability_opts[@]}" || return $?
    fusion_if_needed "$SPLIT2_MANIFEST" "$SEED" "$ROT_OUT/transformer_20.pth" "$ADA_OUT/transformer_20.pth" "$OUT_BASE/fusion_seed${SEED}" "$OUT_BASE/RotTrans_AdaFreq_fusion__seed${SEED}.json" || return $?
    write_split2_summary || true
  done
  write_split2_summary || true
  echo "===== WOGAN 2TRAIN 2GALLERY RESTQUERY END $(date '+%F %T') ====="
}

STATUS=0
echo "===== WOGAN FOLLOWUP EXPERIMENTS START $(date '+%F %T') ====="
echo "FOLLOW_OUT=$FOLLOW_OUT"
nvidia-smi || true
build_split_manifests || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_blur_lowpass || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_split2_multiseed || STATUS=$?; fi
write_blur_summary || true
write_split2_summary || true
echo "===== WOGAN FOLLOWUP EXPERIMENTS END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

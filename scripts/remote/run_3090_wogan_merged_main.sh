#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_merged_yolo_bbox_v1_main_3090
MANIFEST=$REPO/data/wogan_merged_yolo_bbox_v1/splits/wogan_merged_yolo_bbox_v1_closed_3train_1query_1gallery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth

ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ROT_HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

ROTTRANS_OUT=$BASE_OUT/01_rottrans_b12_lr2e3_e20_seed42
ADAFREQ_OUT=$BASE_OUT/02_adafreq_b12_lr2e3_e20_seed42
HF_NO_REGION_OUT=$BASE_OUT/03_hf_no_region_r050_b12_lr2e3_e20_seed42
HF_REL_OUT=$BASE_OUT/04_hf_reliability_only_r050_b12_lr2e3_e20_seed42
ROT_REL_OUT=$BASE_OUT/05_rotation_reliability_only_r050_rrc001_validTrue_warmstep_texturesoft_b12_lr2e3_e20_seed42
DUAL_REL_OUT=$BASE_OUT/06_dual_reliability_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b12_lr2e3_e20_seed42
FUSION_OUT=$BASE_OUT/07_rottrans_adafreq_fusion

mkdir -p "$BASE_OUT" "$FUSION_OUT"

common_data_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$MANIFEST"
  DATASETS.EVAL_SPLIT normal
)

common_solver_opts=(
  SOLVER.SEED 42
  SOLVER.MAX_EPOCHS 20
  SOLVER.BASE_LR 0.002
  SOLVER.IMS_PER_BATCH 12
  DATALOADER.NUM_INSTANCE 3
  DATALOADER.NUM_WORKERS 2
  SOLVER.LOG_PERIOD 10
  SOLVER.EVAL_PERIOD 5
  SOLVER.CHECKPOINT_PERIOD 5
  TEST.IMS_PER_BATCH 32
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
)

hf_no_region_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK False
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_REGION_ROT_WARMUP_MODE constant
)

hf_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK False
  MODEL.HF_REGION_ROT_TEXTURE_MODE off
  MODEL.HF_REGION_ROT_WARMUP_MODE constant
)

rotation_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING False
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK True
  MODEL.HF_REGION_ROT_ADAPTIVE False
  MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off
  MODEL.HF_REGION_ROT_TEXTURE_MODE soft
  MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75
  MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20
  MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True
  MODEL.HF_REGION_ROT_WARMUP_MODE step
  MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11
  MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11
)

dual_reliability_opts=(
  MODEL.HF_RELIABILITY_WEIGHTING True
  MODEL.HF_RELIABILITY_MIN_SCALE 0.25
  MODEL.HF_RELIABILITY_GATE_MODE off
  MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01
  MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True
  MODEL.HF_REGION_ROT_VALID_MASK True
  MODEL.HF_REGION_ROT_ADAPTIVE False
  MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off
  MODEL.HF_REGION_ROT_TEXTURE_MODE soft
  MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75
  MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20
  MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True
  MODEL.HF_REGION_ROT_WARMUP_MODE step
  MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11
  MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11
)

train_rottrans_if_needed() {
  local OUT="$ROTTRANS_OUT"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP RotTrans TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN Wogan-merged RotTrans START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_CONFIG" \
    "${common_data_opts[@]}" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    "${common_solver_opts[@]}" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan-merged RotTrans END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_adafreq_if_needed() {
  local OUT="$ADAFREQ_OUT"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP AdaFreq TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN Wogan-merged AdaFreq START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    "${common_data_opts[@]}" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    DATALOADER.SAMPLER softmax_triplet \
    "${common_solver_opts[@]}" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan-merged AdaFreq END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_hf_variant_if_needed() {
  local NAME="$1"
  local OUT="$2"
  shift 2
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP $NAME TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN Wogan-merged $NAME START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_HF_CONFIG" \
    "${common_data_opts[@]}" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    "${hf_base_opts[@]}" \
    "$@" \
    "${common_solver_opts[@]}" \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN Wogan-merged $NAME END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_method_if_needed() {
  local NAME="$1"
  local FRAMEWORK="$2"
  local CONFIG="$3"
  local OUT="$4"
  shift 4
  cd "$REPO"
  for E in 5 10 15 20; do
    local JSON="$OUT/wogan_merged_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $NAME $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $NAME $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL Wogan-merged $NAME epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "${common_data_opts[@]}" \
      "$@" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL Wogan-merged $NAME epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

write_training_summary() {
  cd "$REPO"
  WOGAN_MERGED_BASE_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["WOGAN_MERGED_BASE_OUT"])
methods = [
    ("RotTrans", base / "01_rottrans_b12_lr2e3_e20_seed42"),
    ("AdaFreq", base / "02_adafreq_b12_lr2e3_e20_seed42"),
    ("HF no region", base / "03_hf_no_region_r050_b12_lr2e3_e20_seed42"),
    ("HF reliability only", base / "04_hf_reliability_only_r050_b12_lr2e3_e20_seed42"),
    ("rotation reliability only", base / "05_rotation_reliability_only_r050_rrc001_validTrue_warmstep_texturesoft_b12_lr2e3_e20_seed42"),
    ("dual reliability", base / "06_dual_reliability_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b12_lr2e3_e20_seed42"),
]

rows = []
for method, out in methods:
    for path in sorted(out.glob("wogan_merged_eval_e*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        epoch = int(path.stem.split("_e")[-1])
        for split, metrics in payload["results"].items():
            rows.append({
                "method": method,
                "epoch": epoch,
                "split": split,
                "mAP": metrics["mAP"] * 100,
                "rank1": metrics["rank1"] * 100,
                "mINP": metrics["mINP"] * 100,
                "num_query": metrics["num_query"],
                "num_gallery": metrics["num_gallery"],
                "json": str(path),
            })

fields = ["method", "epoch", "split", "mAP", "rank1", "mINP", "num_query", "num_gallery", "json"]
with (base / "wogan_merged_compare_all_epochs.tsv").open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(str(row[field]) for field in fields) + "\n")

best_rows = []
for method, _ in methods:
    candidates = [row for row in rows if row["method"] == method and row["split"] == "normal"]
    if candidates:
        best_rows.append(max(candidates, key=lambda row: (row["mAP"], row["rank1"], row["mINP"])))

with (base / "wogan_merged_compare_best_normal.tsv").open("w", encoding="utf-8") as handle:
    handle.write("\t".join(fields) + "\n")
    for row in best_rows:
        handle.write("\t".join(str(row[field]) for field in fields) + "\n")

print("===== WOGAN-MERGED COMPARE BEST NORMAL =====")
summary_path = base / "wogan_merged_compare_best_normal.tsv"
print(summary_path.read_text(encoding="utf-8") if summary_path.exists() else "missing summary")
PY
}

run_dual_expert_fusion() {
  cd "$REPO"
  mkdir -p "$FUSION_OUT"
  local ROT_WEIGHT="$ROTTRANS_OUT/transformer_20.pth"
  local ADA_WEIGHT="$ADAFREQ_OUT/transformer_20.pth"
  if [ ! -f "$ROT_WEIGHT" ] || [ ! -f "$ADA_WEIGHT" ]; then
    echo "===== SKIP FUSION missing RotTrans/AdaFreq epoch20 weights ====="
    return 0
  fi

  local JSON="$FUSION_OUT/wogan_merged_rottrans_e20_adafreq_e20_arf_mc.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP FUSION existing $JSON ====="
  else
    echo "===== FUSION Wogan-merged RotTrans/AdaFreq ARF-MC START $(date '+%F %T') ====="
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
      --batch-size 64 \
      --device-id 0 \
      --cache-dir "$FUSION_OUT/feature_cache" \
      --meta-cache-dir "$FUSION_OUT/meta_cache" \
      --meta-max-per-id 3 \
      --meta-seed 3407 \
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
      2>&1 | tee "$FUSION_OUT/wogan_merged_arf_mc.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== FUSION Wogan-merged ARF-MC END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  fi

  WOGAN_MERGED_FUSION_JSON="$JSON" WOGAN_MERGED_FUSION_OUT="$FUSION_OUT" python - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["WOGAN_MERGED_FUSION_JSON"])
out = Path(os.environ["WOGAN_MERGED_FUSION_OUT"])
if not path.exists():
    print(f"missing fusion json: {path}")
    raise SystemExit(0)

data = json.loads(path.read_text(encoding="utf-8"))
rows = data.get("rows", [])
fields = ["strategy", "kind", "split", "alpha", "mAP", "rank1", "mINP", "alpha_mean", "alpha_std", "meta_loss", "meta_pairs"]
with (out / "wogan_merged_fusion_rows.tsv").open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

print("===== WOGAN-MERGED FUSION ROWS =====")
print((out / "wogan_merged_fusion_rows.tsv").read_text(encoding="utf-8"))
PY
}

STATUS=0
echo "===== WOGAN-MERGED MAIN EXPERIMENT START $(date '+%F %T') ====="
echo "MANIFEST=$MANIFEST"
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then train_rottrans_if_needed || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed RotTrans rottrans "$ROT_CONFIG" "$ROTTRANS_OUT" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_adafreq_if_needed || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed AdaFreq adafreq "$ADAFREQ_CONFIG" "$ADAFREQ_OUT" MODEL.SIE_CAMERA False MODEL.SIE_VIEW False || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_hf_variant_if_needed "HF no region" "$HF_NO_REGION_OUT" "${hf_no_region_opts[@]}" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed "HF no region" rottrans "$ROT_HF_CONFIG" "$HF_NO_REGION_OUT" "${hf_base_opts[@]}" "${hf_no_region_opts[@]}" || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_hf_variant_if_needed "HF reliability only" "$HF_REL_OUT" "${hf_reliability_opts[@]}" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed "HF reliability only" rottrans "$ROT_HF_CONFIG" "$HF_REL_OUT" "${hf_base_opts[@]}" "${hf_reliability_opts[@]}" || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_hf_variant_if_needed "rotation reliability only" "$ROT_REL_OUT" "${rotation_reliability_opts[@]}" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed "rotation reliability only" rottrans "$ROT_HF_CONFIG" "$ROT_REL_OUT" "${hf_base_opts[@]}" "${rotation_reliability_opts[@]}" || STATUS=$?; fi

if [ "$STATUS" -eq 0 ]; then train_hf_variant_if_needed "dual reliability" "$DUAL_REL_OUT" "${dual_reliability_opts[@]}" || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then eval_method_if_needed "dual reliability" rottrans "$ROT_HF_CONFIG" "$DUAL_REL_OUT" "${hf_base_opts[@]}" "${dual_reliability_opts[@]}" || STATUS=$?; fi

write_training_summary || true
if [ "$STATUS" -eq 0 ]; then run_dual_expert_fusion || STATUS=$?; fi
write_training_summary || true

echo "===== WOGAN-MERGED MAIN EXPERIMENT END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

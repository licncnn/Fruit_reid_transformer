#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/root/Fruit_reid_transformer
VENV=/root/fruit_reid_venv_cloud
source "$VENV/bin/activate"

MANIFEST=$REPO/data/wogan_merged_yolo_bbox_v1/splits/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
BASE_OUT=$REPO/outputs/AdaFreq/wogan_rc_adafreq_stage2_extended_3090
META=$BASE_OUT/job_metadata.tsv

mkdir -p "$BASE_OUT"

# job_name|variant|seed|batch|num_instance|lr|purpose
JOBS=(
  "control_original_b12_seed1234|original|1234|12|4|0.002|old_setting_control_reproduce_adafreq_seed1234"
  "control_rc_mask_b12_seed1234|rc_mask|1234|12|4|0.002|old_setting_rc_mask_rescue_seed1234"
  "control_rc_pos_w005_b12_seed1234|rc_pos_w005|1234|12|4|0.002|old_setting_rc_mask_pos005_rescue_seed1234"

  "abl_fruit_only_seed1234|fruit_only|1234|16|4|0.002|ablation_foreground_mask_only"
  "abl_inner_only_seed1234|inner_only|1234|16|4|0.002|ablation_inner_boundary_suppression"
  "abl_spec_only_seed1234|spec_only|1234|16|4|0.002|ablation_specular_suppression"
  "abl_no_mix_only_seed1234|no_mix_only|1234|16|4|0.002|ablation_disable_random_fft_mix"
  "abl_inner_spec_keepmix_seed1234|inner_spec_keepmix|1234|16|4|0.002|ablation_inner_spec_without_disabling_fft_mix"
  "abl_rc_mask_light_seed1234|rc_mask_light|1234|16|4|0.002|erode_sensitivity_light"
  "abl_rc_mask_strong_seed1234|rc_mask_strong|1234|16|4|0.002|erode_sensitivity_strong"
  "abl_rc_pos_w001_seed1234|rc_pos_w001|1234|16|4|0.002|positive_consistency_weight_001"
  "abl_rc_pos_w010_seed1234|rc_pos_w010|1234|16|4|0.002|positive_consistency_weight_010"

  "lr_original_lr1e3_seed1234|original|1234|16|4|0.001|lr_sensitivity_original_1e3"
  "lr_original_lr5e4_seed1234|original|1234|16|4|0.0005|lr_sensitivity_original_5e4"
  "lr_rc_mask_lr1e3_seed1234|rc_mask|1234|16|4|0.001|lr_sensitivity_rc_mask_1e3"
  "lr_rc_pos_w001_lr1e3_seed1234|rc_pos_w001|1234|16|4|0.001|lr_sensitivity_rc_pos001_1e3"

  "stable_rc_mask_light_seed2027|rc_mask_light|2027|16|4|0.002|stability_light_mask_seed2027"
  "stable_rc_mask_light_seed3407|rc_mask_light|3407|16|4|0.002|stability_light_mask_seed3407"
  "stable_rc_pos_w001_seed2027|rc_pos_w001|2027|16|4|0.002|stability_pos001_seed2027"
  "stable_rc_pos_w001_seed3407|rc_pos_w001|3407|16|4|0.002|stability_pos001_seed3407"
)

write_metadata() {
  {
    echo -e "job_name\tvariant\tseed\tbatch\tnum_instance\tlr\tpurpose"
    for JOB in "${JOBS[@]}"; do
      IFS='|' read -r JOB_NAME VARIANT SEED BATCH NUM_INSTANCE LR PURPOSE <<< "$JOB"
      echo -e "${JOB_NAME}\t${VARIANT}\t${SEED}\t${BATCH}\t${NUM_INSTANCE}\t${LR}\t${PURPOSE}"
    done
  } > "$META"
}

common_opts() {
  local SEED="$1"
  local BATCH="$2"
  local NUM_INSTANCE="$3"
  local LR="$4"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    DATALOADER.SAMPLER softmax_triplet \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR "$LR" \
    SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 10 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 64
}

variant_opts() {
  local VARIANT="$1"
  case "$VARIANT" in
    original)
      echo \
        MODEL.RC_FREQ_ENABLE False \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    fruit_only)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK False \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION False \
        MODEL.RC_FREQ_DISABLE_FFT_MIX False \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    inner_only)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION False \
        MODEL.RC_FREQ_DISABLE_FFT_MIX False \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    spec_only)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK False \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX False \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    no_mix_only)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK False \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION False \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    inner_spec_keepmix)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX False \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    rc_mask)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    rc_mask_light)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.04 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    rc_mask_strong)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.12 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.0
      ;;
    rc_pos_w001)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.01
      ;;
    rc_pos_w005)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.05
      ;;
    rc_pos_w010)
      echo \
        MODEL.RC_FREQ_ENABLE True \
        MODEL.RC_FREQ_INNER_MASK True \
        MODEL.RC_FREQ_ERODE_RATIO 0.08 \
        MODEL.RC_FREQ_SPECULAR_SUPPRESSION True \
        MODEL.RC_FREQ_SPECULAR_V_THRESH 0.88 \
        MODEL.RC_FREQ_SPECULAR_S_THRESH 0.25 \
        MODEL.RC_FREQ_DISABLE_FFT_MIX True \
        MODEL.RC_HF_POS_CONSISTENCY_WEIGHT 0.10
      ;;
    *)
      echo "Unknown variant: $VARIANT" >&2
      return 2
      ;;
  esac
}

train_if_needed() {
  local JOB_NAME="$1"
  local VARIANT="$2"
  local SEED="$3"
  local BATCH="$4"
  local NUM_INSTANCE="$5"
  local LR="$6"
  local OUT="$BASE_OUT/$JOB_NAME"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN $JOB_NAME variant=$VARIANT seed=$SEED batch=$BATCH lr=$LR START $(date '+%F %T') ====="
  python train.py \
    --config_file "$CONFIG" \
    $(common_opts "$SEED" "$BATCH" "$NUM_INSTANCE" "$LR") \
    $(variant_opts "$VARIANT") \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $JOB_NAME END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local JOB_NAME="$1"
  local VARIANT="$2"
  local OUT="$BASE_OUT/$JOB_NAME"
  cd "$REPO"
  for EPOCH in 5 10 15 20; do
    local JSON="$OUT/${JOB_NAME}_eval_e${EPOCH}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${EPOCH}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${EPOCH}.pth ====="
      continue
    fi
    echo "===== EVAL $JOB_NAME epoch=$EPOCH START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework adafreq \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${EPOCH}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 96 \
      --device-id 0 \
      --out "$JSON" \
      DATASETS.NAMES apple_manifest_reid \
      DATASETS.ROOT_DIR "$REPO/data" \
      DATASETS.SPLIT_FILE "$MANIFEST" \
      DATASETS.EVAL_SPLIT normal \
      MODEL.SIE_CAMERA False \
      MODEL.SIE_VIEW False \
      $(variant_opts "$VARIANT") \
      2>&1 | tee "$OUT/${JOB_NAME}_eval_e${EPOCH}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $JOB_NAME epoch=$EPOCH END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

write_summary() {
  cd "$REPO"
  WOGAN_RC2_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["WOGAN_RC2_OUT"])
meta_path = base / "job_metadata.tsv"
meta = {}
if meta_path.exists():
    lines = meta_path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        values = line.split("\t")
        row = dict(zip(header, values))
        meta[row["job_name"]] = row

rows = []
for path in sorted(base.glob("*/*_eval_e*.json")):
    job = path.parent.name
    epoch = int(path.stem.rsplit("_e", 1)[-1])
    payload = json.loads(path.read_text(encoding="utf-8"))
    for split, metrics in payload.get("results", {}).items():
        m = meta.get(job, {})
        rows.append({
            "job_name": job,
            "variant": m.get("variant", ""),
            "seed": m.get("seed", ""),
            "batch": m.get("batch", ""),
            "num_instance": m.get("num_instance", ""),
            "lr": m.get("lr", ""),
            "purpose": m.get("purpose", ""),
            "split": split,
            "epoch": epoch,
            "mAP": metrics["mAP"] * 100,
            "rank1": metrics["rank1"] * 100,
            "mINP": metrics["mINP"] * 100,
            "num_query": metrics["num_query"],
            "num_gallery": metrics["num_gallery"],
            "source": str(path),
        })

fields = ["job_name", "variant", "seed", "batch", "num_instance", "lr", "purpose", "split", "epoch", "mAP", "rank1", "mINP", "num_query", "num_gallery", "source"]
all_out = base / "stage2_all_eval_rows.tsv"
with all_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in sorted(rows, key=lambda r: (r["job_name"], r["split"], r["epoch"])):
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

best_rows = []
for key in sorted({(r["job_name"], r["split"]) for r in rows}):
    candidates = [r for r in rows if (r["job_name"], r["split"]) == key]
    if candidates:
        best_rows.append(max(candidates, key=lambda r: (r["mAP"], r["rank1"], r["mINP"])))

best_out = base / "stage2_best_by_job_split.tsv"
with best_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in sorted(best_rows, key=lambda r: (r["split"], r["variant"], r["seed"], r["job_name"])):
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

def mean(vals):
    return sum(vals) / len(vals)

def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

groups = defaultdict(list)
for row in best_rows:
    groups[(row["variant"], row["batch"], row["lr"], row["split"])].append(row)

summary_fields = ["variant", "batch", "lr", "split", "n", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_out = base / "stage2_group_mean_std.tsv"
with summary_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for key in sorted(groups):
        vals = groups[key]
        maps = [float(v["mAP"]) for v in vals]
        r1s = [float(v["rank1"]) for v in vals]
        minps = [float(v["mINP"]) for v in vals]
        row = {
            "variant": key[0],
            "batch": key[1],
            "lr": key[2],
            "split": key[3],
            "n": len(vals),
            "mAP_mean": mean(maps),
            "mAP_std": std(maps),
            "rank1_mean": mean(r1s),
            "rank1_std": std(r1s),
            "mINP_mean": mean(minps),
            "mINP_std": std(minps),
        }
        f.write("\t".join(str(row[field]) for field in summary_fields) + "\n")

print("===== STAGE2 BEST BY JOB SPLIT TAIL =====")
print("\n".join(best_out.read_text(encoding="utf-8").splitlines()[-40:]))
print("===== STAGE2 GROUP MEAN STD =====")
print(summary_out.read_text(encoding="utf-8"))
PY
}

write_metadata
STATUS=0
echo "===== WOGAN RC-ADAFREQ STAGE2 EXTENDED START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
echo "MANIFEST=$MANIFEST"
nvidia-smi || true

for JOB in "${JOBS[@]}"; do
  IFS='|' read -r JOB_NAME VARIANT SEED BATCH NUM_INSTANCE LR PURPOSE <<< "$JOB"
  echo "===== JOB $JOB_NAME purpose=$PURPOSE ====="
  train_if_needed "$JOB_NAME" "$VARIANT" "$SEED" "$BATCH" "$NUM_INSTANCE" "$LR"
  TRAIN_STATUS=$?
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    STATUS=$TRAIN_STATUS
    echo "===== JOB $JOB_NAME TRAIN FAILED status=$TRAIN_STATUS; CONTINUE NEXT JOB ====="
    write_summary || true
    continue
  fi
  eval_if_needed "$JOB_NAME" "$VARIANT"
  EVAL_STATUS=$?
  if [ "$EVAL_STATUS" -ne 0 ]; then
    STATUS=$EVAL_STATUS
    echo "===== JOB $JOB_NAME EVAL FAILED status=$EVAL_STATUS; CONTINUE NEXT JOB ====="
  fi
  write_summary || true
done

write_summary || true
echo "===== WOGAN RC-ADAFREQ STAGE2 EXTENDED END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

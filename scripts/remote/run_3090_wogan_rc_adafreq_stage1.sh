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
BASE_OUT=$REPO/outputs/AdaFreq/wogan_rc_adafreq_stage1_3090

SEEDS=(1234 2027 3407)
mkdir -p "$BASE_OUT"

common_opts() {
  local SEED="$1"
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
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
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
    rc_mask_pos)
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
    *)
      echo "Unknown variant: $VARIANT" >&2
      return 2
      ;;
  esac
}

train_if_needed() {
  local VARIANT="$1"
  local SEED="$2"
  local OUT="$BASE_OUT/${VARIANT}_seed${SEED}"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN $VARIANT seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$CONFIG" \
    $(common_opts "$SEED") \
    $(variant_opts "$VARIANT") \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN $VARIANT seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_if_needed() {
  local VARIANT="$1"
  local SEED="$2"
  local OUT="$BASE_OUT/${VARIANT}_seed${SEED}"
  cd "$REPO"
  for EPOCH in 5 10 15 20; do
    local JSON="$OUT/${VARIANT}_eval_e${EPOCH}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${EPOCH}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${EPOCH}.pth ====="
      continue
    fi
    echo "===== EVAL $VARIANT seed=$SEED epoch=$EPOCH START $(date '+%F %T') ====="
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
      2>&1 | tee "$OUT/${VARIANT}_eval_e${EPOCH}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $VARIANT seed=$SEED epoch=$EPOCH END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

write_summary() {
  cd "$REPO"
  WOGAN_RC_OUT="$BASE_OUT" python - <<'PY'
import json
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["WOGAN_RC_OUT"])
variants = ["original", "rc_mask", "rc_mask_pos"]
seeds = [1234, 2027, 3407]
rows = []
for variant in variants:
    for seed in seeds:
        out = base / f"{variant}_seed{seed}"
        for path in sorted(out.glob(f"{variant}_eval_e*.json")):
            epoch = int(path.stem.split("_e")[-1])
            payload = json.loads(path.read_text(encoding="utf-8"))
            metrics = payload["results"]["normal"]
            rows.append({
                "variant": variant,
                "seed": seed,
                "epoch": epoch,
                "mAP": metrics["mAP"] * 100,
                "rank1": metrics["rank1"] * 100,
                "mINP": metrics["mINP"] * 100,
                "num_query": metrics["num_query"],
                "num_gallery": metrics["num_gallery"],
                "source": str(path),
            })

fields = ["variant", "seed", "epoch", "mAP", "rank1", "mINP", "num_query", "num_gallery", "source"]
seed_out = base / "wogan_rc_adafreq_seed_epoch_rows.tsv"
with seed_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in sorted(rows, key=lambda r: (r["variant"], r["seed"], r["epoch"])):
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

best_rows = []
for variant in variants:
    for seed in seeds:
        candidates = [row for row in rows if row["variant"] == variant and row["seed"] == seed]
        if candidates:
            best_rows.append(max(candidates, key=lambda r: (r["mAP"], r["rank1"], r["mINP"])))

def mean(vals):
    return sum(vals) / len(vals)

def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

summary_fields = ["variant", "n", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
groups = defaultdict(list)
for row in best_rows:
    groups[row["variant"]].append(row)
summary_out = base / "wogan_rc_adafreq_best_mean_std.tsv"
with summary_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for variant in variants:
        vals = groups.get(variant, [])
        if not vals:
            continue
        maps = [float(v["mAP"]) for v in vals]
        r1s = [float(v["rank1"]) for v in vals]
        minps = [float(v["mINP"]) for v in vals]
        row = {
            "variant": variant,
            "n": len(vals),
            "mAP_mean": mean(maps),
            "mAP_std": std(maps),
            "rank1_mean": mean(r1s),
            "rank1_std": std(r1s),
            "mINP_mean": mean(minps),
            "mINP_std": std(minps),
        }
        f.write("\t".join(str(row[field]) for field in summary_fields) + "\n")

train_re = re.compile(
    r"Epoch\[(\d+)\] Iteration\[(\d+)/(\d+)\] Loss: ([0-9.]+), Acc: ([0-9.]+), Base Lr: ([0-9.eE+-]+)(?:, ID: ([0-9.]+), Tri: ([0-9.]+), RCPos: ([0-9.]+))?"
)
train_rows = []
for variant in variants:
    for seed in seeds:
        log = base / f"{variant}_seed{seed}" / "train_log.txt"
        if not log.exists():
            log = base / f"{variant}_seed{seed}" / "run_console.log"
        if not log.exists():
            continue
        by_epoch = defaultdict(lambda: defaultdict(list))
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = train_re.search(line)
            if not m:
                continue
            epoch = int(m.group(1))
            by_epoch[epoch]["loss"].append(float(m.group(4)))
            by_epoch[epoch]["acc"].append(float(m.group(5)))
            by_epoch[epoch]["lr"].append(float(m.group(6)))
            if m.group(7) is not None:
                by_epoch[epoch]["id_loss"].append(float(m.group(7)))
                by_epoch[epoch]["tri_loss"].append(float(m.group(8)))
                by_epoch[epoch]["rc_pos"].append(float(m.group(9)))
        for epoch, vals in by_epoch.items():
            train_rows.append({
                "variant": variant,
                "seed": seed,
                "epoch": epoch,
                "loss": statistics.mean(vals["loss"]),
                "acc": statistics.mean(vals["acc"]),
                "lr": statistics.mean(vals["lr"]),
                "id_loss": statistics.mean(vals["id_loss"]) if vals["id_loss"] else "",
                "tri_loss": statistics.mean(vals["tri_loss"]) if vals["tri_loss"] else "",
                "rc_pos": statistics.mean(vals["rc_pos"]) if vals["rc_pos"] else "",
            })
train_fields = ["variant", "seed", "epoch", "loss", "acc", "lr", "id_loss", "tri_loss", "rc_pos"]
train_out = base / "wogan_rc_adafreq_train_curves.tsv"
with train_out.open("w", encoding="utf-8") as f:
    f.write("\t".join(train_fields) + "\n")
    for row in sorted(train_rows, key=lambda r: (r["variant"], r["seed"], r["epoch"])):
        f.write("\t".join(str(row.get(field, "")) for field in train_fields) + "\n")

print("===== WOGAN RC ADAFREQ SEED/EPOCH ROWS =====")
print(seed_out.read_text(encoding="utf-8"))
print("===== WOGAN RC ADAFREQ BEST MEAN STD =====")
print(summary_out.read_text(encoding="utf-8"))
print("===== WOGAN RC ADAFREQ TRAIN CURVES TAIL =====")
print("\n".join(train_out.read_text(encoding="utf-8").splitlines()[-25:]))
PY
}

STATUS=0
echo "===== WOGAN RC-ADAFREQ STAGE1 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
nvidia-smi || true

for VARIANT in original rc_mask rc_mask_pos; do
  for SEED in "${SEEDS[@]}"; do
    if [ "$STATUS" -eq 0 ]; then train_if_needed "$VARIANT" "$SEED" || STATUS=$?; fi
    if [ "$STATUS" -eq 0 ]; then eval_if_needed "$VARIANT" "$SEED" || STATUS=$?; fi
    write_summary || true
  done
done

write_summary || true
echo "===== WOGAN RC-ADAFREQ STAGE1 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

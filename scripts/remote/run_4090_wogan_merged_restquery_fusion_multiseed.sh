#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_merged_restquery_fusion_multiseed_4090
MANIFEST=$REPO/data/wogan_merged_yolo_bbox_v1/splits/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth

ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

SEEDS=(1234 2027 3407)
mkdir -p "$BASE_OUT"

common_data_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$MANIFEST"
  DATASETS.EVAL_SPLIT normal
)

train_rottrans_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/rottrans_seed${SEED}"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP RotTrans seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  echo "===== TRAIN RotTrans seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ROT_CONFIG" \
    "${common_data_opts[@]}" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    SOLVER.SEED "$SEED" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 10 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 64 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

train_adafreq_if_needed() {
  local SEED="$1"
  local OUT="$BASE_OUT/adafreq_seed${SEED}"
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP AdaFreq seed=$SEED existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  echo "===== TRAIN AdaFreq seed=$SEED START $(date '+%F %T') ====="
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    "${common_data_opts[@]}" \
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
    TEST.IMS_PER_BATCH 64 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

eval_method_if_needed() {
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local OUT="$3"
  local PREFIX="$4"
  shift 4
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${PREFIX}_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL $PREFIX epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 96 \
      --device-id 0 \
      --out "$JSON" \
      "${common_data_opts[@]}" \
      "$@" \
      2>&1 | tee "$OUT/${PREFIX}_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $PREFIX epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_fusion_if_needed() {
  local SEED="$1"
  local ROT_OUT="$BASE_OUT/rottrans_seed${SEED}"
  local ADA_OUT="$BASE_OUT/adafreq_seed${SEED}"
  local FUSION_OUT="$BASE_OUT/fusion_seed${SEED}"
  local JSON="$FUSION_OUT/wogan_merged_restquery_seed${SEED}_rottrans_adafreq_arf_mc.json"
  mkdir -p "$FUSION_OUT"
  if [ -f "$JSON" ]; then
    echo "===== SKIP FUSION seed=$SEED existing $JSON ====="
    return 0
  fi
  if [ ! -f "$ROT_OUT/transformer_20.pth" ] || [ ! -f "$ADA_OUT/transformer_20.pth" ]; then
    echo "===== SKIP FUSION seed=$SEED missing expert weights ====="
    return 0
  fi
  cd "$REPO"
  echo "===== FUSION seed=$SEED START $(date '+%F %T') ====="
  python scripts/eval_arf_mc_dual_expert.py \
    --mode rect \
    --repo-root "$REPO" \
    --manifest "$MANIFEST" \
    --splits normal \
    --pretrain "$PRETRAIN" \
    --base-framework rottrans \
    --base-config "$ROT_CONFIG" \
    --base-weight "$ROT_OUT/transformer_20.pth" \
    --base-opt MODEL.HF_BRANCH False \
    --base-opt MODEL.HF_MASK_BRANCH False \
    --aux-framework adafreq \
    --aux-config "$ADAFREQ_CONFIG" \
    --aux-weight "$ADA_OUT/transformer_20.pth" \
    --aux-opt MODEL.SIE_CAMERA False \
    --aux-opt MODEL.SIE_VIEW False \
    --batch-size 96 \
    --device-id 0 \
    --cache-dir "$FUSION_OUT/feature_cache" \
    --meta-cache-dir "$FUSION_OUT/meta_cache" \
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
    2>&1 | tee "$FUSION_OUT/arf_mc.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== FUSION seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO"
  WOGAN_FUSION_BASE_OUT="$BASE_OUT" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["WOGAN_FUSION_BASE_OUT"])
seeds = [1234, 2027, 3407]

train_rows = []
for seed in seeds:
    for method, prefix in [("RotTrans", "rottrans"), ("AdaFreq", "adafreq")]:
        out = base / f"{prefix}_seed{seed}"
        for path in sorted(out.glob(f"{prefix}_eval_e*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            epoch = int(path.stem.split("_e")[-1])
            metrics = payload["results"]["normal"]
            train_rows.append({
                "seed": seed,
                "strategy": method,
                "kind": "expert",
                "epoch": epoch,
                "mAP": metrics["mAP"] * 100,
                "rank1": metrics["rank1"] * 100,
                "mINP": metrics["mINP"] * 100,
                "num_query": metrics["num_query"],
                "num_gallery": metrics["num_gallery"],
                "source": str(path),
            })

fusion_rows = []
for seed in seeds:
    path = base / f"fusion_seed{seed}" / f"wogan_merged_restquery_seed{seed}_rottrans_adafreq_arf_mc.json"
    if not path.exists():
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload.get("rows", []):
        if row.get("split") != "normal":
            continue
        fusion_rows.append({
            "seed": seed,
            "strategy": row.get("strategy"),
            "kind": row.get("kind", ""),
            "epoch": 20,
            "mAP": float(row["mAP"]) * 100,
            "rank1": float(row["rank1"]) * 100,
            "mINP": float(row["mINP"]) * 100,
            "num_query": "",
            "num_gallery": "",
            "source": str(path),
            "alpha": row.get("alpha", ""),
            "alpha_mean": row.get("alpha_mean", ""),
            "alpha_std": row.get("alpha_std", ""),
            "meta_loss": row.get("meta_loss", ""),
        })

fields = ["seed", "strategy", "kind", "epoch", "mAP", "rank1", "mINP", "num_query", "num_gallery", "alpha", "alpha_mean", "alpha_std", "meta_loss", "source"]
all_rows = []
for row in train_rows:
    row = {**{"alpha": "", "alpha_mean": "", "alpha_std": "", "meta_loss": ""}, **row}
    all_rows.append(row)
all_rows.extend(fusion_rows)

with (base / "wogan_merged_restquery_fusion_multiseed_all_rows.tsv").open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in all_rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

best_rows = []
for seed in seeds:
    for method in ["RotTrans", "AdaFreq"]:
        candidates = [row for row in train_rows if row["seed"] == seed and row["strategy"] == method]
        if candidates:
            best_rows.append(max(candidates, key=lambda row: (row["mAP"], row["rank1"], row["mINP"])))
best_rows.extend(fusion_rows)

with (base / "wogan_merged_restquery_fusion_multiseed_seed_rows.tsv").open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in best_rows:
        row = {**{"alpha": "", "alpha_mean": "", "alpha_std": "", "meta_loss": ""}, **row}
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in best_rows:
    groups[(row["strategy"], row.get("kind", ""))].append(row)

summary_fields = ["strategy", "kind", "n", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
def mean(vals):
    return sum(vals) / len(vals)
def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

summary = []
for (strategy, kind), rows in sorted(groups.items()):
    maps = [float(row["mAP"]) for row in rows]
    r1s = [float(row["rank1"]) for row in rows]
    minps = [float(row["mINP"]) for row in rows]
    summary.append({
        "strategy": strategy,
        "kind": kind,
        "n": len(rows),
        "mAP_mean": mean(maps),
        "mAP_std": std(maps),
        "rank1_mean": mean(r1s),
        "rank1_std": std(r1s),
        "mINP_mean": mean(minps),
        "mINP_std": std(minps),
    })

with (base / "wogan_merged_restquery_fusion_multiseed_mean_std.tsv").open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for row in summary:
        f.write("\t".join(str(row[field]) for field in summary_fields) + "\n")

print("===== WOGAN RESTQUERY FUSION MULTISEED MEAN STD =====")
print((base / "wogan_merged_restquery_fusion_multiseed_mean_std.tsv").read_text(encoding="utf-8"))
PY
}

STATUS=0
echo "===== WOGAN RESTQUERY FUSION MULTISEED START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
echo "MANIFEST=$MANIFEST"
nvidia-smi || true

for SEED in "${SEEDS[@]}"; do
  if [ "$STATUS" -eq 0 ]; then train_rottrans_if_needed "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then eval_method_if_needed rottrans "$ROT_CONFIG" "$BASE_OUT/rottrans_seed${SEED}" rottrans MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False || STATUS=$?; fi
  write_summary || true

  if [ "$STATUS" -eq 0 ]; then train_adafreq_if_needed "$SEED" || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then eval_method_if_needed adafreq "$ADAFREQ_CONFIG" "$BASE_OUT/adafreq_seed${SEED}" adafreq MODEL.SIE_CAMERA False MODEL.SIE_VIEW False || STATUS=$?; fi
  write_summary || true

  if [ "$STATUS" -eq 0 ]; then run_fusion_if_needed "$SEED" || STATUS=$?; fi
  write_summary || true
done

write_summary || true
echo "===== WOGAN RESTQUERY FUSION MULTISEED END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

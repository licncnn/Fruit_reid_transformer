#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wogan_merged_restquery_fusion_multiseed_4090
OUT=$BASE_OUT/adafreq_seed1234_rerun1
FUSION_OUT=$BASE_OUT/fusion_seed1234_rerun1
MANIFEST=$REPO/data/wogan_merged_yolo_bbox_v1/splits/wogan_merged_yolo_bbox_v1_closed_3train_1gallery_restquery_seed42_linux_deranged.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
ROT_OUT=$BASE_OUT/rottrans_seed1234

mkdir -p "$OUT" "$FUSION_OUT"

common_data_opts=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.SPLIT_FILE "$MANIFEST"
  DATASETS.EVAL_SPLIT normal
)

echo "===== WOGAN AdaFreq seed=1234 rerun START $(date '+%F %T') ====="
echo "OUT=$OUT"
nvidia-smi || true

if [ ! -f "$OUT/transformer_20.pth" ]; then
  cd "$REPO/third_party/AdaFreq"
  python train.py \
    --config_file "$ADAFREQ_CONFIG" \
    "${common_data_opts[@]}" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    DATALOADER.SAMPLER softmax_triplet \
    SOLVER.SEED 1234 \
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
  STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN rerun END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
else
  echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
fi

cd "$REPO"
for E in 10 15 20; do
  JSON="$OUT/adafreq_eval_e${E}.json"
  if [ -f "$JSON" ]; then
    echo "===== SKIP EVAL existing $JSON ====="
    continue
  fi
  python scripts/eval_transformer_manifest.py \
    --framework adafreq \
    --repo-root "$REPO" \
    --config-file "$ADAFREQ_CONFIG" \
    --manifest "$MANIFEST" \
    --weight "$OUT/transformer_${E}.pth" \
    --pretrain "$PRETRAIN" \
    --batch-size 96 \
    --device-id 0 \
    --out "$JSON" \
    "${common_data_opts[@]}" \
    MODEL.SIE_CAMERA False \
    MODEL.SIE_VIEW False \
    2>&1 | tee "$OUT/adafreq_eval_e${E}.log"
  STATUS=${PIPESTATUS[0]}
  echo "===== EVAL rerun e${E} END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
done

if [ -f "$ROT_OUT/transformer_20.pth" ] && [ -f "$OUT/transformer_20.pth" ]; then
  JSON="$FUSION_OUT/wogan_merged_restquery_seed1234_rerun1_rottrans_adafreq_arf_mc.json"
  if [ ! -f "$JSON" ]; then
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
      --aux-weight "$OUT/transformer_20.pth" \
      --aux-opt MODEL.SIE_CAMERA False \
      --aux-opt MODEL.SIE_VIEW False \
      --batch-size 96 \
      --device-id 0 \
      --cache-dir "$FUSION_OUT/feature_cache" \
      --meta-cache-dir "$FUSION_OUT/meta_cache" \
      --meta-max-per-id 3 \
      --meta-seed 1234 \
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
    STATUS=${PIPESTATUS[0]}
    echo "===== FUSION rerun END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
  fi
fi

WOGAN_RERUN_OUT="$OUT" WOGAN_RERUN_FUSION="$FUSION_OUT" python - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["WOGAN_RERUN_OUT"])
fusion = Path(os.environ["WOGAN_RERUN_FUSION"])
rows = []
for path in sorted(out.glob("adafreq_eval_e*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    epoch = int(path.stem.split("_e")[-1])
    metrics = payload["results"]["normal"]
    rows.append(["AdaFreq rerun1", epoch, metrics["mAP"] * 100, metrics["rank1"] * 100, metrics["mINP"] * 100])
for path in sorted(fusion.glob("*arf_mc.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload.get("rows", []):
        if row.get("split") == "normal" and row.get("strategy") in {
            "base_alpha0.0",
            "aux_alpha1.0",
            "learnable_global_alpha",
            "learnable_query_alpha",
            "arf_mc_prior_sim",
            "arf_mc_prior_sim_nonneg",
        }:
            rows.append([row["strategy"], 20, row["mAP"] * 100, row["rank1"] * 100, row["mINP"] * 100])

summary = out.parent / "adafreq_seed1234_rerun1_summary.tsv"
with summary.open("w", encoding="utf-8") as handle:
    handle.write("strategy\tepoch\tmAP\trank1\tmINP\n")
    for row in rows:
        handle.write("\t".join(str(x) for x in row) + "\n")
print(summary.read_text(encoding="utf-8"))
PY

echo "===== WOGAN AdaFreq seed=1234 rerun END $(date '+%F %T') ====="

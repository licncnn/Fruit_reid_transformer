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
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wildlife_hfa_rw_variant_ablation_stage34_extended}
STAGE20_BASE=${STAGE20_BASE:-$REPO/outputs/RotTrans/wildlife_hf_reliability_5seed_stage20}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
DATASETS_STR=${DATASETS:-"SEAL ZEBRA GIRAFFE"}
SEED=${SEED:-2027}
MAX_EPOCHS=${MAX_EPOCHS:-20}
TRAIN_BATCH=${TRAIN_BATCH:-16}
EVAL_BATCH=${EVAL_BATCH:-32}

mkdir -p "$BASE_OUT"

manifest_for_dataset() {
  case "$1" in
    ZEBRA) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" ;;
    SEAL) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" ;;
    GIRAFFE) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" ;;
    WHALESHARK) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_whalesharkid_seed42_self_removal.json" ;;
    LEOPARD) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_leopardid2022_seed42_self_removal.json" ;;
    SEATURTLE) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_seaturtleid2022_seed42_self_removal.json" ;;
    HYENA) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_hyenaid2022_seed42_self_removal.json" ;;
    ATRW_KAGGLE) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_atrw_seed42_self_removal.json" ;;
    ATRW_OFFICIAL) echo "$REPO/data/adafreq_wildlife/manifests/stage21_atrw_official_train_metadata_test_self_removal.json" ;;
    IPANDA_KAGGLE) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_ipanda50_seed42_self_removal.json" ;;
    IPANDA_OFFICIAL) echo "$REPO/data/adafreq_wildlife/manifests/stage21_ipanda50_split0_self_removal.json" ;;
    SMALST) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_smalst_seed42_self_removal.json" ;;
    STRIPESPOTTER) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_stripespotter_seed42_self_removal.json" ;;
    COWS) echo "$REPO/data/adafreq_wildlife/manifests/kaggle_cows2021_seed42_self_removal.json" ;;
    *) echo "UNKNOWN_DATASET_$1" ;;
  esac
}

split_for_dataset() {
  case "$1" in
    ZEBRA) echo zebra ;;
    SEAL) echo seal ;;
    GIRAFFE) echo giraffe ;;
    WHALESHARK) echo whaleshark ;;
    LEOPARD) echo leopard_kaggle ;;
    SEATURTLE) echo seaturtle ;;
    HYENA) echo hyena ;;
    ATRW_KAGGLE) echo tiger ;;
    ATRW_OFFICIAL) echo atrw_official ;;
    IPANDA_KAGGLE) echo panda ;;
    IPANDA_OFFICIAL) echo ipanda50_split0 ;;
    SMALST) echo smalst ;;
    STRIPESPOTTER) echo stripe ;;
    COWS) echo cow ;;
    *) echo unknown ;;
  esac
}

common_train_opts() {
  local MANIFEST="$1"
  local SPLIT="$2"
  local RUN_SEED="$3"
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21,21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK False \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    MODEL.HF_IDENTITY_RELIABILITY_MODE off \
    MODEL.HF_RELIABILITY_PERSISTENCE_MODE off \
    SOLVER.SEED "$RUN_SEED" \
    SOLVER.MAX_EPOCHS "$MAX_EPOCHS" \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH "$TRAIN_BATCH" \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH "$EVAL_BATCH"
}

train_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_${MAX_EPOCHS}.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_${MAX_EPOCHS}.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans" || return 1
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_if_needed() {
  local MANIFEST="$1"
  local SPLIT="$2"
  local OUT="$3"
  cd "$REPO" || return 1
  for E in 10 15 "$MAX_EPOCHS"; do
    local JSON="$OUT/${SPLIT}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$HF_CONFIG" \
      --manifest "$MANIFEST" \
      --split "$SPLIT" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size "$EVAL_BATCH" \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then
      return "$STATUS"
    fi
  done
}

run_variant() {
  local DATASET="$1"
  local NAME="$2"
  local SPLIT="$3"
  local MANIFEST="$4"
  shift 4
  local OUT="$BASE_OUT/${DATASET}_${NAME}_seed${SEED}_e${MAX_EPOCHS}"
  echo "===== STAGE33 DATASET=$DATASET VARIANT=$NAME SEED=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_train_opts "$MANIFEST" "$SPLIT" "$SEED") \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    "$@" \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN DATASET=$DATASET VARIANT=$NAME END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then
    return "$STATUS"
  fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
  STATUS=$?
  echo "===== STAGE33 DATASET=$DATASET VARIANT=$NAME SEED=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

write_summary() {
  cd "$REPO" || return 1
  STAGE33_OUT="$BASE_OUT" STAGE20_OUT="$STAGE20_BASE" STAGE33_DATASETS="$DATASETS_STR" STAGE33_SEED="$SEED" STAGE33_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["STAGE33_OUT"])
stage20 = Path(os.environ["STAGE20_OUT"])
datasets = [x for x in os.environ.get("STAGE33_DATASETS", "").split() if x]
seed = int(os.environ["STAGE33_SEED"])
max_epoch = int(os.environ["STAGE33_EPOCH"])
split_by_dataset = {
    "ZEBRA": "zebra",
    "SEAL": "seal",
    "GIRAFFE": "giraffe",
    "WHALESHARK": "whaleshark",
    "LEOPARD": "leopard_kaggle",
    "SEATURTLE": "seaturtle",
    "HYENA": "hyena",
    "ATRW_KAGGLE": "tiger",
    "ATRW_OFFICIAL": "atrw_official",
    "IPANDA_KAGGLE": "panda",
    "IPANDA_OFFICIAL": "ipanda50_split0",
    "SMALST": "smalst",
    "STRIPESPOTTER": "stripe",
    "COWS": "cow",
}

variants = [
    ("HFA-NoRW baseline", "baseline_hfa_no_rw", None),
    ("HFA-RW baseline", "baseline_hfa_rw", None),
    ("mask_ratio=0.25", "mask_ratio_025", base),
    ("mask_ratio=0.75", "mask_ratio_075", base),
    ("min_scale=0.00", "min_scale_000", base),
    ("min_scale=0.50", "min_scale_050", base),
    ("multiscale connectivity", "multiscale_connectivity", base),
    ("shape reliability", "shape_reliability", base),
    ("persistence residual", "persistence_residual", base),
]

def candidate_paths(dataset, key):
    split = split_by_dataset[dataset]
    if key == "baseline_hfa_no_rw":
        local_root = base / f"{dataset}_baseline_hfa_no_rw_seed{seed}_e{max_epoch}"
        root = stage20 / f"{dataset}_S1_hf_no_region_seed{seed}_freq_r050_rrc00_validFalse_b16_lr2e3_e20"
        return (
            [local_root / f"{split}_self_eval_e{e}.json" for e in (10, 15, max_epoch)]
            + [root / f"{split}_self_eval_e{e}.json" for e in (10, 15, 20)]
        )
    if key == "baseline_hfa_rw":
        local_root = base / f"{dataset}_baseline_hfa_rw_seed{seed}_e{max_epoch}"
        root = stage20 / f"{dataset}_A1_hf_reliability_only_seed{seed}_freq_r050_rrc00_validFalse_hfrelTrue_b16_lr2e3_e20"
        return (
            [local_root / f"{split}_self_eval_e{e}.json" for e in (10, 15, max_epoch)]
            + [root / f"{split}_self_eval_e{e}.json" for e in (10, 15, 20)]
        )
    root = base / f"{dataset}_{key}_seed{seed}_e{max_epoch}"
    return [root / f"{split}_self_eval_e{e}.json" for e in (10, 15, max_epoch)]

def best_metric(dataset, key):
    rows = []
    for path in candidate_paths(dataset, key):
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        epoch = path.stem.rsplit("e", 1)[-1]
        rows.append({
            "epoch": epoch,
            "mAP": float(metrics["mAP"]) * 100.0,
            "rank1": float(metrics["rank1"]) * 100.0,
            "mINP": float(metrics["mINP"]) * 100.0,
            "json": str(path),
        })
    if not rows:
        return None
    return max(rows, key=lambda r: (r["mAP"], r["mINP"], r["rank1"]))

rows = []
for dataset in datasets:
    for label, key, _ in variants:
        row = {"dataset": dataset, "method": label, "key": key, "seed": seed}
        best = best_metric(dataset, key)
        if best:
            row.update(best)
        else:
            row["missing"] = " | ".join(str(p) for p in candidate_paths(dataset, key))
        rows.append(row)

fields = ["dataset", "method", "key", "seed", "epoch", "mAP", "rank1", "mINP", "json", "missing"]
out_path = base / "wildlife_stage33_variant_rows.tsv"
with out_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")
print(out_path.read_text(encoding="utf-8"))
PY
}

echo "===== WILDLIFE HFA-RW VARIANT ABLATION STAGE33 START $(date '+%F %T') ====="
write_summary || true
for DATASET in $DATASETS_STR; do
  SPLIT=$(split_for_dataset "$DATASET")
  MANIFEST=$(manifest_for_dataset "$DATASET")
  if [ ! -f "$MANIFEST" ]; then
    echo "Missing manifest for $DATASET: $MANIFEST" >&2
    exit 1
  fi

  run_variant "$DATASET" baseline_hfa_no_rw "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_WEIGHTING False \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" baseline_hfa_rw "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" mask_ratio_025 "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.25 || exit 1
  write_summary || true

  run_variant "$DATASET" mask_ratio_075 "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.75 || exit 1
  write_summary || true

  run_variant "$DATASET" min_scale_000 "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.00 \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" min_scale_050 "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.50 \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" multiscale_connectivity "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE multiscale_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_RELIABILITY_MULTISCALE_GRIDS "[7, 14, 21]" \
    MODEL.HF_RELIABILITY_MULTISCALE_WEIGHTS "[0.5, 0.3, 0.2]" \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" shape_reliability "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE shape_reliability \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.50 || exit 1
  write_summary || true

  run_variant "$DATASET" persistence_residual "$SPLIT" "$MANIFEST" \
    MODEL.HF_RELIABILITY_SCORE_MODE sqrt_area_x_connectivity \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_RELIABILITY_PERSISTENCE_MODE residual \
    MODEL.HF_RELIABILITY_PERSISTENCE_GAMMA 0.10 \
    MODEL.HF_RELIABILITY_PERSISTENCE_AUG noise_flip || exit 1
  write_summary || true
done

write_summary || true
echo "===== WILDLIFE HFA-RW VARIANT ABLATION STAGE33 END $(date '+%F %T') ====="

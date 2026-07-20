#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1

if [ -f /root/fruit_reid_venv_cloud/bin/activate ]; then
  source /root/fruit_reid_venv_cloud/bin/activate
elif [ -f /home/$USER/fruit_reid_venv_cloud/bin/activate ]; then
  source /home/$USER/fruit_reid_venv_cloud/bin/activate
fi

REPO=${REPO:-/root/Fruit_reid_transformer}
BASE_OUT=${BASE_OUT:-$REPO/outputs/RotTrans/wogan_stage36_gallery_sweep_cross_eval}
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
IMAGE_ROOT=$REPO/data/wogan_merged_yolo_bbox_v1/images
SPLIT_DIR=$REPO/data/wogan_merged_yolo_bbox_v1/splits
REF_TEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json
SELF_TEST=$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_linux.json
SEEDS_STR=${SEEDS:-"1234 2027 777"}
EVAL_BATCH=${EVAL_BATCH:-128}
MAX_EPOCHS=${MAX_EPOCHS:-20}

CKPT_BASE_HFA=${CKPT_BASE_HFA:-$REPO/outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_2gallery}
CKPT_BASE_STAGE35=${CKPT_BASE_STAGE35:-$REPO/outputs/RotTrans/wogan_sam_centerfix_stage35_2gallery_all}

mkdir -p "$BASE_OUT" "$SPLIT_DIR"

build_sweep_manifests() {
  cd "$REPO" || return 1
  for spec in "G2 2 no" "G4 4 no" "G8 8 no" "Gall 0 yes"; do
    set -- $spec
    local LABEL="$1"
    local SHOTS="$2"
    local ALL="$3"
    local OUT="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_${LABEL}_seed42_test_linux.json"
    if [ "$ALL" = "yes" ]; then
      python scripts/build_wogan_gallery_sweep_manifest.py \
        --root "$IMAGE_ROOT" \
        --reference-manifest "$REF_TEST" \
        --out "$OUT" \
        --remote-root "$IMAGE_ROOT" \
        --seed 42 \
        --query-shots 1 \
        --gallery-shots 1 \
        --all-gallery \
        --label "$LABEL"
    else
      python scripts/build_wogan_gallery_sweep_manifest.py \
        --root "$IMAGE_ROOT" \
        --reference-manifest "$REF_TEST" \
        --out "$OUT" \
        --remote-root "$IMAGE_ROOT" \
        --seed 42 \
        --query-shots 1 \
        --gallery-shots "$SHOTS" \
        --label "$LABEL"
    fi
  done
}

eval_normal_if_needed() {
  local METHOD="$1"
  local KEY="$2"
  local SEED="$3"
  local LABEL="$4"
  local MANIFEST="$5"
  local WEIGHT="$6"
  local OUT_JSON="$BASE_OUT/${KEY}__seed${SEED}_${LABEL}_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP EVAL $METHOD seed=$SEED label=$LABEL existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT =====" >&2
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== EVAL STAGE36 $METHOD seed=$SEED label=$LABEL START $(date '+%F %T') ====="
  python scripts/eval_transformer_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$MANIFEST" \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
}

eval_self_if_needed() {
  local METHOD="$1"
  local KEY="$2"
  local SEED="$3"
  local WEIGHT="$4"
  local OUT_JSON="$BASE_OUT/${KEY}__seed${SEED}_selfremoval_e${MAX_EPOCHS}.json"
  if [ -f "$OUT_JSON" ]; then
    echo "===== SKIP SELF EVAL $METHOD seed=$SEED existing ====="
    return 0
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "===== MISSING WEIGHT $WEIGHT =====" >&2
    return 2
  fi
  cd "$REPO" || return 1
  echo "===== SELF EVAL STAGE36 $METHOD seed=$SEED START $(date '+%F %T') ====="
  python scripts/eval_transformer_self_removal_manifest.py \
    --framework rottrans \
    --repo-root "$REPO" \
    --config-file "$HF_CONFIG" \
    --manifest "$SELF_TEST" \
    --split normal \
    --weight "$WEIGHT" \
    --pretrain "$PRETRAIN" \
    --batch-size "$EVAL_BATCH" \
    --device-id 0 \
    --out "$OUT_JSON" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$SELF_TEST" \
    DATASETS.EVAL_SPLIT normal \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH False \
    MODEL.HF_MASK_BRANCH False \
    2>&1 | tee -a "${OUT_JSON%.json}.log"
}

weight_for() {
  local KEY="$1"
  local SEED="$2"
  case "$KEY" in
    hfa_no_rw) echo "$CKPT_BASE_HFA/hfa_no_rw_seed${SEED}/transformer_${MAX_EPOCHS}.pth" ;;
    hfa_rw) echo "$CKPT_BASE_HFA/hfa_rw_old_seed${SEED}/transformer_${MAX_EPOCHS}.pth" ;;
    sam_old_reliability) echo "$CKPT_BASE_STAGE35/sam_old_reliability_seed${SEED}/transformer_${MAX_EPOCHS}.pth" ;;
    ra_v1_outside_penalty) echo "$CKPT_BASE_STAGE35/ra_v1_outside_penalty_seed${SEED}/transformer_${MAX_EPOCHS}.pth" ;;
    *) return 1 ;;
  esac
}

write_summary() {
  cd "$REPO" || return 1
  SUMMARY_BASE="$BASE_OUT" SUMMARY_SEEDS="$SEEDS_STR" SUMMARY_EPOCH="$MAX_EPOCHS" python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

base = Path(os.environ["SUMMARY_BASE"])
seeds = [s for s in os.environ["SUMMARY_SEEDS"].split() if s.strip()]
epoch = os.environ["SUMMARY_EPOCH"]
methods = [
    ("HFA-NoRW", "hfa_no_rw"),
    ("HFA-RW", "hfa_rw"),
    ("SAM + old reliability", "sam_old_reliability"),
    ("RA-v1 outside penalty", "ra_v1_outside_penalty"),
]
labels = ["G2", "G4", "G8", "Gall", "selfremoval"]
rows = []
for method, key in methods:
    for seed in seeds:
        for label in labels:
            path = base / f"{key}__seed{seed}_{label}_e{epoch}.json"
            row = {"method": method, "key": key, "seed": seed, "gallery": label, "source": str(path)}
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                metrics = payload.get("results", {}).get("normal") or payload.get("metrics", {})
                row.update({
                    "mAP": float(metrics["mAP"]) * 100.0,
                    "rank1": float(metrics["rank1"]) * 100.0,
                    "mINP": float(metrics["mINP"]) * 100.0,
                    "rank5": float(metrics.get("rank5", 0.0)) * 100.0,
                    "rank10": float(metrics.get("rank10", 0.0)) * 100.0,
                })
            else:
                row["missing"] = str(path)
            rows.append(row)

fields = ["gallery", "method", "key", "seed", "mAP", "rank1", "mINP", "rank5", "rank10", "source", "missing"]
seed_path = base / "wogan_stage36_gallery_sweep_seed_rows.tsv"
with seed_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for row in rows:
        f.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")

groups = defaultdict(list)
for row in rows:
    if "mAP" in row:
        groups[(row["gallery"], row["method"], row["key"])].append(row)

def mean(values):
    values = list(values)
    return sum(values) / len(values)

def std(values):
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5

summary_fields = ["gallery", "method", "key", "n", "seeds", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"]
summary_path = base / "wogan_stage36_gallery_sweep_mean_std.tsv"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("\t".join(summary_fields) + "\n")
    for label in labels:
        for method, key in methods:
            items = groups.get((label, method, key), [])
            if not items:
                continue
            out = {
                "gallery": label,
                "method": method,
                "key": key,
                "n": len(items),
                "seeds": ",".join(str(item["seed"]) for item in items),
                "mAP_mean": mean(item["mAP"] for item in items),
                "mAP_std": std(item["mAP"] for item in items),
                "rank1_mean": mean(item["rank1"] for item in items),
                "rank1_std": std(item["rank1"] for item in items),
                "mINP_mean": mean(item["mINP"] for item in items),
                "mINP_std": std(item["mINP"] for item in items),
            }
            f.write("\t".join(str(out.get(field, "")) for field in summary_fields) + "\n")

print(seed_path.read_text(encoding="utf-8"))
print(summary_path.read_text(encoding="utf-8"))
PY
}

echo "===== WOGAN STAGE36 GALLERY SWEEP CROSS-EVAL START $(date '+%F %T') ====="
build_sweep_manifests || exit 1
write_summary || true

for SEED in $SEEDS_STR; do
  for item in "HFA-NoRW hfa_no_rw" "HFA-RW hfa_rw" "SAM-old sam_old_reliability" "RA-v1 ra_v1_outside_penalty"; do
    set -- $item
    METHOD="$1"
    KEY="$2"
    WEIGHT=$(weight_for "$KEY" "$SEED") || exit 1
    for LABEL in G2 G4 G8 Gall; do
      MANIFEST="$SPLIT_DIR/wogan_merged_yolo_bbox_v1_open_set_gallery_sweep_${LABEL}_seed42_test_linux.json"
      eval_normal_if_needed "$METHOD" "$KEY" "$SEED" "$LABEL" "$MANIFEST" "$WEIGHT" || exit 1
    done
    eval_self_if_needed "$METHOD" "$KEY" "$SEED" "$WEIGHT" || exit 1
    write_summary || true
  done
done

write_summary || true
echo "===== WOGAN STAGE36 GALLERY SWEEP CROSS-EVAL END $(date '+%F %T') ====="

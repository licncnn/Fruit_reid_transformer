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
OUT_ROOT=${OUT_ROOT:-$REPO/outputs/analysis/spatial_color_stage65_4090}
SEEDS_STR=${SEEDS:-"2027"}
MAX_EPOCHS=${MAX_EPOCHS:-20}
EVAL_BATCH=${EVAL_BATCH:-96}
DEVICE_ID=${DEVICE_ID:-0}
RUN_CORN=${RUN_CORN:-1}
RUN_WOGAN=${RUN_WOGAN:-1}
SCHEMES=${SCHEMES:-"spatial_hist,patch_map,patch_color"}
GRID_SHAPES=${GRID_SHAPES:-"1x3,2x3,3x3,4x4"}
PATCH_GRIDS=${PATCH_GRIDS:-"14,16"}
ALIGNED_STRIPES=${ALIGNED_STRIPES:-"3,5"}
ALIGNED_GRIDS=${ALIGNED_GRIDS:-"2x3"}
ALPHAS=${ALPHAS:-"0,0.005,0.01,0.02,0.05,0.10,0.20,0.30,0.50"}
CANDIDATE_TOPKS=${CANDIDATE_TOPKS:-"0,10,20,40"}
QUERY_GATES=${QUERY_GATES:-"all,20,40,60"}

PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml

CORN_DATASET=$REPO/data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960
CORN_MANIFEST=$CORN_DATASET/splits_stage55/corn_yoloseg_visible_open_set_63train_14val_14test_selfremoval_seed42_test_linux.json
CORN_MASK=$CORN_DATASET/masks/corn_visible
CORN_WEIGHT_ROOT=${CORN_WEIGHT_ROOT:-$REPO/outputs/RotTrans/corn_yoloseg_selfremoval_stage55_4090}

WOGAN_MANIFEST=${WOGAN_MANIFEST:-$REPO/data/wogan_merged_yolo_bbox_v1/splits_sam_white_stage52/foreground-white/wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_selfremoval_seed42_test_sam_foreground-white.json}
WOGAN_MASK=${WOGAN_MASK:-$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b_centerfix}
if [ ! -d "$WOGAN_MASK" ]; then
  WOGAN_MASK=$REPO/data/wogan_merged_yolo_bbox_v1/object_masks_sam_vit_b
fi
WOGAN_WEIGHT_ROOT=${WOGAN_WEIGHT_ROOT:-$REPO/outputs/RotTrans/wogan_samwhite_color_spatial_stage61_4090/foreground-white}
WOGAN_WEIGHT_FALLBACK=${WOGAN_WEIGHT_FALLBACK:-$REPO/outputs/RotTrans/wogan_pigment_stem_selfremoval_stage45_4090_pigment}

SCRIPT_ARGS=(
  --framework rottrans
  --repo-root "$REPO"
  --config-file "$HF_CONFIG"
  --split normal
  --pretrain "$PRETRAIN"
  --batch-size "$EVAL_BATCH"
  --device-id "$DEVICE_ID"
  --image-size 224
  --kernel 33
  --hist-bins 8
  --grid-shapes "$GRID_SHAPES"
  --patch-grids "$PATCH_GRIDS"
  --aligned-stripes "$ALIGNED_STRIPES"
  --aligned-grids "$ALIGNED_GRIDS"
  --schemes "$SCHEMES"
  --alphas "$ALPHAS"
  --candidate-topks "$CANDIDATE_TOPKS"
  --query-gate-percentiles "$QUERY_GATES"
  --save-matrices
)

CFG_OPTS=(
  DATASETS.NAMES apple_manifest_reid
  DATASETS.ROOT_DIR "$REPO/data"
  DATASETS.EVAL_SPLIT normal
  MODEL.DEVICE_ID "'$DEVICE_ID'"
  MODEL.HF_BRANCH False
  MODEL.HF_MASK_BRANCH False
)

run_one() {
  local DATASET="$1"
  local SEED="$2"
  local MANIFEST="$3"
  local MASK_ROOT="$4"
  local WEIGHT="$5"
  local OUT_DIR="$6"

  mkdir -p "$OUT_DIR"
  echo "===== STAGE65 $DATASET seed=$SEED START $(date '+%F %T') ====="
  echo "manifest=$MANIFEST"
  echo "mask_root=$MASK_ROOT"
  echo "weight=$WEIGHT"
  if [ ! -f "$MANIFEST" ]; then
    echo "missing manifest: $MANIFEST"
    return 2
  fi
  if [ ! -f "$WEIGHT" ]; then
    echo "missing weight: $WEIGHT"
    return 2
  fi
  cd "$REPO" || return 1
  python scripts/posthoc_spatial_color_self_removal.py \
    "${SCRIPT_ARGS[@]}" \
    --manifest "$MANIFEST" \
    --mask-root "$MASK_ROOT" \
    --weight "$WEIGHT" \
    --out-dir "$OUT_DIR" \
    "${CFG_OPTS[@]}" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    2>&1 | tee "$OUT_DIR/run_console.log"
  local STATUS=${PIPESTATUS[0]}
  echo "===== STAGE65 $DATASET seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

summarize() {
  STAGE65_OUT="$OUT_ROOT" python - <<'PY'
import csv
import json
import os
from pathlib import Path

base = Path(os.environ["STAGE65_OUT"])
rows = []
for report in sorted(base.glob("*/*/spatial_color_fusion_report.json")):
    data = json.loads(report.read_text(encoding="utf-8"))
    rel = report.relative_to(base)
    dataset = rel.parts[0]
    seed = rel.parts[1].replace("seed", "")
    hfa = data["hfa_metrics"]
    for label, row in [("HFA baseline", {
        "mAP": hfa["mAP"] * 100.0,
        "rank1": hfa["rank1"] * 100.0,
        "mINP": hfa["mINP"] * 100.0,
        "variant": "",
        "alpha": 0.0,
        "candidate_topk": "",
    }), ("best mAP", data["best_mAP"]), ("best mINP", data["best_mINP"])]:
        rows.append({
            "dataset": dataset,
            "seed": seed,
            "selection": label,
            "method": row.get("method", ""),
            "scheme": row.get("scheme", ""),
            "variant": row.get("variant", ""),
            "query_gate": row.get("query_gate", ""),
            "candidate_topk": row.get("candidate_topk", ""),
            "alpha": row.get("alpha", ""),
            "mAP": f"{float(row['mAP']):.4f}",
            "rank1": f"{float(row['rank1']):.4f}",
            "mINP": f"{float(row['mINP']):.4f}",
            "source": str(report),
        })
out = base / "stage65_spatial_color_overview.tsv"
out.parent.mkdir(parents=True, exist_ok=True)
fields = ["dataset", "seed", "selection", "method", "scheme", "variant", "query_gate", "candidate_topk", "alpha", "mAP", "rank1", "mINP", "source"]
with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, delimiter="\t", fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(out)
PY
}

echo "===== SPATIAL COLOR STAGE65 START $(date '+%F %T') ====="
echo "repo=$REPO out=$OUT_ROOT seeds=$SEEDS_STR"

STATUS=0
for SEED in $SEEDS_STR; do
  if [ "$RUN_CORN" = "1" ]; then
    CORN_WEIGHT=$CORN_WEIGHT_ROOT/hfa_rw_seed${SEED}/transformer_${MAX_EPOCHS}.pth
    run_one corn_yoloseg "seed${SEED}" "$CORN_MANIFEST" "$CORN_MASK" "$CORN_WEIGHT" "$OUT_ROOT/corn_yoloseg/seed${SEED}" || STATUS=$?
  fi

  if [ "$RUN_WOGAN" = "1" ]; then
    WOGAN_WEIGHT=$WOGAN_WEIGHT_ROOT/hfa_rw_seed${SEED}/transformer_${MAX_EPOCHS}.pth
    if [ ! -f "$WOGAN_WEIGHT" ]; then
      WOGAN_WEIGHT=$WOGAN_WEIGHT_FALLBACK/hfa_rw_seed${SEED}/transformer_${MAX_EPOCHS}.pth
    fi
    run_one wogan_samwhite "seed${SEED}" "$WOGAN_MANIFEST" "$WOGAN_MASK" "$WOGAN_WEIGHT" "$OUT_ROOT/wogan_samwhite/seed${SEED}" || STATUS=$?
  fi
done

summarize || STATUS=$?
echo "===== SPATIAL COLOR STAGE65 OVERVIEW ====="
if [ -f "$OUT_ROOT/stage65_spatial_color_overview.tsv" ]; then
  cat "$OUT_ROOT/stage65_spatial_color_overview.tsv"
fi
echo "===== SPATIAL COLOR STAGE65 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

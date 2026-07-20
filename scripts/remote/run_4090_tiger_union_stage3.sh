#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/tiger_union_stage3_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
mkdir -p "$BASE_OUT"

echo "===== Tiger union stage3 START $(date '+%F %T') ====="
echo "REPO=$REPO"
echo "CONFIG=$CONFIG"
echo "MANIFEST=$MANIFEST"
echo "SETTINGS: r0.50+a0.10 r0.50+a0.15 r0.25+a0.10"

run_union() {
  local RATIO="$1"
  local ATTN_RATIO="$2"
  local RTAG="r${RATIO/./}"
  local ATAG="a${ATTN_RATIO/./}"
  local OUT="$BASE_OUT/tiger_union_hf_${RTAG}_${ATAG}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN tiger union ratio=$RATIO attention_keep=$ATTN_RATIO START $(date '+%F %T') ====="
  cd "$REPO/third_party/RotTrans"
  python train.py \
    --config_file "$CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT tiger \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH True \
    MODEL.HF_MASK_STRATEGY union \
    MODEL.HF_MASK_RATIO "$RATIO" \
    MODEL.HF_ATTENTION_KEEP_RATIO "$ATTN_RATIO" \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT" \
    2>&1 | tee -a "$OUT/run_console.log"
  local TRAIN_STATUS=${PIPESTATUS[0]}
  echo "===== TRAIN tiger union ratio=$RATIO attention_keep=$ATTN_RATIO END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi

  cd "$REPO"
  for E in 10 15 20; do
    echo "===== SELF-EVAL tiger union ratio=$RATIO attention_keep=$ATTN_RATIO epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split tiger \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$OUT/tiger_self_eval_e${E}.json" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    echo "===== SELF-EVAL tiger union ratio=$RATIO attention_keep=$ATTN_RATIO epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

STATUS=0
run_union 0.50 0.10 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_union 0.50 0.15 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_union 0.25 0.10 || STATUS=$?; fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/tiger_union_stage3_4090')
rows = []
settings = [('0.50', '0.10'), ('0.50', '0.15'), ('0.25', '0.10')]
for ratio, attn in settings:
    rtag = 'r' + ratio.replace('.', '')
    atag = 'a' + attn.replace('.', '')
    out = base / f'tiger_union_hf_{rtag}_{atag}_b16_lr2e3_e20'
    for epoch in [10, 15, 20]:
        path = out / f'tiger_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'ATRW',
            'split': 'tiger',
            'strategy': 'union',
            'ratio': ratio,
            'attention_keep_ratio': attn,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== TIGER STAGE3 SUMMARY =====')
print('strategy\tratio\tattention_keep\tepoch\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['strategy']}\t{row['ratio']}\t{row['attention_keep_ratio']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY

echo "===== Tiger union stage3 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

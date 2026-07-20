#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/tiger_loss_weight_stage4_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
RATIO=0.50
GAMMA=0.3
mkdir -p "$BASE_OUT"

echo "===== Tiger loss-weight stage4 START $(date '+%F %T') ====="
echo "REPO=$REPO"
echo "CONFIG=$CONFIG"
echo "MANIFEST=$MANIFEST"
echo "RATIO=$RATIO"
echo "STRATEGY=soft_attention"
echo "GAMMA=$GAMMA"
echo "SETTINGS: id0.1_tri0_con0.05 id0.2_tri0_con0.05 id0.2_tri0.1_con0.05 id0.2_tri0_con0.1"

run_weights() {
  local ID_WEIGHT="$1"
  local TRI_WEIGHT="$2"
  local CON_WEIGHT="$3"
  local TAG="id${ID_WEIGHT/./}_tri${TRI_WEIGHT/./}_con${CON_WEIGHT/./}"
  local OUT="$BASE_OUT/tiger_soft_hf_r050_g03_${TAG}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN tiger soft_attention loss_weight gamma=$GAMMA id=$ID_WEIGHT triplet=$TRI_WEIGHT consistency=$CON_WEIGHT START $(date '+%F %T') ====="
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
    MODEL.HF_MASK_STRATEGY soft_attention \
    MODEL.HF_MASK_RATIO "$RATIO" \
    MODEL.HF_ATTENTION_GAMMA "$GAMMA" \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT "$ID_WEIGHT" \
    MODEL.HF_TRIPLET_WEIGHT "$TRI_WEIGHT" \
    MODEL.HF_EXTRA_WEIGHT "$ID_WEIGHT" \
    MODEL.HF_CONSISTENCY_WEIGHT "$CON_WEIGHT" \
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
  echo "===== TRAIN tiger soft_attention loss_weight gamma=$GAMMA id=$ID_WEIGHT triplet=$TRI_WEIGHT consistency=$CON_WEIGHT END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi

  cd "$REPO"
  for E in 10 15 20; do
    echo "===== SELF-EVAL tiger soft_attention loss_weight gamma=$GAMMA id=$ID_WEIGHT triplet=$TRI_WEIGHT consistency=$CON_WEIGHT epoch=$E START $(date '+%F %T') ====="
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
    echo "===== SELF-EVAL tiger soft_attention loss_weight gamma=$GAMMA id=$ID_WEIGHT triplet=$TRI_WEIGHT consistency=$CON_WEIGHT epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

STATUS=0
run_weights 0.1 0.0 0.05 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_weights 0.2 0.0 0.05 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_weights 0.2 0.1 0.05 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_weights 0.2 0.0 0.1 || STATUS=$?; fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/tiger_loss_weight_stage4_4090')
settings = [
    ('0.1', '0.0', '0.05'),
    ('0.2', '0.0', '0.05'),
    ('0.2', '0.1', '0.05'),
    ('0.2', '0.0', '0.1'),
]
rows = []
for id_weight, tri_weight, con_weight in settings:
    tag = f"id{id_weight.replace('.', '')}_tri{tri_weight.replace('.', '')}_con{con_weight.replace('.', '')}"
    out = base / f'tiger_soft_hf_r050_g03_{tag}_b16_lr2e3_e20'
    for epoch in [10, 15, 20]:
        path = out / f'tiger_self_eval_e{epoch}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'ATRW',
            'split': 'tiger',
            'strategy': 'soft_attention',
            'ratio': '0.50',
            'gamma': '0.3',
            'hf_id_weight': id_weight,
            'hf_triplet_weight': tri_weight,
            'hf_extra_weight': id_weight,
            'hf_consistency_weight': con_weight,
            'epoch': epoch,
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== TIGER STAGE4 SUMMARY =====')
print('strategy\tgamma\tid\ttriplet\tconsistency\tepoch\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['strategy']}\t{row['gamma']}\t{row['hf_id_weight']}\t{row['hf_triplet_weight']}\t{row['hf_consistency_weight']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY

echo "===== Tiger loss-weight stage4 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

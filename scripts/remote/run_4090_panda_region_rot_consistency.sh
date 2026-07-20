#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/panda_region_rot_consistency_4090
MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
RATIO=0.50
ID_WEIGHT=0.05
TRI_WEIGHT=0.05
EXTRA_WEIGHT=0.05
CON_WEIGHT=0.03
mkdir -p "$BASE_OUT"

echo "===== Panda region-rotation consistency START $(date '+%F %T') ====="
echo "MANIFEST=$MANIFEST"
echo "STRATEGY=frequency RATIO=$RATIO"
echo "ID=$ID_WEIGHT TRI=$TRI_WEIGHT EXTRA=$EXTRA_WEIGHT BASE_CON=$CON_WEIGHT"

run_region_weight() {
  local REGION_WEIGHT="$1"
  local TAG="rrc${REGION_WEIGHT/./}"
  local OUT="$BASE_OUT/panda_freq_hf_r050_id005_tri005_extra005_con003_${TAG}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN Panda region_rot=$REGION_WEIGHT START $(date '+%F %T') ====="
  cd "$REPO/third_party/RotTrans"
  python train.py \
    --config_file "$CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT panda \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO "$RATIO" \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT "$ID_WEIGHT" \
    MODEL.HF_TRIPLET_WEIGHT "$TRI_WEIGHT" \
    MODEL.HF_EXTRA_WEIGHT "$EXTRA_WEIGHT" \
    MODEL.HF_CONSISTENCY_WEIGHT "$CON_WEIGHT" \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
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
  echo "===== TRAIN Panda region_rot=$REGION_WEIGHT END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi

  cd "$REPO"
  for E in 10 15 20; do
    echo "===== SELF-EVAL Panda region_rot=$REGION_WEIGHT epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split panda \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$OUT/panda_id70_self_eval_e${E}.json" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    echo "===== SELF-EVAL Panda region_rot=$REGION_WEIGHT epoch=$E END status=$EVAL_STATUS $(date '+%F %T') ====="
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

STATUS=0
run_region_weight 0.0 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_region_weight 0.05 || STATUS=$?; fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/panda_region_rot_consistency_4090')
rows = []
for out in sorted(base.glob('panda_freq_hf_r050_id005_tri005_extra005_con003_rrc*_b16_lr2e3_e20')):
    name = out.name
    if '_rrc005_' in name:
        region_weight = '0.05'
    elif '_rrc00_' in name:
        region_weight = '0.0'
    else:
        region_weight = 'unknown'
    for path in sorted(out.glob('panda_id70_self_eval_e*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        m = data['metrics']
        rows.append({
            'dataset': 'IPanda50',
            'split': 'panda',
            'strategy': 'frequency',
            'ratio': '0.50',
            'hf_id_weight': '0.05',
            'hf_triplet_weight': '0.05',
            'hf_extra_weight': '0.05',
            'hf_consistency_weight': '0.03',
            'hf_region_rot_consistency_weight': region_weight,
            'epoch': int(path.stem.split('_e')[-1]),
            'mAP': m['mAP'],
            'rank1': m['rank1'],
            'mINP': m['mINP'],
            'json': str(path),
        })
rows.sort(key=lambda r: (float(r['hf_region_rot_consistency_weight']), r['epoch']))
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== PANDA REGION-ROT SUMMARY =====')
print('region_rot\tepoch\tmAP\tRank-1\tmINP')
for row in rows:
    print(f"{row['hf_region_rot_consistency_weight']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY

echo "===== Panda region-rotation consistency END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

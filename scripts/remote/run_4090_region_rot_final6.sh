#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/final_region_rot_valid_adaptive_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
PANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json
TIGER_MANIFEST=$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json

mkdir -p "$BASE_OUT"

train_if_needed() {
  local OUT="$1"
  shift
  if [ -f "$OUT/transformer_20.pth" ]; then
    echo "===== SKIP TRAIN existing $OUT/transformer_20.pth ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_self_if_needed() {
  local SPLIT="$1"
  local MANIFEST="$2"
  local OUT="$3"
  local PREFIX="$4"
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework rottrans \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split "$SPLIT" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local EVAL_STATUS=${PIPESTATUS[0]}
    if [ "$EVAL_STATUS" -ne 0 ]; then
      return "$EVAL_STATUS"
    fi
  done
}

run_panda() {
  local EXP_ID="$1"
  local REGION_WEIGHT="$2"
  local VALID_MASK="$3"
  local ADAPTIVE="$4"
  local OUT="$BASE_OUT/${EXP_ID}_panda_freq_r050_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_adapt${ADAPTIVE}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $EXP_ID Panda rrc=$REGION_WEIGHT valid=$VALID_MASK adaptive=$ADAPTIVE START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$PANDA_MANIFEST" \
    DATASETS.EVAL_SPLIT panda \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK "$VALID_MASK" \
    MODEL.HF_REGION_ROT_ADAPTIVE "$ADAPTIVE" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local TRAIN_STATUS=$?
  echo "===== TRAIN $EXP_ID Panda END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi
  eval_self_if_needed panda "$PANDA_MANIFEST" "$OUT" panda_id70
}

run_tiger() {
  local EXP_ID="$1"
  local REGION_WEIGHT="$2"
  local VALID_MASK="$3"
  local ADAPTIVE="$4"
  local OUT="$BASE_OUT/${EXP_ID}_tiger_soft_r050_g03_rrc${REGION_WEIGHT/./}_valid${VALID_MASK}_adapt${ADAPTIVE}_b16_lr2e3_e20"
  mkdir -p "$OUT"
  echo "===== TRAIN $EXP_ID Tiger rrc=$REGION_WEIGHT valid=$VALID_MASK adaptive=$ADAPTIVE START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$CONFIG" \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$TIGER_MANIFEST" \
    DATASETS.EVAL_SPLIT tiger \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH True \
    MODEL.HF_MASK_STRATEGY soft_attention \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_ATTENTION_GAMMA 0.3 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.2 \
    MODEL.HF_TRIPLET_WEIGHT 0.0 \
    MODEL.HF_EXTRA_WEIGHT 0.0 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT "$REGION_WEIGHT" \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK "$VALID_MASK" \
    MODEL.HF_REGION_ROT_ADAPTIVE "$ADAPTIVE" \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32 \
    OUTPUT_DIR "$OUT"
  local TRAIN_STATUS=$?
  echo "===== TRAIN $EXP_ID Tiger END status=$TRAIN_STATUS $(date '+%F %T') ====="
  if [ "$TRAIN_STATUS" -ne 0 ]; then
    return "$TRAIN_STATUS"
  fi
  eval_self_if_needed tiger "$TIGER_MANIFEST" "$OUT" tiger
}

STATUS=0
echo "===== FINAL REGION-ROT EXPERIMENTS START $(date '+%F %T') ====="
run_panda P1 0.01 False False || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_panda P2 0.01 True False || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_panda P3 0.05 True True || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_tiger T1 0.05 True False || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_tiger T2 0.05 True True || STATUS=$?; fi

cd "$REPO"
python - <<'PY'
import json
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/final_region_rot_valid_adaptive_4090'
rows = []

def add_existing(exp_id, dataset, split, setting, path):
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    rows.append({
        'experiment': exp_id,
        'dataset': dataset,
        'split': split,
        'setting': setting,
        'epoch': int(path.stem.split('_e')[-1]),
        'mAP': m['mAP'],
        'rank1': m['rank1'],
        'mINP': m['mINP'],
        'json': str(path),
    })

for epoch in [10, 15, 20]:
    add_existing(
        'P0',
        'IPanda50',
        'panda',
        'frequency r0.50, no region-rot',
        repo / f'outputs/RotTrans/panda_region_rot_consistency_4090/panda_freq_hf_r050_id005_tri005_extra005_con003_rrc00_b16_lr2e3_e20/panda_id70_self_eval_e{epoch}.json',
    )
    add_existing(
        'T0',
        'ATRW',
        'tiger',
        'soft_attention r0.50 gamma0.3, coarse region-rot=0.05',
        repo / f'outputs/RotTrans/tiger_region_rot_consistency_4090/tiger_soft_hf_r050_g03_id02_tri00_extra00_con005_rrc005_b16_lr2e3_e20/tiger_self_eval_e{epoch}.json',
    )

for out in sorted(base.glob('*_b16_lr2e3_e20')):
    name = out.name
    if name.startswith('P1_'):
        exp_id, dataset, split, setting, prefix = 'P1', 'IPanda50', 'panda', 'coarse region-rot=0.01', 'panda_id70'
    elif name.startswith('P2_'):
        exp_id, dataset, split, setting, prefix = 'P2', 'IPanda50', 'panda', 'valid-mask region-rot=0.01', 'panda_id70'
    elif name.startswith('P3_'):
        exp_id, dataset, split, setting, prefix = 'P3', 'IPanda50', 'panda', 'adaptive valid-mask region-rot, lambda_max=0.05', 'panda_id70'
    elif name.startswith('T1_'):
        exp_id, dataset, split, setting, prefix = 'T1', 'ATRW', 'tiger', 'valid-mask region-rot=0.05', 'tiger'
    elif name.startswith('T2_'):
        exp_id, dataset, split, setting, prefix = 'T2', 'ATRW', 'tiger', 'adaptive valid-mask region-rot, lambda_max=0.05', 'tiger'
    else:
        continue
    for epoch in [10, 15, 20]:
        add_existing(exp_id, dataset, split, setting, out / f'{prefix}_self_eval_e{epoch}.json')

order = {'P0': 0, 'P1': 1, 'P2': 2, 'P3': 3, 'T0': 4, 'T1': 5, 'T2': 6}
rows.sort(key=lambda row: (order[row['experiment']], row['epoch']))
base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

best = []
for exp_id in ['P0', 'P1', 'P2', 'P3', 'T0', 'T1', 'T2']:
    candidates = [row for row in rows if row['experiment'] == exp_id]
    if candidates:
        best.append(max(candidates, key=lambda row: row['mAP']))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== FINAL REGION-ROT BEST SUMMARY =====')
print('exp\tdataset\tepoch\tmAP\tRank-1\tmINP\tsetting')
for row in best:
    print(
        f"{row['experiment']}\t{row['dataset']}\t{row['epoch']}\t"
        f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\t{row['setting']}"
    )
PY

echo "===== FINAL REGION-ROT EXPERIMENTS END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

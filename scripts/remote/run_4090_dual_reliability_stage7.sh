#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/dual_reliability_stage7_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml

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

eval_if_needed() {
  local MANIFEST="$1"
  local SPLIT="$2"
  local OUT="$3"
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/${SPLIT}_self_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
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
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_method() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local EXP="$5"
  local LABEL="$6"
  local HF_REL="$7"
  local HARD_MODE="$8"
  local TEXTURE_MODE="$9"

  local OUT="$BASE_OUT/${TAG}_${EXP}_${LABEL}_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_hfrel${HF_REL}_hard${HARD_MODE}_texture${TEXTURE_MODE}_b16_lr2e3_e20"

  echo "===== TRAIN $TAG $EXP $LABEL seed=$SEED hfrel=$HF_REL hard=$HARD_MODE texture=$TEXTURE_MODE START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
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
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.05 \
    MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING "$HF_REL" \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.25 \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE "$HARD_MODE" \
    MODEL.HF_REGION_ROT_TEXTURE_MODE "$TEXTURE_MODE" \
    MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH 0.75 \
    MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH 0.20 \
    MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY True \
    MODEL.HF_REGION_ROT_WARMUP_MODE step \
    MODEL.HF_REGION_ROT_WARMUP_START_EPOCH 11 \
    MODEL.HF_REGION_ROT_WARMUP_END_EPOCH 11 \
    SOLVER.SEED "$SEED" \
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
  local STATUS=$?
  echo "===== TRAIN $TAG $EXP $LABEL seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$MANIFEST" "$SPLIT" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
base = repo / 'outputs/RotTrans/dual_reliability_stage7_4090'
stage6 = repo / 'outputs/RotTrans/texture_aware_stage6_4090'
main = repo / 'outputs/RotTrans/final_main_repeats_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'
tiger_base = repo / 'outputs/RotTrans/tiger_region_rot_consistency_4090'

datasets = {
    'KLEOPARD': {'split': 'leopard_kaggle', 'seed': 1234, 'hf': kaggle / 'KLEOPARD_L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20', 'texture': stage6 / 'KLEOPARD_L7_texture_soft_seed1234_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'},
    'GIRAFFE': {'split': 'giraffe', 'seed': 2027, 'hf': main / 'GIRAFFE_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20', 'texture': stage6 / 'GIRAFFE_L7_texture_soft_seed2027_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'},
    'ZEBRA': {'split': 'zebra', 'seed': 2027, 'hf': main / 'ZEBRA_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20', 'texture': stage6 / 'ZEBRA_L7_texture_soft_seed2027_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'},
    'PANDA': {'split': 'panda', 'seed': 2027, 'hf': main / 'PANDA_L2_hf_no_region_seed2027_freq_r050_rrc00_validFalse_b16_lr2e3_e20', 'texture': stage6 / 'PANDA_L7_texture_soft_seed2027_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'},
    'SEAL': {'split': 'seal', 'seed': 1234, 'hf': kaggle / 'SEAL_L2_hf_no_region_freq_r050_rrc00_validFalse_b16_lr2e3_e20', 'texture': stage6 / 'SEAL_L7_texture_soft_seed1234_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'},
    'TIGER': {'split': 'tiger', 'seed': 2027, 'hf': tiger_base / 'tiger_soft_hf_r050_g03_id02_tri00_extra00_con005_rrc00_b16_lr2e3_e20', 'texture': None},
}

def row(dataset, split, method, seed, out, epoch):
    if out is None:
        return None
    path = out / f'{split}_self_eval_e{epoch}.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    m = data['metrics']
    return {'dataset': dataset, 'split': split, 'method': method, 'train_seed': seed, 'epoch': epoch, 'mAP': m['mAP'], 'rank1': m['rank1'], 'mINP': m['mINP'], 'json': str(path)}

rows = []
for dataset, info in datasets.items():
    split, seed = info['split'], info['seed']
    for method, out in [('HF no region', info['hf']), ('texture soft', info['texture'])]:
        for epoch in [10, 15, 20]:
            r = row(dataset, split, method, seed, out, epoch)
            if r:
                rows.append(r)
    for method, exp, label, hfrel, hard, texture in [
        ('dual reliability', 'L8', 'dual_reliability', 'True', 'off', 'soft'),
        ('hard trigger', 'L9', 'hard_trigger', 'False', 'ce_above_mean', 'soft'),
    ]:
        out = base / f'{dataset}_{exp}_{label}_seed{seed}_freq_r050_rrc001_validTrue_warmstep_hfrel{hfrel}_hard{hard}_texture{texture}_b16_lr2e3_e20'
        for epoch in [10, 15, 20]:
            r = row(dataset, split, method, seed, out, epoch)
            if r:
                rows.append(r)

base.mkdir(parents=True, exist_ok=True)
(base / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
methods = ['HF no region', 'texture soft', 'dual reliability', 'hard trigger']
best = []
for dataset in datasets:
    for method in methods:
        candidates = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
        if candidates:
            best.append(max(candidates, key=lambda r: (r['mAP'], r['mINP'], r['rank1'])))
(base / 'best_summary.json').write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding='utf-8')
avg = []
for method in methods:
    candidates = [r for r in best if r['method'] == method]
    if candidates:
        avg.append({'method': method, 'datasets': len(candidates), 'mAP': sum(r['mAP'] for r in candidates)/len(candidates), 'rank1': sum(r['rank1'] for r in candidates)/len(candidates), 'mINP': sum(r['mINP'] for r in candidates)/len(candidates)})
(base / 'average_best_summary.json').write_text(json.dumps(avg, ensure_ascii=False, indent=2), encoding='utf-8')
print('===== STAGE7 BEST =====')
print('dataset\tmethod\tseed\tepoch\tmAP\tRank-1\tmINP')
for r in best:
    print(f"{r['dataset']}\t{r['method']}\t{r['train_seed']}\t{r['epoch']}\t{r['mAP']*100:.2f}\t{r['rank1']*100:.2f}\t{r['mINP']*100:.2f}")
print('===== STAGE7 AVERAGE =====')
print('method\tdatasets\tmAP\tRank-1\tmINP')
for r in avg:
    print(f"{r['method']}\t{r['datasets']}\t{r['mAP']*100:.2f}\t{r['rank1']*100:.2f}\t{r['mINP']*100:.2f}")
PY
}

run_dataset() {
  local TAG="$1"
  local SPLIT="$2"
  local MANIFEST="$3"
  local SEED="$4"
  local STATUS=0
  echo "===== DATASET $TAG START split=$SPLIT seed=$SEED $(date '+%F %T') ====="
  if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: manifest missing: $MANIFEST" >&2
    return 1
  fi
  run_method "$TAG" "$SPLIT" "$MANIFEST" "$SEED" L8 dual_reliability True off soft || STATUS=$?
  write_summary || true
  if [ "$STATUS" -eq 0 ]; then
    run_method "$TAG" "$SPLIT" "$MANIFEST" "$SEED" L9 hard_trigger False ce_above_mean soft || STATUS=$?
    write_summary || true
  fi
  echo "===== DATASET $TAG END status=$STATUS $(date '+%F %T') ====="
  return "$STATUS"
}

STATUS=0
echo "===== DUAL RELIABILITY STAGE7 START $(date '+%F %T') ====="
write_summary || true
run_dataset KLEOPARD leopard_kaggle "$REPO/data/adafreq_wildlife/manifests/kaggle_leopardid2022_seed42_self_removal.json" 1234 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then run_dataset GIRAFFE giraffe "$REPO/data/adafreq_wildlife/manifests/kaggle_giraffes_seed42_self_removal.json" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset ZEBRA zebra "$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset PANDA panda "$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json" 2027 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset SEAL seal "$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json" 1234 || STATUS=$?; fi
if [ "$STATUS" -eq 0 ]; then run_dataset TIGER tiger "$REPO/data/adafreq_wildlife/manifests/atrw_seed42_linux_self_removal.json" 2027 || STATUS=$?; fi
write_summary || true
echo "===== DUAL RELIABILITY STAGE7 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/open_set_followup_stage27_4090
STAGE26_OUT=$REPO/outputs/RotTrans/kaggle7_selfremoval_seed2027_stage26_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_stride.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/ATRW/vit_transreid_stride.yml

ROT_EPOCHS=${ROT_EPOCHS:-20}
HF_EPOCHS=${HF_EPOCHS:-20}
ADAFREQ_EPOCHS=${ADAFREQ_EPOCHS:-20}
BATCH=${BATCH:-16}
LR=${LR:-0.002}
NUM_INSTANCE=${NUM_INSTANCE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
EVAL_PERIOD=${EVAL_PERIOD:-10}
CHECKPOINT_PERIOD=${CHECKPOINT_PERIOD:-10}

mkdir -p "$BASE_OUT"

train_rot_if_needed() {
  local OUT="$1" FINAL="$2"
  shift 2
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN existing $FINAL ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/RotTrans"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

train_ada_if_needed() {
  local OUT="$1" FINAL="$2"
  shift 2
  if [ -f "$FINAL" ]; then
    echo "===== SKIP TRAIN existing $FINAL ====="
    return 0
  fi
  mkdir -p "$OUT"
  cd "$REPO/third_party/AdaFreq"
  python train.py "$@" 2>&1 | tee -a "$OUT/run_console.log"
  return "${PIPESTATUS[0]}"
}

eval_self_if_needed() {
  local FRAMEWORK="$1" CONFIG="$2" MANIFEST="$3" SPLIT="$4" OUT="$5" PREFIX="$6"
  shift 6
  local EXTRA_OPTS=("$@")
  cd "$REPO"
  local E
  for E in 10 20; do
    local WEIGHT="$OUT/transformer_${E}.pth"
    local JSON="$OUT/${PREFIX}_self_eval_e${E}.json"
    if [ ! -f "$WEIGHT" ]; then
      continue
    fi
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    python scripts/eval_transformer_self_removal_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --split "$SPLIT" \
      --weight "$WEIGHT" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "${EXTRA_OPTS[@]}" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_rottrans() {
  local GROUP="$1" TAG="$2" SPLIT="$3" MANIFEST="$4" SEED="$5"
  local OUT="$BASE_OUT/${GROUP}_${TAG}_rottrans_seed${SEED}_e${ROT_EPOCHS}"
  echo "===== TRAIN $GROUP $TAG RotTrans seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" "$OUT/transformer_${ROT_EPOCHS}.pth" \
    --config_file "$ROT_CONFIG" \
    DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" MODEL.HF_BRANCH False MODEL.HF_MASK_BRANCH False \
    SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$ROT_EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" DATALOADER.NUM_WORKERS "$NUM_WORKERS" SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $GROUP $TAG RotTrans seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$ROT_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_adafreq() {
  local GROUP="$1" TAG="$2" SPLIT="$3" MANIFEST="$4" SEED="$5"
  local OUT="$BASE_OUT/${GROUP}_${TAG}_adafreq_seed${SEED}_e${ADAFREQ_EPOCHS}"
  echo "===== TRAIN $GROUP $TAG AdaFreq seed=$SEED START $(date '+%F %T') ====="
  train_ada_if_needed "$OUT" "$OUT/transformer_${ADAFREQ_EPOCHS}.pth" \
    --config_file "$ADAFREQ_CONFIG" \
    DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" MODEL.JPM True MODEL.NO_MARGIN True MODEL.IF_LABELSMOOTH off \
    SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$ADAFREQ_EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" DATALOADER.NUM_WORKERS "$NUM_WORKERS" SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" TEST.IMS_PER_BATCH 32 TEST.NECK_FEAT after OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $GROUP $TAG AdaFreq seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \
    MODEL.JPM True MODEL.NO_MARGIN True MODEL.IF_LABELSMOOTH off TEST.NECK_FEAT after
}

run_hf() {
  local MODE="$1" GROUP="$2" TAG="$3" SPLIT="$4" MANIFEST="$5" SEED="$6"
  local REL="False" SUFFIX="hf_no_region"
  if [ "$MODE" = "rel" ]; then
    REL="True"
    SUFFIX="hf_reliability_only"
  fi
  local OUT="$BASE_OUT/${GROUP}_${TAG}_${SUFFIX}_seed${SEED}_e${HF_EPOCHS}"
  echo "===== TRAIN $GROUP $TAG $SUFFIX seed=$SEED START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" "$OUT/transformer_${HF_EPOCHS}.pth" \
    --config_file "$HF_CONFIG" \
    DATASETS.NAMES apple_manifest_reid DATASETS.ROOT_DIR "$REPO/data" DATASETS.SPLIT_FILE "$MANIFEST" DATASETS.EVAL_SPLIT "$SPLIT" \
    MODEL.PRETRAIN_PATH "$PRETRAIN" MODEL.DEVICE_ID "'0'" \
    MODEL.HF_BRANCH True MODEL.HF_MASK_BRANCH True MODEL.HF_ATTENTION_MASK_BRANCH False MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 MODEL.HF_MASK_GRID "[21, 21]" MODEL.HF_ID_WEIGHT 0.05 MODEL.HF_TRIPLET_WEIGHT 0.05 \
    MODEL.HF_EXTRA_WEIGHT 0.05 MODEL.HF_CONSISTENCY_WEIGHT 0.03 MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING "$REL" MODEL.HF_RELIABILITY_MIN_SCALE 0.25 MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True MODEL.HF_REGION_ROT_VALID_MASK False \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off MODEL.HF_REGION_ROT_WARMUP_MODE constant \
    SOLVER.SEED "$SEED" SOLVER.MAX_EPOCHS "$HF_EPOCHS" SOLVER.BASE_LR "$LR" SOLVER.IMS_PER_BATCH "$BATCH" \
    DATALOADER.NUM_INSTANCE "$NUM_INSTANCE" DATALOADER.NUM_WORKERS "$NUM_WORKERS" SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD "$EVAL_PERIOD" SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" TEST.IMS_PER_BATCH 32 OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== TRAIN $GROUP $TAG $SUFFIX seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_self_if_needed rottrans "$HF_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"
}

run_four() {
  local GROUP="$1" TAG="$2" SPLIT="$3" MANIFEST="$4" SEED="$5"
  run_rottrans "$GROUP" "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || { write_summary; return 1; }
  run_adafreq "$GROUP" "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || { write_summary; return 1; }
  run_hf noreg "$GROUP" "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || { write_summary; return 1; }
  run_hf rel "$GROUP" "$TAG" "$SPLIT" "$MANIFEST" "$SEED" || { write_summary; return 1; }
  write_summary
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path
from statistics import mean, stdev

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/open_set_followup_stage27_4090')
stage26 = Path('/root/Fruit_reid_transformer/outputs/RotTrans/kaggle7_selfremoval_seed2027_stage26_4090')

def method_name(name):
    if '_rottrans_' in name:
        return 'RotTrans'
    if '_adafreq_' in name:
        return 'AdaFreq'
    if '_hf_no_region_' in name:
        return 'HF no region'
    if '_hf_reliability_only_' in name:
        return 'HF reliability only'
    return name

def parse_seed(name):
    marker = '_seed'
    if marker not in name:
        return ''
    tail = name.split(marker, 1)[1]
    return tail.split('_', 1)[0]

rows = []
for root, group_hint in [(base, ''), (stage26, 'STAGE26')]:
    for path in sorted(root.glob('*/*_self_eval_e*.json')):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        m = data.get('metrics', {})
        method_dir = path.parent.name
        epoch = int(path.stem.rsplit('_e', 1)[1])
        split = data.get('split') or path.name.split('_self_eval_')[0]
        dataset = method_dir.split('_', 1)[0]
        group = group_hint
        if root == base:
            parts = method_dir.split('_')
            if len(parts) >= 2:
                group = parts[0]
                dataset = parts[1]
        rows.append({
            'group': group,
            'dataset': dataset,
            'split': split,
            'method': method_name(method_dir),
            'method_dir': method_dir,
            'seed': parse_seed(method_dir),
            'epoch': epoch,
            'mAP': float(m.get('mAP', 0))*100,
            'rank1': float(m.get('rank1', 0))*100,
            'mINP': float(m.get('mINP', 0))*100,
            'json': str(path),
        })

best = {}
for r in rows:
    key = (r['group'], r['dataset'], r['split'], r['method'], r['seed'])
    if key not in best or (r['mAP'], r['rank1'], r['mINP']) > (best[key]['mAP'], best[key]['rank1'], best[key]['mINP']):
        best[key] = r
best_rows = sorted(best.values(), key=lambda x: (x['group'], x['dataset'], x['method'], x['seed']))

all_path = base / 'stage27_best_rows_with_stage26.tsv'
with all_path.open('w', encoding='utf-8') as f:
    f.write('group\tdataset\tsplit\tmethod\tseed\tepoch\tmAP\trank1\tmINP\tjson\n')
    for r in best_rows:
        f.write(f"{r['group']}\t{r['dataset']}\t{r['split']}\t{r['method']}\t{r['seed']}\t{r['epoch']}\t{r['mAP']:.2f}\t{r['rank1']:.2f}\t{r['mINP']:.2f}\t{r['json']}\n")

summary = {}
for r in best_rows:
    key = (r['group'], r['dataset'], r['split'], r['method'])
    summary.setdefault(key, []).append(r)

summary_path = base / 'stage27_mean_std_with_stage26.tsv'
with summary_path.open('w', encoding='utf-8') as f:
    f.write('group\tdataset\tsplit\tmethod\tn\tseeds\tmAP_mean\tmAP_std\trank1_mean\trank1_std\tmINP_mean\tmINP_std\n')
    for key, vals in sorted(summary.items()):
        seeds = ','.join(v['seed'] for v in vals)
        def fmt(vals, k):
            xs = [v[k] for v in vals]
            sd = stdev(xs) if len(xs) > 1 else 0.0
            return mean(xs), sd
        mm, ms = fmt(vals, 'mAP')
        rm, rs = fmt(vals, 'rank1')
        im, isd = fmt(vals, 'mINP')
        f.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{key[3]}\t{len(vals)}\t{seeds}\t{mm:.2f}\t{ms:.2f}\t{rm:.2f}\t{rs:.2f}\t{im:.2f}\t{isd:.2f}\n")

print(summary_path.read_text(encoding='utf-8'))
PY
}

ATRW_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle7_stage26/atrw_seed2027_self_removal.json
IPANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle7_stage26/ipanda_seed2027_self_removal.json
SEAL_OLD_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_sealid_seed42_self_removal.json
ZEBRA_OLD_MANIFEST=$REPO/data/adafreq_wildlife/manifests/kaggle_zebra_giraffezebraid_seed42_self_removal.json

echo "===== OPEN-SET FOLLOWUP STAGE27 START $(date '+%F %T') ====="
echo "ATRW/IPANDA use stage26 seed2027 split; training seeds 1234,3407."
echo "SEAL/ZEBRA use old seed42 split; training seeds 1234,2027,3407."

for SEED in 1234 3407; do
  run_four STAGE26SPLIT ATRW atrw "$ATRW_MANIFEST" "$SEED" || exit 1
  run_four STAGE26SPLIT IPANDA ipanda "$IPANDA_MANIFEST" "$SEED" || exit 1
done

for SEED in 1234 2027 3407; do
  run_four OLDSEED42 SEAL seal "$SEAL_OLD_MANIFEST" "$SEED" || exit 1
  run_four OLDSEED42 ZEBRA zebra "$ZEBRA_OLD_MANIFEST" "$SEED" || exit 1
done

write_summary
echo "===== OPEN-SET FOLLOWUP STAGE27 END $(date '+%F %T') ====="

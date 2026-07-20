#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/wildlife_final_tables_stage12_4090
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
PANDA_MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json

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
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      2>&1 | tee "$OUT/self_eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_panda_rotation_reliability_only() {
  local SEED="$1"
  local OUT="$BASE_OUT/PANDA_R1_rotation_reliability_only_seed${SEED}_freq_r050_rrc001_validTrue_warmstep_texturesoft_b16_lr2e3_e20"
  echo "===== TRAIN PANDA R1 rotation reliability only seed=$SEED START $(date '+%F %T') ====="
  train_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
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
    MODEL.HF_RELIABILITY_WEIGHTING False \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.01 \
    MODEL.HF_REGION_ROT_CONSISTENCY_DETACH True \
    MODEL.HF_REGION_ROT_VALID_MASK True \
    MODEL.HF_REGION_ROT_ADAPTIVE False \
    MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE off \
    MODEL.HF_REGION_ROT_TEXTURE_MODE soft \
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
  echo "===== TRAIN PANDA R1 rotation reliability only seed=$SEED END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed "$PANDA_MANIFEST" panda "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
import math
from pathlib import Path

repo = Path('/root/Fruit_reid_transformer')
out = repo / 'outputs/RotTrans/wildlife_final_tables_stage12_4090'
final_main = repo / 'outputs/RotTrans/final_main_repeats_4090/best_summary.json'
texture_aware = repo / 'outputs/RotTrans/texture_aware_stage6_4090/best_summary.json'
stage10_dir = repo / 'outputs/RotTrans/hf_reliability_stability_stage10_4090'
stage10_ablation = stage10_dir / 'component_ablation_by_dataset.tsv'
stage10_mean = stage10_dir / 'hf_reliability_stability_mean_std.tsv'
stage11_mean = repo / 'outputs/RotTrans/rotation_dual_stability_stage11_4090/rotation_dual_stability_mean_std.tsv'
stage9 = repo / 'outputs/RotTrans/dual_reliability_multiseed_ablation_stage9_4090'
stage7 = repo / 'outputs/RotTrans/dual_reliability_stage7_4090'
stage6 = repo / 'outputs/RotTrans/texture_aware_stage6_4090'
kaggle = repo / 'outputs/RotTrans/kaggle_followup_species_pack_4090'

datasets = ['GIRAFFE', 'ZEBRA', 'PANDA', 'SEAL']
main_methods = ['RotTrans', 'AdaFreq', 'HF no region', 'HF reliability only', 'rotation reliability only', 'dual reliability']
component_methods = ['HF no region', 'HF reliability only', 'rotation reliability only', 'dual reliability']

def pct(x):
    x = float(x)
    return x / 100.0 if x > 1 else x

def read_json_best(dataset, split, method, seed, directory):
    rows = []
    for epoch in (10, 15, 20):
        path = directory / f'{split}_self_eval_e{epoch}.json'
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            m = data['metrics']
            rows.append({
                'dataset': dataset,
                'method': method,
                'seed': seed,
                'epoch': epoch,
                'mAP': m['mAP'],
                'rank1': m['rank1'],
                'mINP': m['mINP'],
                'json': str(path),
            })
    if not rows:
        return None
    return max(rows, key=lambda r: (r['mAP'], r['mINP'], r['rank1']))

def mean_std(values):
    values = list(values)
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)

records = []
def add(row, source):
    row = dict(row)
    row['source'] = source
    records.append(row)

for source, path in [('final_main', final_main), ('texture_aware', texture_aware)]:
    if not path.exists():
        continue
    for r in json.loads(path.read_text(encoding='utf-8')):
        ds = r.get('tag') or r.get('dataset')
        method = r.get('method')
        if ds not in datasets:
            continue
        if method in ['RotTrans', 'AdaFreq', 'HF no region']:
            add({
                'dataset': ds,
                'method': method,
                'seed': r.get('train_seed') or r.get('seed'),
                'epoch': r.get('epoch'),
                'mAP': r['mAP'],
                'rank1': r['rank1'],
                'mINP': r['mINP'],
                'json': r.get('json', ''),
            }, source)
        if method == 'texture soft':
            add({
                'dataset': ds,
                'method': 'rotation reliability only',
                'seed': r.get('train_seed') or r.get('seed'),
                'epoch': r.get('epoch'),
                'mAP': r['mAP'],
                'rank1': r['rank1'],
                'mINP': r['mINP'],
                'json': r.get('json', ''),
            }, source)

if stage10_ablation.exists():
    for i, line in enumerate(stage10_ablation.read_text(encoding='utf-8').splitlines()):
        if i == 0 or not line.strip():
            continue
        ds, method, seed, epoch, mAP, rank1, mINP, json_path = line.split('\t')[:8]
        if ds in datasets and method in main_methods:
            add({
                'dataset': ds,
                'method': method,
                'seed': int(seed),
                'epoch': int(epoch),
                'mAP': pct(mAP),
                'rank1': pct(rank1),
                'mINP': pct(mINP),
                'json': json_path,
            }, 'stage10_ablation')

priority = {'stage10_ablation': 3, 'final_main': 2, 'texture_aware': 1}
best = {}
for row in records:
    key = (row['dataset'], row['method'])
    pri = priority.get(row['source'], 0)
    if key not in best or pri > best[key][0]:
        best[key] = (pri, row)

with (out / 'wildlife_main_comparison.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tseed\tepoch\tmAP\tRank1\tmINP\tjson\n')
    for ds in datasets:
        for method in main_methods:
            row = best.get((ds, method), (None, None))[1]
            if row is None:
                f.write(f'{ds}\t{method}\tMISSING\n')
            else:
                f.write(f"{ds}\t{method}\t{row['seed']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\t{row['json']}\n")

with (out / 'wildlife_internal_ablation.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tseed\tepoch\tmAP\tRank1\tmINP\tjson\n')
    for ds in datasets:
        for method in component_methods:
            row = best.get((ds, method), (None, None))[1]
            if row is None:
                f.write(f'{ds}\t{method}\tMISSING\n')
            else:
                f.write(f"{ds}\t{method}\t{row['seed']}\t{row['epoch']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\t{row['json']}\n")

stability_rows = []
def add_tsv_mean(path, label):
    if not path.exists():
        return
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines()):
        if i == 0 or not line.strip():
            continue
        cols = line.split('\t')
        if len(cols) < 10:
            continue
        ds, method, n, seeds, mmean, mstd, rmean, rstd, imean, istd = cols[:10]
        if ds in datasets and method in component_methods:
            stability_rows.append({
                'dataset': ds, 'method': method, 'n': int(n), 'seeds': seeds,
                'mAP_mean': float(mmean), 'mAP_std': float(mstd),
                'rank1_mean': float(rmean), 'rank1_std': float(rstd),
                'mINP_mean': float(imean), 'mINP_std': float(istd),
                'source': label,
            })

add_tsv_mean(stage10_mean, 'stage10_mean')
add_tsv_mean(stage11_mean, 'stage11_mean')

split_for = {'PANDA': 'panda'}
def panda_rotation_dir(seed):
    if seed == 2027:
        return stage6 / 'PANDA_L7_texture_soft_seed2027_freq_r050_rrc001_validTrue_warmstep_texturesoft_ret075_conn020_b16_lr2e3_e20'
    return out / f'PANDA_R1_rotation_reliability_only_seed{seed}_freq_r050_rrc001_validTrue_warmstep_texturesoft_b16_lr2e3_e20'

def panda_dual_dir(seed):
    if seed == 2027:
        return stage7 / 'PANDA_L8_dual_reliability_seed2027_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_hardoff_texturesoft_b16_lr2e3_e20'
    return stage9 / f'PANDA_S2_dual_reliability_seed{seed}_freq_r050_rrc001_validTrue_warmstep_hfrelTrue_texturesoft_b16_lr2e3_e20'

for method, get_dir in [('rotation reliability only', panda_rotation_dir), ('dual reliability', panda_dual_dir)]:
    rows = []
    for seed in (1234, 2027, 3407):
        row = read_json_best('PANDA', 'panda', method, seed, get_dir(seed))
        if row is not None:
            rows.append(row)
    if len(rows) == 3:
        m1, s1 = mean_std([r['mAP'] * 100 for r in rows])
        m2, s2 = mean_std([r['rank1'] * 100 for r in rows])
        m3, s3 = mean_std([r['mINP'] * 100 for r in rows])
        stability_rows = [r for r in stability_rows if not (r['dataset'] == 'PANDA' and r['method'] == method)]
        stability_rows.append({
            'dataset': 'PANDA', 'method': method, 'n': 3, 'seeds': '1234,2027,3407',
            'mAP_mean': m1, 'mAP_std': s1,
            'rank1_mean': m2, 'rank1_std': s2,
            'mINP_mean': m3, 'mINP_std': s3,
            'source': 'stage12_computed',
        })

stability_priority = {'stage12_computed': 3, 'stage11_mean': 2, 'stage10_mean': 1}
stab_best = {}
for row in stability_rows:
    key = (row['dataset'], row['method'])
    pri = stability_priority.get(row['source'], 0)
    if key not in stab_best or pri > stab_best[key][0]:
        stab_best[key] = (pri, row)

with (out / 'wildlife_stability_mean_std.tsv').open('w', encoding='utf-8') as f:
    f.write('dataset\tmethod\tn\tseeds\tmAP_mean\tmAP_std\tRank1_mean\tRank1_std\tmINP_mean\tmINP_std\tsource\n')
    for ds in datasets:
        for method in component_methods:
            row = stab_best.get((ds, method), (None, None))[1]
            if row is None:
                f.write(f'{ds}\t{method}\tMISSING\n')
            else:
                f.write(f"{ds}\t{method}\t{row['n']}\t{row['seeds']}\t{row['mAP_mean']:.2f}\t{row['mAP_std']:.2f}\t{row['rank1_mean']:.2f}\t{row['rank1_std']:.2f}\t{row['mINP_mean']:.2f}\t{row['mINP_std']:.2f}\t{row['source']}\n")

avg_rows = []
for method in component_methods:
    vals = []
    for ds in datasets:
        row = best.get((ds, method), (None, None))[1]
        if row is not None:
            vals.append(row)
    if vals:
        avg_rows.append({
            'method': method,
            'n': len(vals),
            'mAP': sum(r['mAP'] for r in vals) / len(vals) * 100,
            'rank1': sum(r['rank1'] for r in vals) / len(vals) * 100,
            'mINP': sum(r['mINP'] for r in vals) / len(vals) * 100,
        })

with (out / 'wildlife_internal_ablation_average.tsv').open('w', encoding='utf-8') as f:
    f.write('method\tn\tmAP\tRank1\tmINP\n')
    for row in avg_rows:
        f.write(f"{row['method']}\t{row['n']}\t{row['mAP']:.2f}\t{row['rank1']:.2f}\t{row['mINP']:.2f}\n")

print('===== wildlife_main_comparison.tsv =====')
print((out / 'wildlife_main_comparison.tsv').read_text(encoding='utf-8'))
print('===== wildlife_internal_ablation_average.tsv =====')
print((out / 'wildlife_internal_ablation_average.tsv').read_text(encoding='utf-8'))
print('===== wildlife_stability_mean_std.tsv =====')
print((out / 'wildlife_stability_mean_std.tsv').read_text(encoding='utf-8'))
PY
}

run_and_summarize() {
  "$@"
  local STATUS=$?
  write_summary || true
  return "$STATUS"
}

STATUS=0
{
  echo "===== WILDLIFE FINAL TABLES STAGE12 START $(date '+%F %T') ====="
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_panda_rotation_reliability_only 1234 || STATUS=$?; fi
  if [ "$STATUS" -eq 0 ]; then run_and_summarize run_panda_rotation_reliability_only 3407 || STATUS=$?; fi
  write_summary || STATUS=$?
  echo "===== WILDLIFE FINAL TABLES STAGE12 END status=$STATUS $(date '+%F %T') ====="
} 2>&1 | tee "$BASE_OUT/nohup.log"

exit "$STATUS"

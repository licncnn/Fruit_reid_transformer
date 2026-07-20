#!/usr/bin/env bash
set -u

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
BASE_OUT=$REPO/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090
FULL_OUT=$REPO/outputs/RotTrans/apple_full_ablation_3090
MANIFEST=$REPO/data/apple350/splits/apple350_normal_hard_eval_seed42_linux.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
ROT_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_apple_hard_mixed.yml
HF_CONFIG=$REPO/third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml
ADAFREQ_CONFIG=$REPO/third_party/AdaFreq/configs/Apple/vit_adafreq_stride.yml

ROT_WEIGHT=$FULL_OUT/01_rottrans_baseline_b16_lr2e3_e20/transformer_20.pth
ADAFREQ_WEIGHT_E15=$FULL_OUT/02_freqtrans_adafreq_baseline_b16_lr2e3_e20/transformer_15.pth
ADAFREQ_WEIGHT_E20=$FULL_OUT/02_freqtrans_adafreq_baseline_b16_lr2e3_e20/transformer_20.pth
HF_REL_WEIGHT=$FULL_OUT/06_hf_reliability_only_freq_r050_b16_lr2e3_e20/transformer_20.pth
DUAL_WEIGHT_E15=$FULL_OUT/08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20/transformer_15.pth
DUAL_WEIGHT_E20=$FULL_OUT/08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20/transformer_20.pth

mkdir -p "$BASE_OUT"

train_rot_if_needed() {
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
  local FRAMEWORK="$1"
  local CONFIG="$2"
  local OUT="$3"
  shift 3
  cd "$REPO"
  for E in 10 15 20; do
    local JSON="$OUT/apple_normal_hard_mixed_eval_e${E}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP EVAL existing $JSON ====="
      continue
    fi
    if [ ! -f "$OUT/transformer_${E}.pth" ]; then
      echo "===== SKIP EVAL missing $OUT/transformer_${E}.pth ====="
      continue
    fi
    echo "===== EVAL $FRAMEWORK $(basename "$OUT") epoch=$E START $(date '+%F %T') ====="
    python scripts/eval_transformer_manifest.py \
      --framework "$FRAMEWORK" \
      --repo-root "$REPO" \
      --config-file "$CONFIG" \
      --manifest "$MANIFEST" \
      --weight "$OUT/transformer_${E}.pth" \
      --pretrain "$PRETRAIN" \
      --batch-size 64 \
      --device-id 0 \
      --out "$JSON" \
      "$@" \
      2>&1 | tee "$OUT/eval_e${E}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== EVAL $FRAMEWORK $(basename "$OUT") epoch=$E END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

common_rot_opts() {
  echo \
    DATASETS.NAMES apple_manifest_reid \
    DATASETS.ROOT_DIR "$REPO/data" \
    DATASETS.SPLIT_FILE "$MANIFEST" \
    DATASETS.EVAL_SPLIT mixed \
    MODEL.PRETRAIN_PATH "$PRETRAIN" \
    MODEL.DEVICE_ID "'0'" \
    SOLVER.SEED 1234 \
    SOLVER.MAX_EPOCHS 20 \
    SOLVER.BASE_LR 0.002 \
    SOLVER.IMS_PER_BATCH 16 \
    DATALOADER.NUM_INSTANCE 4 \
    DATALOADER.NUM_WORKERS 4 \
    SOLVER.LOG_PERIOD 50 \
    SOLVER.EVAL_PERIOD 5 \
    SOLVER.CHECKPOINT_PERIOD 5 \
    TEST.IMS_PER_BATCH 32
}

run_dual_expert_rerank() {
  local OUT="$BASE_OUT/01_inference_dual_expert_rerank"
  mkdir -p "$OUT"
  cd "$REPO"
  for TAG in adafreq_e15_hard_expert adafreq_e20_mixed_expert; do
    local AUX_WEIGHT="$ADAFREQ_WEIGHT_E15"
    if [ "$TAG" = "adafreq_e20_mixed_expert" ]; then
      AUX_WEIGHT="$ADAFREQ_WEIGHT_E20"
    fi
    local JSON="$OUT/apple_rottrans_adafreq_${TAG}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP DUAL-EXPERT RERANK existing $JSON ====="
      continue
    fi
    if [ ! -f "$AUX_WEIGHT" ]; then
      echo "===== SKIP DUAL-EXPERT RERANK missing $AUX_WEIGHT ====="
      continue
    fi
    echo "===== SCHEME 1/3 RotTrans + AdaFreq inference fusion $TAG START $(date '+%F %T') ====="
    python scripts/eval_apple_adaptive_rerank.py \
      --repo-root "$REPO" \
      --manifest "$MANIFEST" \
      --pretrain "$PRETRAIN" \
      --base-framework rottrans \
      --base-config "$ROT_CONFIG" \
      --base-weight "$ROT_WEIGHT" \
      --aux-framework adafreq \
      --aux-config "$ADAFREQ_CONFIG" \
      --aux-weight "$AUX_WEIGHT" \
      --aux-opt MODEL.SIE_CAMERA False \
      --aux-opt MODEL.SIE_VIEW False \
      --batch-size 64 \
      --device-id 0 \
      --cache-dir "$OUT/feature_cache_$TAG" \
      --out "$JSON" \
      2>&1 | tee "$OUT/rerank_${TAG}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== SCHEME 1/3 RotTrans + AdaFreq inference fusion $TAG END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_hfrel_aux_rerank_controls() {
  local OUT="$BASE_OUT/02_inference_hfrel_dual_controls"
  mkdir -p "$OUT"
  cd "$REPO"
  for TAG in hfrel_e20 dual_e15 dual_e20; do
    local AUX_WEIGHT="$HF_REL_WEIGHT"
    if [ "$TAG" = "dual_e15" ]; then
      AUX_WEIGHT="$DUAL_WEIGHT_E15"
    elif [ "$TAG" = "dual_e20" ]; then
      AUX_WEIGHT="$DUAL_WEIGHT_E20"
    fi
    local JSON="$OUT/apple_rottrans_${TAG}.json"
    if [ -f "$JSON" ]; then
      echo "===== SKIP HFREL RERANK CONTROL existing $JSON ====="
      continue
    fi
    if [ ! -f "$AUX_WEIGHT" ]; then
      echo "===== SKIP HFREL RERANK CONTROL missing $AUX_WEIGHT ====="
      continue
    fi
    echo "===== CONTROL RotTrans + $TAG inference fusion START $(date '+%F %T') ====="
    python scripts/eval_apple_adaptive_rerank.py \
      --repo-root "$REPO" \
      --manifest "$MANIFEST" \
      --pretrain "$PRETRAIN" \
      --base-framework rottrans \
      --base-config "$ROT_CONFIG" \
      --base-weight "$ROT_WEIGHT" \
      --aux-framework rottrans \
      --aux-config "$HF_CONFIG" \
      --aux-weight "$AUX_WEIGHT" \
      --batch-size 64 \
      --device-id 0 \
      --cache-dir "$OUT/feature_cache_$TAG" \
      --out "$JSON" \
      2>&1 | tee "$OUT/rerank_${TAG}.log"
    local STATUS=${PIPESTATUS[0]}
    echo "===== CONTROL RotTrans + $TAG inference fusion END status=$STATUS $(date '+%F %T') ====="
    if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  done
}

run_hard_hf_reliability() {
  local OUT="$BASE_OUT/11_hard_aware_hf_reliability_freq_r050_ceminmax_b16_lr2e3_e20"
  echo "===== SCHEME 2 TRAIN 11 hard-aware HF reliability START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts) \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.08 \
    MODEL.HF_TRIPLET_WEIGHT 0.02 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.20 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_DIFFICULTY_WEIGHTING True \
    MODEL.HF_DIFFICULTY_MODE ce_minmax \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== SCHEME 2 TRAIN 11 hard-aware HF reliability END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed rottrans "$HF_CONFIG" "$OUT"
}

run_hard_hf_easy_protect() {
  local OUT="$BASE_OUT/12_hard_hf_easyprotect_w005_freq_r050_ceminmax_b16_lr2e3_e20"
  echo "===== SCHEME 2 TRAIN 12 hard HF + easy protect w005 START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts) \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.08 \
    MODEL.HF_TRIPLET_WEIGHT 0.02 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.20 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_DIFFICULTY_WEIGHTING True \
    MODEL.HF_DIFFICULTY_MODE ce_minmax \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.EASY_PROTECT_DISTILL_WEIGHT 0.05 \
    MODEL.EASY_PROTECT_TEACHER_PATH "$ROT_WEIGHT" \
    MODEL.EASY_PROTECT_MODE ce_inverse_minmax \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== SCHEME 2 TRAIN 12 hard HF + easy protect w005 END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed rottrans "$HF_CONFIG" "$OUT"
}

run_hard_hf_easy_protect_strong() {
  local OUT="$BASE_OUT/13_hard_hf_easyprotect_w010_freq_r050_ceminmax_b16_lr2e3_e20"
  echo "===== SCHEME 2 TRAIN 13 hard HF + easy protect w010 START $(date '+%F %T') ====="
  train_rot_if_needed "$OUT" \
    --config_file "$HF_CONFIG" \
    $(common_rot_opts) \
    MODEL.HF_BRANCH True \
    MODEL.HF_MASK_BRANCH True \
    MODEL.HF_ATTENTION_MASK_BRANCH False \
    MODEL.HF_MASK_STRATEGY frequency \
    MODEL.HF_MASK_RATIO 0.50 \
    MODEL.HF_MASK_GRID "[21, 21]" \
    MODEL.HF_ID_WEIGHT 0.08 \
    MODEL.HF_TRIPLET_WEIGHT 0.02 \
    MODEL.HF_EXTRA_WEIGHT 0.05 \
    MODEL.HF_CONSISTENCY_WEIGHT 0.03 \
    MODEL.HF_CONSISTENCY_DETACH True \
    MODEL.HF_RELIABILITY_WEIGHTING True \
    MODEL.HF_RELIABILITY_MIN_SCALE 0.20 \
    MODEL.HF_RELIABILITY_GATE_MODE off \
    MODEL.HF_DIFFICULTY_WEIGHTING True \
    MODEL.HF_DIFFICULTY_MODE ce_minmax \
    MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT 0.0 \
    MODEL.HF_REGION_ROT_TEXTURE_MODE off \
    MODEL.EASY_PROTECT_DISTILL_WEIGHT 0.10 \
    MODEL.EASY_PROTECT_TEACHER_PATH "$ROT_WEIGHT" \
    MODEL.EASY_PROTECT_MODE ce_inverse_minmax \
    OUTPUT_DIR "$OUT"
  local STATUS=$?
  echo "===== SCHEME 2 TRAIN 13 hard HF + easy protect w010 END status=$STATUS $(date '+%F %T') ====="
  if [ "$STATUS" -ne 0 ]; then return "$STATUS"; fi
  eval_if_needed rottrans "$HF_CONFIG" "$OUT"
}

write_summary() {
  cd "$REPO"
  python - <<'PY'
import json
from pathlib import Path

base = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_dual_expert_fusion_stage14_3090')
full = Path('/root/Fruit_reid_transformer/outputs/RotTrans/apple_full_ablation_3090')
methods = [
    ('RotTrans baseline', full / '01_rottrans_baseline_b16_lr2e3_e20'),
    ('AdaFreq baseline', full / '02_freqtrans_adafreq_baseline_b16_lr2e3_e20'),
    ('HF reliability only', full / '06_hf_reliability_only_freq_r050_b16_lr2e3_e20'),
    ('Dual reliability', full / '08_dual_reliability_freq_r050_rrc001_valid_warmstep_hfrel_texturesoft_b16_lr2e3_e20'),
    ('Hard-aware HF reliability', base / '11_hard_aware_hf_reliability_freq_r050_ceminmax_b16_lr2e3_e20'),
    ('Hard HF + easy protect w0.05', base / '12_hard_hf_easyprotect_w005_freq_r050_ceminmax_b16_lr2e3_e20'),
    ('Hard HF + easy protect w0.10', base / '13_hard_hf_easyprotect_w010_freq_r050_ceminmax_b16_lr2e3_e20'),
]

rows = []
for method, out in methods:
    for path in sorted(out.glob('apple_normal_hard_mixed_eval_e*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        epoch = int(path.stem.split('_e')[-1])
        for split, metrics in data['results'].items():
            rows.append({
                'dataset': 'apple350',
                'protocol': 'normal_train_normal_hard_mixed_eval',
                'family': 'training',
                'method': method,
                'epoch': epoch,
                'split': split,
                'mAP': metrics['mAP'],
                'rank1': metrics['rank1'],
                'mINP': metrics['mINP'],
                'json': str(path),
            })

rerank_rows = []
for path in sorted((base / '01_inference_dual_expert_rerank').glob('apple_rottrans_adafreq_*.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    for row in data.get('rows', []):
        rerank_rows.append({**row, 'file': str(path), 'expert_pair': 'RotTrans+AdaFreq'})
for path in sorted((base / '02_inference_hfrel_dual_controls').glob('apple_rottrans_*.json')):
    data = json.loads(path.read_text(encoding='utf-8'))
    for row in data.get('rows', []):
        rerank_rows.append({**row, 'file': str(path), 'expert_pair': 'RotTrans+HFControl'})

best_rows = []
for method, _ in methods:
    for split in ['normal', 'hard', 'mixed']:
        candidates = [r for r in rows if r['method'] == method and r['split'] == split]
        if candidates:
            best_rows.append(max(candidates, key=lambda r: (r['mAP'], r['mINP'], r['rank1'])))

best_rerank = []
for split in ['normal', 'hard', 'mixed']:
    candidates = [r for r in rerank_rows if r.get('split') == split]
    if candidates:
        best_rerank.append(max(candidates, key=lambda r: (r['mAP'], r['mINP'], r['rank1'])))

base.mkdir(parents=True, exist_ok=True)
(base / 'summary_training_all_epochs.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'summary_training_best_by_split.json').write_text(json.dumps(best_rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'summary_rerank_all_rows.json').write_text(json.dumps(rerank_rows, ensure_ascii=False, indent=2), encoding='utf-8')
(base / 'summary_rerank_best_by_split.json').write_text(json.dumps(best_rerank, ensure_ascii=False, indent=2), encoding='utf-8')

print('===== STAGE14 TRAINING BEST BY SPLIT =====')
print('method\tbest_epoch\tsplit\tmAP\tRank-1\tmINP')
for row in best_rows:
    print(f"{row['method']}\t{row['epoch']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")

print('===== STAGE14 RERANK BEST BY SPLIT =====')
print('expert_pair\tstrategy\tsplit\tmAP\tRank-1\tmINP')
for row in best_rerank:
    print(f"{row.get('expert_pair')}\t{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
PY
}

STATUS=0
echo "===== APPLE DUAL-EXPERT FUSION STAGE14 3090 START $(date '+%F %T') ====="
echo "BASE_OUT=$BASE_OUT"
echo "MANIFEST=$MANIFEST"
echo "Strategy order: scheme1 fixed/query fusion, scheme2 hard/easy adaptive training, scheme3 top-k rerank included in fusion grid."
nvidia-smi || true

if [ "$STATUS" -eq 0 ]; then run_dual_expert_rerank || STATUS=$?; fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then run_hfrel_aux_rerank_controls || STATUS=$?; fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then run_hard_hf_reliability || STATUS=$?; fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then run_hard_hf_easy_protect || STATUS=$?; fi
write_summary || true

if [ "$STATUS" -eq 0 ]; then run_hard_hf_easy_protect_strong || STATUS=$?; fi
write_summary || true

echo "===== APPLE DUAL-EXPERT FUSION STAGE14 3090 END status=$STATUS $(date '+%F %T') ====="
exit "$STATUS"

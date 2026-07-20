#!/usr/bin/env bash
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /root/fruit_reid_venv_cloud/bin/activate

REPO=/root/Fruit_reid_transformer
MANIFEST=$REPO/data/adafreq_wildlife/manifests/ipanda50_seed42_linux_id70_self_removal.json
PRETRAIN=$REPO/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth
OUT=$REPO/outputs/AdaFreq/panda_ipanda50_id70_adafreq_b32_lr1e3_e20_server1

mkdir -p "$OUT"
echo "===== SERVER1 AdaFreq Panda ID70 self-removal START $(date '+%F %T') ====="
cd "$REPO/third_party/AdaFreq"
python train.py \
  --config_file configs/elephant/vit_transreid_stride.yml \
  DATASETS.NAMES apple_manifest_reid \
  DATASETS.ROOT_DIR "$REPO/data" \
  DATASETS.SPLIT_FILE "$MANIFEST" \
  DATASETS.EVAL_SPLIT panda \
  MODEL.PRETRAIN_PATH "$PRETRAIN" \
  MODEL.DEVICE_ID "'0'" \
  MODEL.JPM True \
  SOLVER.MAX_EPOCHS 20 \
  SOLVER.BASE_LR 0.001 \
  SOLVER.IMS_PER_BATCH 32 \
  DATALOADER.NUM_INSTANCE 4 \
  DATALOADER.NUM_WORKERS 4 \
  SOLVER.LOG_PERIOD 50 \
  SOLVER.EVAL_PERIOD 5 \
  SOLVER.CHECKPOINT_PERIOD 5 \
  TEST.IMS_PER_BATCH 64 \
  OUTPUT_DIR "$OUT" \
  2>&1 | tee -a "$OUT/run_console.log"
STATUS=${PIPESTATUS[0]}
echo "===== SERVER1 AdaFreq Panda ID70 self-removal END status=${STATUS} $(date '+%F %T') ====="
exit ${STATUS}

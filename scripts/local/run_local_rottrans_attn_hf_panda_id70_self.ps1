$ErrorActionPreference = "Stop"

$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:CUDA_VISIBLE_DEVICES = "0"

$Repo = "D:/Fruit_reid_transformer"
$Python = "D:/anaconda/envs/veggie_cuda/python.exe"
$Manifest = "$Repo/data/adafreq_wildlife/manifests/ipanda50_seed42_id70_self_removal.json"
$Pretrain = "$Repo/weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth"
$Out = "$Repo/outputs/RotTrans/panda_ipanda50_id70_rottrans_attn_hf_local_b4_lr5e4_e20"

New-Item -ItemType Directory -Force -Path $Out | Out-Null
Set-Location "$Repo/third_party/RotTrans"

Write-Output "===== LOCAL RotTrans+AttentionHF Panda ID70 self-removal START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="

& $Python train.py `
  --config_file configs/Apple/vit_rottrans_hf_consistency_stride.yml `
  DATASETS.NAMES apple_manifest_reid `
  DATASETS.ROOT_DIR "$Repo/data" `
  DATASETS.SPLIT_FILE "$Manifest" `
  DATASETS.EVAL_SPLIT panda `
  MODEL.PRETRAIN_PATH "$Pretrain" `
  MODEL.DEVICE_ID "'0'" `
  MODEL.HF_BRANCH True `
  MODEL.HF_MASK_BRANCH True `
  MODEL.HF_ATTENTION_MASK_BRANCH True `
  MODEL.HF_ATTENTION_KEEP_RATIO 0.70 `
  MODEL.HF_MASK_RATIO 0.25 `
  MODEL.HF_MASK_GRID "[21, 21]" `
  MODEL.HF_ID_WEIGHT 0.05 `
  MODEL.HF_CONSISTENCY_WEIGHT 0.03 `
  MODEL.HF_CONSISTENCY_DETACH True `
  SOLVER.MAX_EPOCHS 20 `
  SOLVER.BASE_LR 0.0005 `
  SOLVER.IMS_PER_BATCH 4 `
  DATALOADER.NUM_INSTANCE 2 `
  DATALOADER.NUM_WORKERS 4 `
  SOLVER.LOG_PERIOD 200 `
  SOLVER.EVAL_PERIOD 5 `
  SOLVER.CHECKPOINT_PERIOD 5 `
  TEST.IMS_PER_BATCH 16 `
  OUTPUT_DIR "$Out"

$Status = $LASTEXITCODE
Write-Output "===== LOCAL RotTrans+AttentionHF Panda ID70 self-removal END status=$Status $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
exit $Status

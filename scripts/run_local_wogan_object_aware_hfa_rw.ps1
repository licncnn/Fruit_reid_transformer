$ErrorActionPreference = "Stop"

$Repo = "D:\Fruit_reid_transformer"
$Python = "D:\anaconda\envs\veggie_cuda\python.exe"
$Pretrain = Join-Path $Repo "weights\TransReID\jx_vit_base_p16_224-80ecf9dd.pth"
$Config = Join-Path $Repo "third_party\RotTrans\configs\Apple\vit_rottrans_hf_consistency_stride.yml"
$ImageRoot = Join-Path $Repo "data\wogan_merged_yolo_bbox_v1\images"
$MaskRoot = Join-Path $Repo "data\wogan_merged_yolo_bbox_v1\object_masks"
$SplitDir = Join-Path $Repo "data\wogan_merged_yolo_bbox_v1\splits"
$Manifest = Join-Path $SplitDir "wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_windows_deranged.json"
$BaseOut = Join-Path $Repo "outputs\RotTrans\wogan_object_aware_hfa_rw_local"

New-Item -ItemType Directory -Force -Path $SplitDir, $BaseOut | Out-Null

function Invoke-NativeLogged {
  param(
    [Parameter(Mandatory = $true)][string]$LogPath,
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Args
  )
  $quotedArgs = @($Args | ForEach-Object {
      if ($_ -match '[\s\[\](),;]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
  $command = '"' + $Exe + '" ' + $quotedArgs + ' 2>&1'
  cmd.exe /d /c $command | Tee-Object -FilePath $LogPath -Append
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE`: $command"
  }
}

function Expand-OptArray {
  param([object]$Items)
  $expanded = @()
  foreach ($Item in $Items) {
    if ($Item -is [System.Array]) {
      foreach ($SubItem in $Item) {
        $expanded += [string]$SubItem
      }
    } else {
      $expanded += [string]$Item
    }
  }
  return $expanded
}

if (-not (Test-Path $Manifest)) {
  & $Python (Join-Path $Repo "scripts\build_wogan_manifest.py") `
    --root $ImageRoot `
    --out $Manifest `
    --seed 42 `
    --train-shots 2 `
    --gallery-shots 2 `
    --derange-gallery
}

if (-not (Test-Path (Join-Path $MaskRoot "mask_manifest.json"))) {
  & $Python (Join-Path $Repo "scripts\generate_wogan_object_masks.py") `
    --image-root $ImageRoot `
    --out-dir $MaskRoot
}

$Common = @(
  "DATASETS.NAMES", "apple_manifest_reid",
  "DATASETS.ROOT_DIR", (Join-Path $Repo "data"),
  "DATASETS.SPLIT_FILE", $Manifest,
  "DATASETS.EVAL_SPLIT", "normal",
  "MODEL.PRETRAIN_PATH", $Pretrain,
  "MODEL.DEVICE_ID", "'0'",
  "SOLVER.SEED", "42",
  "SOLVER.MAX_EPOCHS", "10",
  "SOLVER.BASE_LR", "0.002",
  "SOLVER.IMS_PER_BATCH", "8",
  "DATALOADER.NUM_INSTANCE", "2",
  "DATALOADER.NUM_WORKERS", "0",
  "SOLVER.LOG_PERIOD", "30",
  "SOLVER.EVAL_PERIOD", "5",
  "SOLVER.CHECKPOINT_PERIOD", "5",
  "TEST.IMS_PER_BATCH", "16",
  "INPUT.PADDING", "0",
  "INPUT.RE_PROB", "0.0"
)

$HfBase = @(
  "MODEL.HF_BRANCH", "True",
  "MODEL.HF_MASK_BRANCH", "True",
  "MODEL.HF_ATTENTION_MASK_BRANCH", "False",
  "MODEL.HF_MASK_STRATEGY", "frequency",
  "MODEL.HF_MASK_RATIO", "0.50",
  "MODEL.HF_MASK_GRID", "[21, 21]",
  "MODEL.HF_ID_WEIGHT", "0.05",
  "MODEL.HF_TRIPLET_WEIGHT", "0.05",
  "MODEL.HF_EXTRA_WEIGHT", "0.05",
  "MODEL.HF_CONSISTENCY_WEIGHT", "0.03",
  "MODEL.HF_CONSISTENCY_DETACH", "True",
  "MODEL.HF_RELIABILITY_MIN_SCALE", "0.25",
  "MODEL.HF_RELIABILITY_GATE_MODE", "off",
  "MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT", "0.0",
  "MODEL.HF_REGION_ROT_TEXTURE_MODE", "off",
  "MODEL.HF_IDENTITY_RELIABILITY_MODE", "off",
  "MODEL.HF_RELIABILITY_PERSISTENCE_MODE", "off"
)

$ObjectBase = @(
  "MODEL.HF_OBJECT_MASK_DIR", $MaskRoot,
  "MODEL.HF_OBJECT_MASK_MISSING_POLICY", "ones",
  "MODEL.HF_OBJECT_INNER_ERODE", "1",
  "MODEL.HF_OBJECT_EDGE_WEIGHT", "0.50",
  "MODEL.HF_OBJECT_OUTSIDE_PENALTY", "1.00"
)

$Variants = @(
  @{
    Name = "hfa_no_rw"
    Opts = @("MODEL.HF_RELIABILITY_WEIGHTING", "False", "MODEL.HF_OBJECT_MASK_MODE", "off")
  },
  @{
    Name = "hfa_rw_old"
    Opts = @("MODEL.HF_RELIABILITY_WEIGHTING", "True", "MODEL.HF_RELIABILITY_SCORE_MODE", "sqrt_area_x_connectivity", "MODEL.HF_OBJECT_MASK_MODE", "off")
  },
  @{
    Name = "sam_mask_only_fallback"
    Opts = @("MODEL.HF_RELIABILITY_WEIGHTING", "False", "MODEL.HF_OBJECT_MASK_MODE", "mask_only") + $ObjectBase
  },
  @{
    Name = "sam_old_reliability_fallback"
    Opts = @("MODEL.HF_RELIABILITY_WEIGHTING", "True", "MODEL.HF_RELIABILITY_SCORE_MODE", "sqrt_area_x_connectivity", "MODEL.HF_OBJECT_MASK_MODE", "old_reliability") + $ObjectBase
  },
  @{
    Name = "sam_region_aware_fallback"
    Opts = @("MODEL.HF_RELIABILITY_WEIGHTING", "True", "MODEL.HF_RELIABILITY_SCORE_MODE", "object_region_aware", "MODEL.HF_OBJECT_MASK_MODE", "region_aware") + $ObjectBase
  }
)

function Write-Summary {
  $SummaryScript = @'
import json
from pathlib import Path
base = Path(r"D:\Fruit_reid_transformer\outputs\RotTrans\wogan_object_aware_hfa_rw_local")
rows = []
for path in sorted(base.glob("*_eval_e10.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["results"]["normal"]
    rows.append((path.stem.replace("_eval_e10", ""), metrics["mAP"] * 100, metrics["rank1"] * 100, metrics["mINP"] * 100))
with (base / "summary.tsv").open("w", encoding="utf-8") as handle:
    handle.write("method\tmAP\tRank-1\tmINP\n")
    for name, map_, rank1, minp in rows:
        handle.write(f"{name}\t{map_:.2f}\t{rank1:.2f}\t{minp:.2f}\n")
print((base / "summary.tsv").read_text(encoding="utf-8"))
'@
  $SummaryScript | & $Python -
}

Push-Location (Join-Path $Repo "third_party\RotTrans")
try {
  foreach ($Variant in $Variants) {
    $Out = Join-Path $BaseOut $Variant.Name
    $VariantOpts = Expand-OptArray $Variant.Opts
    New-Item -ItemType Directory -Force -Path $Out | Out-Null

    if (-not (Test-Path (Join-Path $Out "transformer_10.pth"))) {
      Write-Host "===== TRAIN $($Variant.Name) START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
      Invoke-NativeLogged -LogPath (Join-Path $Out "run_console.log") -Exe $Python train.py --config_file $Config @Common @HfBase @VariantOpts OUTPUT_DIR $Out
    } else {
      Write-Host "===== SKIP TRAIN existing $($Variant.Name) ====="
    }

    $Json = Join-Path $BaseOut "$($Variant.Name)_eval_e10.json"
    if (-not (Test-Path $Json)) {
      Write-Host "===== EVAL $($Variant.Name) START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
      Push-Location $Repo
      try {
        Invoke-NativeLogged -LogPath (Join-Path $BaseOut "$($Variant.Name)_eval_e10.log") -Exe $Python `
          (Join-Path $Repo "scripts\eval_transformer_manifest.py") `
          --framework rottrans `
          --repo-root $Repo `
          --config-file $Config `
          --manifest $Manifest `
          --weight (Join-Path $Out "transformer_10.pth") `
          --pretrain $Pretrain `
          --out $Json `
          DATASETS.NAMES apple_manifest_reid `
          DATASETS.ROOT_DIR (Join-Path $Repo "data") `
          DATASETS.SPLIT_FILE $Manifest `
          DATASETS.EVAL_SPLIT normal `
          MODEL.DEVICE_ID "'0'" `
          TEST.IMS_PER_BATCH 16 `
          INPUT.PADDING 0 `
          INPUT.RE_PROB 0.0 `
          MODEL.HF_BRANCH False `
          MODEL.HF_MASK_BRANCH False
      } finally {
        Pop-Location
      }
    } else {
      Write-Host "===== SKIP EVAL existing $($Variant.Name) ====="
    }
    Write-Summary
  }
} finally {
  Pop-Location
}

Write-Summary

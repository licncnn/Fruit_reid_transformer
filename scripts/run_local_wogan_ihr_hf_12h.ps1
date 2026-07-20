$ErrorActionPreference = "Stop"

$Repo = "D:\Fruit_reid_transformer"
$Python = "D:\anaconda\envs\veggie_cuda\python.exe"
$Pretrain = Join-Path $Repo "weights\TransReID\jx_vit_base_p16_224-80ecf9dd.pth"
$Config = Join-Path $Repo "third_party\RotTrans\configs\Apple\vit_rottrans_hf_consistency_stride.yml"
$ImageRoot = Join-Path $Repo "data\wogan_merged_yolo_bbox_v1\images"
$SplitDir = Join-Path $Repo "data\wogan_merged_yolo_bbox_v1\splits"
$Manifest = Join-Path $SplitDir "wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_windows_deranged.json"
$BaseOut = Join-Path $Repo "outputs\RotTrans\wogan_ihr_hf_12h_local"
$ReuseOut = Join-Path $Repo "outputs\RotTrans\wogan_ihr_hf_quick_local\hf_reliability"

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

if (-not (Test-Path $Manifest)) {
  & $Python (Join-Path $Repo "scripts\build_wogan_manifest.py") `
    --root $ImageRoot `
    --out $Manifest `
    --seed 42 `
    --train-shots 2 `
    --gallery-shots 2 `
    --derange-gallery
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
  "TEST.IMS_PER_BATCH", "16"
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
  "MODEL.HF_RELIABILITY_WEIGHTING", "True",
  "MODEL.HF_RELIABILITY_SCORE_MODE", "sqrt_area_x_connectivity",
  "MODEL.HF_RELIABILITY_MIN_SCALE", "0.25",
  "MODEL.HF_RELIABILITY_GATE_MODE", "off",
  "MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT", "0.0",
  "MODEL.HF_REGION_ROT_TEXTURE_MODE", "off"
)

$Variants = @(
  @{ Name = "A1_hf_reliability_baseline"; Reuse = $ReuseOut; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "off") },
  @{ Name = "A2_resid_id_g010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.10") },
  @{ Name = "A3_resid_id_g020"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.20") },
  @{ Name = "A4_resid_id_g030"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.30") },
  @{ Name = "A5_interp_id_g010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "interpolate_identity", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.10") },
  @{ Name = "A6_interp_id_g020"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "interpolate_identity", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.20") },
  @{ Name = "B1_resid_cons_g010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "consistency_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.10") },
  @{ Name = "B2_resid_cons_g020"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "consistency_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.20") },
  @{ Name = "B3_interp_cons_g010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "consistency_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "interpolate_consistency", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.10") },
  @{ Name = "B4_interp_cons_g020"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "consistency_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "interpolate_consistency", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.20") },
  @{ Name = "C1_resid_id010_cons010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_consistency", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.10", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.10") },
  @{ Name = "C2_resid_id020_cons010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_consistency", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.20", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.10") },
  @{ Name = "C3_resid_id010_cons020"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "identity_consistency", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "residual", "MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA", "0.10", "MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA", "0.20") },
  @{ Name = "D1_weak_highlight_eta005"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "highlight_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "highlight_penalty", "MODEL.HF_HIGHLIGHT_PENALTY_ETA", "0.05") },
  @{ Name = "D2_weak_highlight_eta010"; Opts = @("MODEL.HF_IDENTITY_RELIABILITY_MODE", "highlight_only", "MODEL.HF_IDENTITY_RELIABILITY_COMBINE", "highlight_penalty", "MODEL.HF_HIGHLIGHT_PENALTY_ETA", "0.10") }
)

Push-Location (Join-Path $Repo "third_party\RotTrans")
try {
  foreach ($Variant in $Variants) {
    $Out = Join-Path $BaseOut $Variant.Name
    $VariantOpts = $Variant.Opts
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    if ($Variant.ContainsKey("Reuse") -and (Test-Path (Join-Path $Variant.Reuse "transformer_10.pth"))) {
      Copy-Item -Force (Join-Path $Variant.Reuse "transformer_10.pth") (Join-Path $Out "transformer_10.pth")
      Copy-Item -Force (Join-Path $Variant.Reuse "transformer_5.pth") (Join-Path $Out "transformer_5.pth") -ErrorAction SilentlyContinue
      Copy-Item -Force (Join-Path $Variant.Reuse "train_log.txt") (Join-Path $Out "train_log_reused.txt") -ErrorAction SilentlyContinue
      "reused from $($Variant.Reuse)" | Set-Content -Path (Join-Path $Out "REUSED.txt")
    }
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
          --batch-size 32 `
          --device-id 0 `
          --out $Json `
          DATASETS.NAMES apple_manifest_reid `
          DATASETS.ROOT_DIR (Join-Path $Repo "data") `
          DATASETS.SPLIT_FILE $Manifest `
          DATASETS.EVAL_SPLIT normal `
          @HfBase @VariantOpts
      } finally {
        Pop-Location
      }
    }
    $SummaryScript = @'
import json
from pathlib import Path
base = Path(r"D:\Fruit_reid_transformer\outputs\RotTrans\wogan_ihr_hf_12h_local")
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
} finally {
  Pop-Location
}

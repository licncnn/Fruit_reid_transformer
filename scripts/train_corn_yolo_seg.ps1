param(
    [string]$Data = "data/corn_yolo_seg_dataset/data.yaml",
    [string]$Model = "yolo11n-seg.pt",
    [int]$ImgSize = 640,
    [int]$Epochs = 100,
    [int]$Batch = 8,
    [string]$Device = "0",
    [string]$Project = "runs/corn_yolo_seg",
    [string]$Name = "kernel_husk_yolo11n_seg_v1"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Data)) {
    throw "YOLO-seg data.yaml not found: $Data. Run scripts/export_corn_yolo_seg_dataset.py first."
}

python -c "import ultralytics; print('ultralytics', ultralytics.__version__)"

yolo segment train `
    model=$Model `
    data=$Data `
    imgsz=$ImgSize `
    epochs=$Epochs `
    batch=$Batch `
    device=$Device `
    project=$Project `
    name=$Name `
    patience=30 `
    workers=4 `
    cache=False

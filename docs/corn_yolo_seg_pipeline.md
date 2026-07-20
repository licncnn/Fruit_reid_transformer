# Corn YOLO-Seg Pipeline

This pipeline trains a dedicated corn segmentation model for two classes:

- `kernel`: visible corn kernel area
- `husk`: husk, leaf, and outer sheath area

The intended ReID inputs are generated consistently:

- train `kernel-only`, test `kernel-only`
- train `kernel+husk`, test `kernel+husk`

## 1. Prepare Annotation Candidates

Default single-corn crops:

```powershell
python scripts/annotate_corn_yolo_seg.py `
  --input-root data/corn_yolo_box_reid_rotated_v1/images_crop `
  --limit 200 `
  --shuffle `
  --auto-prelabel `
  --make-half-split `
  --init-only
```

This creates:

- `data/corn_yolo_seg_annotations/corn_seg_annotations.jsonl`
- `data/corn_yolo_seg_annotations/splits/manual_half`
- `data/corn_yolo_seg_annotations/splits/auto_half`

## 2. Manual Annotation

```powershell
python scripts/annotate_corn_yolo_seg.py `
  --input-root data/corn_yolo_box_reid_rotated_v1/images_crop `
  --limit 200 `
  --shuffle `
  --auto-prelabel
```

Keys:

- `1`: select `kernel`
- `2`: select `husk`
- left click: add polygon point
- `c` or Enter: close/save current polygon
- `u`: undo current point
- `d`: delete last polygon
- `a`: append auto prelabels
- `r`: replace current polygons with auto prelabels
- `s`: skip current image
- `n` or Right: next image
- `p` or Left or Backspace: previous image
- `q` or Esc: save and quit

Returning to a previous image reloads saved polygons from JSONL.

## 3. Export YOLO-Seg Dataset

```powershell
python scripts/export_corn_yolo_seg_dataset.py `
  --annotation-path data/corn_yolo_seg_annotations/corn_seg_annotations.jsonl `
  --export-root data/corn_yolo_seg_dataset `
  --val-ratio 0.2
```

## 4. Train YOLO-Seg

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_corn_yolo_seg.ps1 `
  -Data data/corn_yolo_seg_dataset/data.yaml `
  -Model yolo11n-seg.pt `
  -ImgSize 640 `
  -Epochs 100 `
  -Batch 8 `
  -Device 0
```

The best checkpoint is usually:

```text
runs/corn_yolo_seg/kernel_husk_yolo11n_seg_v1/weights/best.pt
```

## 5. Build ReID Inputs

```powershell
python scripts/build_corn_yolo_seg_reid_dataset.py `
  --input-root data/corn_yolo_box_reid_rotated_v1/images_crop `
  --weights runs/corn_yolo_seg/kernel_husk_yolo11n_seg_v1/weights/best.pt `
  --out-root data/corn_yolo_seg_reid_v1
```

Outputs:

- `data/corn_yolo_seg_reid_v1/kernel_only/images/<cornID>/...jpg`
- `data/corn_yolo_seg_reid_v1/kernel_husk/images/<cornID>/...jpg`
- `data/corn_yolo_seg_reid_v1/masks/kernel/<cornID>/...png`
- `data/corn_yolo_seg_reid_v1/masks/husk/<cornID>/...png`
- `data/corn_yolo_seg_reid_v1/overlays/<cornID>/...jpg`

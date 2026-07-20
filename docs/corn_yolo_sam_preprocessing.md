# Corn YOLO + SAM Preprocessing

This utility splits paired corn package photos into one ReID folder per corn ID.

Input folders are expected to use pair names such as:

```text
C:\Users\Administrator\Desktop\组合玉米\corn13-14
```

The left detection is assigned to the first ID (`corn13`) and the right detection
to the second ID (`corn14`).

## Smoke Check

This mode only verifies folder structure and ID assignment. It does not produce
real SAM masks.

```powershell
python scripts\process_corn_yolo_sam.py `
  --out-root data\corn_yolo_sam_reid_box_smoke `
  --detector pair_split_fallback `
  --mask-backend box `
  --background white `
  --force
```

## Official YOLO + SAM Run

Use this for ReID preprocessing once a corn detector and SAM checkpoint are
available.

```powershell
python scripts\process_corn_yolo_sam.py `
  --out-root data\corn_yolo_sam_reid `
  --detector yolo `
  --yolo-weights path\to\corn_yolo.pt `
  --mask-backend sam `
  --sam-checkpoint path\to\sam_vit_b_01ec64.pth `
  --sam-model-type vit_b `
  --background white `
  --force
```

Outputs:

```text
data\corn_yolo_sam_reid\
  images_sam_white\corn13\...
  images_crop\corn13\...
  masks\corn13\...
  overlays\corn13-14\...
  metadata.jsonl
  manifest_reid.json
```

Do not use `pair_split_fallback + box` results as official segmentation.
They are QA scaffolding only.

## Rotation-Assisted Box Annotation For Corn YOLO

Corn is rotation-sensitive and is often placed diagonally. The annotator therefore
estimates an upright angle for each new image, lets you fine-tune it with a slider
or keyboard shortcuts, and then lets you draw boxes on the upright view. It exports
YOLO labels on the rotated annotation images by default. SAM will handle the fine
mask later.

Initialize default left/right boxes and preview images:

```powershell
python scripts\annotate_corn_yolo_boxes.py --init-only
```

Open the interactive annotator:

```powershell
python scripts\annotate_corn_yolo_boxes.py
```

For diagonal packaged corn like the example photos, start with a fixed rotation
candidate so the image is already close to upright:

```powershell
python scripts\annotate_corn_yolo_boxes.py --default-rotation 35
```

If the direction is wrong, try:

```powershell
python scripts\annotate_corn_yolo_boxes.py --default-rotation -35
```

Controls:

```text
Z / X / C / V / B  jump to -45 / -30 / 0 / +30 / +45 degrees
A / D        rotate image -1 / +1 degree
Shift+A / D  rotate image -5 / +5 degrees
W / E        rotate image -15 / +15 degrees
angle slider fine tune rotation from -90 to +90 degrees
T            run automatic upright rotation again
0            reset rotation angle to 0
1 / 2        select left or right box
mouse drag   redraw selected box on the rotated upright view
Enter        save and go next
R            reset boxes on the current rotated view
Backspace    go previous
Q or Esc      quit and export current labels
```

Outputs:

```text
data\corn_yolo_annotations\corn_box_annotations.jsonl
data\corn_yolo_annotations\previews\
data\corn_yolo_detector_dataset\
  data.yaml
  images\train\
  images\val\
  labels\train\
  labels\val\
```

The JSON records keep both coordinate systems:

```text
boxes_xyxy          projected boxes on the original image
rotation_degrees    angle used to make the corn upright
rotated_boxes_xyxy  boxes drawn on the rotated annotation view
```

By default, `data\corn_yolo_detector_dataset` uses the rotated annotation view
(`--export-mode rotated`). Use `--export-mode original` only if you explicitly
want YOLO labels on the unrotated source images.

Train a first corn detector after annotation:

```powershell
yolo detect train `
  model=yolo11n.pt `
  data=data\corn_yolo_detector_dataset\data.yaml `
  epochs=80 `
  imgsz=960 `
  batch=4
```

The trained detector is typically saved under:

```text
runs\detect\train\weights\best.pt
```

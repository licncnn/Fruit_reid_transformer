# Corn SAM vs YOLO-seg Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare whether prompt-based SAM can match or beat the trained corn YOLO-seg model on the user's manually annotated YOLO-box crop dataset.

**Architecture:** Use the existing `corn_yolo_visible_merged_v5_dataset` train/val split. Train labels are used only to select SAM prompt/postprocess variants; val labels are used for fair metrics and visual comparison against YOLO-seg v5.

**Tech Stack:** Python, PIL, OpenCV, NumPy, Ultralytics YOLO, Meta Segment Anything.

---

### Task 1: Build Evaluation Script

**Files:**
- Create: `scripts/evaluate_corn_sam_vs_yoloseg.py`

- [ ] **Step 1: Load YOLO-format segmentation labels**

Implement a parser that maps normalized YOLO polygons back to binary masks at the original image size.

- [ ] **Step 2: Implement prediction variants**

Compare these methods:

- `yoloseg-v5`: trained YOLO-seg model.
- `sam-box`: SAM with only the whole crop box.
- `sam-box-center`: SAM with crop box plus center positive point.
- `sam-multipoint`: SAM with crop box, center/upper/lower positive points, corner negative points.
- `sam-prior`: same SAM candidates, selected with a train-derived coverage prior and component-quality score.

- [ ] **Step 3: Compute metrics**

For train and val separately compute IoU, Dice, precision, recall, predicted mask coverage, and runtime per image.

- [ ] **Step 4: Generate visual boards**

Create:

- `val_random_compare.jpg`
- `val_yoloseg_better.jpg`
- `val_sam_better.jpg`
- `val_low_iou_cases.jpg`

Each tile should show original, ground truth, YOLO-seg, and SAM variants.

### Task 2: Run on 4090

**Files:**
- Use: `scripts/evaluate_corn_sam_vs_yoloseg.py`
- Use: `data/corn_yolo_visible_merged_v5_dataset`
- Use: `runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v5_merged_img960/weights/best.pt`
- Use: `sam_vit_b_01ec64.pth`

- [ ] **Step 1: Sync inputs to `/root/fruit_reid_transformer` on 4090**

- [ ] **Step 2: Run evaluation**

Run with CUDA:

```bash
python scripts/evaluate_corn_sam_vs_yoloseg.py \
  --dataset-root data/corn_yolo_visible_merged_v5_dataset \
  --yoloseg-weights runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v5_merged_img960/weights/best.pt \
  --sam-checkpoint /root/sam_vit_b_01ec64.pth \
  --out-dir outputs/analysis/corn_sam_vs_yoloseg_v1 \
  --device cuda
```

- [ ] **Step 3: Pull results back locally**

Copy the output directory to `outputs/analysis/corn_sam_vs_yoloseg_v1_4090`.

### Task 3: Report

**Files:**
- Read: `outputs/analysis/corn_sam_vs_yoloseg_v1_4090/metrics_summary.json`
- Read: visual boards in the same directory.

- [ ] **Step 1: Compare quality**

Report whether SAM can match YOLO-seg on IoU/Dice and which cases it improves or fails.

- [ ] **Step 2: Compare speed**

Report per-image speed for YOLO-seg and each SAM variant.

- [ ] **Step 3: Write paper-facing conclusion**

Explain SAM as a useful annotation/prompt baseline and YOLO-seg as a faster, domain-specialized preprocessing module.

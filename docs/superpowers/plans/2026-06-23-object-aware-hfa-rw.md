# Object-aware HFA-RW Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Wogan object-aware high-frequency reliability experiments that penalize high-frequency responses outside the fruit body.

**Architecture:** Add optional object-mask support to RotTrans HFA training. Use a generated mask manifest keyed by image basename and train-time image tensors to build object/inner/edge/outside grid masks. Keep the old HFA-RW path unchanged unless `MODEL.HF_OBJECT_MASK_MODE` is enabled.

**Tech Stack:** Python, PyTorch, OpenCV/Pillow, optional SAM mask generation, existing RotTrans training scripts.

---

### Task 1: Add Config And Utility Functions

**Files:**
- Modify: `third_party/RotTrans/config/defaults.py`
- Modify: `third_party/RotTrans/processor/processor.py`
- Test: `tests/test_rottrans_object_aware_hf_reliability.py`

- [ ] Add config keys: `HF_OBJECT_MASK_MODE`, `HF_OBJECT_MASK_DIR`, `HF_OBJECT_INNER_ERODE`, `HF_OBJECT_EDGE_DILATE`, `HF_OBJECT_EDGE_WEIGHT`, `HF_OBJECT_OUTSIDE_PENALTY`.
- [ ] Add grid helpers to derive object, inner, edge, outside masks from an object mask batch.
- [ ] Add score mode `object_region_aware` that multiplies old reliability by region distribution.
- [ ] Run focused tests.

### Task 2: Make Dataloader Preserve Full Image Paths

**Files:**
- Modify: `third_party/RotTrans/datasets/bases.py`
- Modify: `third_party/RotTrans/datasets/make_dataloader.py`

- [ ] Return full image paths from `ImageDataset.__getitem__` instead of basename.
- [ ] Keep evaluation code compatible with strings.
- [ ] Verify one local dataloader smoke test by launching a short train/eval dry run.

### Task 3: Generate Wogan Object Masks

**Files:**
- Create: `scripts/generate_wogan_object_masks.py`

- [ ] Read all images under `data/wogan_merged_yolo_bbox_v1/images`.
- [ ] Try SAM if installed and weights are provided; otherwise use deterministic foreground segmentation as development fallback.
- [ ] Save binary masks under `data/wogan_merged_yolo_bbox_v1/object_masks`.
- [ ] Save `mask_manifest.json` with image path, mask path, method, and coverage ratio.

### Task 4: Add Local Experiment Script

**Files:**
- Create: `scripts/run_local_wogan_object_aware_hfa_rw.ps1`

- [ ] Run five variants: HFA-NoRW, HFA-RW, SAM-mask only, SAM-old, SAM-region.
- [ ] Use Wogan 2gallery/rest-query manifest first, seed 42, 10 epochs.
- [ ] Write `summary.tsv` with mAP, Rank-1, mINP.

### Task 5: Verify And Summarize

**Files:**
- Create/Update outputs under `outputs/RotTrans/wogan_object_aware_hfa_rw_local`

- [ ] Run unit tests.
- [ ] Generate masks for Wogan.
- [ ] Launch local background experiment.
- [ ] Report running state and expected completion time.

## Self Review

The plan covers the requested A/B/C variants and keeps old HFA-RW reproducible. The only practical risk is SAM availability; the mask generator explicitly records whether a mask came from SAM or fallback so reported results can be filtered to SAM-only later.

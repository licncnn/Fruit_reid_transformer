# RotTrans High-Frequency Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a small RotTrans + AdaFreq-inspired high-frequency training branch for apple ReID.

**Architecture:** Keep RotTrans inference unchanged. During training only, derive a Gaussian high-pass image from each normalized RGB batch, run the same RotTrans model on RGB and high-frequency images, then optimize RGB loss + weighted high-frequency ID/triplet loss + weighted feature consistency loss.

**Tech Stack:** PyTorch, RotTrans, FFT-based high-pass preprocessing, existing apple350 normal-train/hard-eval protocol.

---

### Task 1: Add Config Flags

**Files:**
- Modify: `third_party/RotTrans/config/defaults.py`

- [ ] Add `MODEL.HF_BRANCH`, `MODEL.HF_ID_WEIGHT`, `MODEL.HF_CONSISTENCY_WEIGHT`, `MODEL.HF_CONSISTENCY_DETACH`, and `MODEL.HF_FILTER_D`.
- [ ] Keep defaults disabled so existing RotTrans experiments remain unchanged.
- [ ] Verify config merge with `python third_party/RotTrans/train.py --config_file ... MODEL.HF_BRANCH True SOLVER.MAX_EPOCHS 1`.

### Task 2: Add High-Frequency Batch Utility

**Files:**
- Create: `third_party/RotTrans/processor/high_frequency.py`

- [ ] Implement `build_high_frequency_batch(images, mean, std, filter_d)` using `torch.fft`.
- [ ] Denormalize RGB to `[0, 1]`, convert to grayscale, apply Gaussian high-pass filter, min-max normalize per image, repeat to 3 channels, then normalize with the same mean/std.
- [ ] Keep the output on the same device as the input tensor.

### Task 3: Wire Training Branch

**Files:**
- Modify: `third_party/RotTrans/processor/processor.py`

- [ ] Import `torch.nn.functional as F` and `build_high_frequency_batch`.
- [ ] Add helper functions for primary feature extraction and normalized MSE consistency.
- [ ] In `do_train`, when `cfg.MODEL.HF_BRANCH` is true, compute `hf_img`, run `model(hf_img, ...)`, and add:
  - `cfg.MODEL.HF_ID_WEIGHT * loss_fn(hf_score, hf_feat, target, target_cam)`
  - `cfg.MODEL.HF_CONSISTENCY_WEIGHT * consistency(feat, hf_feat)`
- [ ] Keep validation/inference unchanged.

### Task 4: Add Apple Experiment Config

**Files:**
- Create: `third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml`

- [ ] Copy the normal apple RotTrans config.
- [ ] Enable `MODEL.HF_BRANCH: True`.
- [ ] Use normal apple train/test split only.
- [ ] Write output to `outputs/RotTrans/apple350_vit_rottrans_hf_consistency_b8_e20`.

### Task 5: Verify and Run

**Files:**
- Output: `outputs/RotTrans/apple350_vit_rottrans_hf_consistency_b8_smoke`
- Output: `outputs/RotTrans/apple350_vit_rottrans_hf_consistency_b8_e20`

- [ ] Run a 1-epoch smoke train to verify forward/backward/checkpoint/eval.
- [ ] Run 20 epochs if smoke passes.
- [ ] Evaluate the trained weight on normal, hard, and mixed manifest splits.
- [ ] Compare against BoT, TransReID, RotTrans, and AdaFreq.

### Self-Review

- Scope is focused on one training-time augmentation/regularization experiment.
- Existing RotTrans inference remains unchanged.
- Existing configs remain disabled by default.
- Hard samples remain evaluation-only, not training data.

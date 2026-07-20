# Masked High-Frequency RotTrans Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and test an OFJS-lite masked high-frequency auxiliary branch for RotTrans on Panda ID70 self-removal.

**Architecture:** Keep RotTrans unchanged at inference. During training, optionally replace the full FFT high-frequency image with a patch-energy masked high-frequency image, then feed that masked image into the existing weak auxiliary branch.

**Tech Stack:** Python, PyTorch, yacs config, pytest, remote bash script for server2.

---

### Task 1: Add Mask Construction Tests

**Files:**
- Create: `tests/test_rottrans_high_frequency.py`
- Modify: none

- [ ] **Step 1: Write failing tests**

Add tests that expect `build_patch_energy_mask` and masked high-frequency output to exist.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rottrans_high_frequency.py -q`

Expected: import failure or missing function failure before implementation.

### Task 2: Implement Masked High-Frequency Builder

**Files:**
- Modify: `third_party/RotTrans/processor/high_frequency.py`

- [ ] **Step 1: Add `build_patch_energy_mask`**

Pool high-frequency magnitude to a configurable grid and keep the top-k patch cells per sample.

- [ ] **Step 2: Add masked mode to `build_high_frequency_batch`**

Accept `mask_ratio` and `mask_grid`. If `mask_ratio` is not set, keep current behavior. If set, apply an upsampled mask to the high-frequency image before normalization.

- [ ] **Step 3: Run high-frequency tests**

Run: `python -m pytest tests/test_rottrans_high_frequency.py -q`

Expected: pass.

### Task 3: Wire Config Into Training

**Files:**
- Modify: `third_party/RotTrans/config/defaults.py`
- Modify: `third_party/RotTrans/processor/processor.py`

- [ ] **Step 1: Add config defaults**

Add `MODEL.HF_MASK_BRANCH`, `MODEL.HF_MASK_RATIO`, and `MODEL.HF_MASK_GRID`.

- [ ] **Step 2: Pass mask config from processor**

When `HF_BRANCH` is enabled, call `build_high_frequency_batch` with mask values only when `HF_MASK_BRANCH` is true.

- [ ] **Step 3: Run local tests**

Run: `python -m pytest tests/test_rottrans_high_frequency.py tests/test_build_wildlife_manifest.py tests/test_eval_transformer_self_removal_manifest.py -q`

Expected: pass.

### Task 4: Add Server2 Run Script

**Files:**
- Create: `scripts/remote/run_server2_rottrans_masked_hf_panda_id70_self.sh`

- [ ] **Step 1: Create run script**

Use server2 repo path, Panda ID70 self-removal manifest, masked HF config overrides, 20 epochs, and a distinct output directory.

- [ ] **Step 2: Sync files to server2**

Copy changed local files to `/root/Fruit_reid_transformer` on `8.154.31.94`.

- [ ] **Step 3: Launch training**

Run the new script with `nohup` or background execution so the experiment continues after disconnect.

### Task 5: Evaluate Results

**Files:**
- No local code changes required.

- [ ] **Step 1: Check training log**

Inspect the server2 output log for epoch-level metrics and errors.

- [ ] **Step 2: Run self-removal evaluator**

Evaluate `transformer_20.pth` with `scripts/eval_transformer_self_removal_manifest.py`.

- [ ] **Step 3: Compare with baselines**

Compare masked fusion against pure RotTrans, AdaFreq, and naive fusion.

# Frequency-First Weak-Attention RotTrans Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add weak-attention and union high-frequency mask strategies, then run the first Panda parameter-sensitivity experiments.

**Architecture:** Extend `third_party/RotTrans/processor/high_frequency.py` with strategy-specific mask builders. Keep the processor interface config-driven so experiments only change command-line overrides. Use the existing self-removal evaluator for all reported metrics.

**Tech Stack:** Python, PyTorch, yacs config, RotTrans training scripts, pytest.

---

### Task 1: Add Mask Strategies

**Files:**
- Modify: `third_party/RotTrans/processor/high_frequency.py`
- Modify: `third_party/RotTrans/processor/processor.py`
- Modify: `third_party/RotTrans/config/defaults.py`
- Modify: `third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml`
- Test: `tests/test_rottrans_high_frequency.py`

- [ ] Add `HF_MASK_STRATEGY` and `HF_ATTENTION_GAMMA` config keys.
- [ ] Add attention normalization for patch attention maps.
- [ ] Add `soft_attention` mask: `energy * (1 + gamma * attention)`.
- [ ] Add `union` mask: top frequency patches plus top attention patches.
- [ ] Preserve existing `frequency` and `attention_first` behavior.
- [ ] Add unit tests for soft attention and union selection.
- [ ] Run `python -m pytest tests/test_rottrans_high_frequency.py -q`.

### Task 2: Sync Code To 4090 Server

**Files:**
- Copy local modified RotTrans files to `/root/Fruit_reid_transformer`.

- [ ] Upload changed code files through SSH/SFTP.
- [ ] Verify server imports the updated module.
- [ ] Run the high-frequency unit tests on the server if pytest is available.

### Task 3: Run Stage 1 Ratio Experiments

**Files:**
- Create remote run script under `/root/Fruit_reid_transformer/outputs/RotTrans/panda_ratio_stage1_4090/run_stage1.sh`.

- [ ] Run ratio `0.15`, `0.35`, and `0.50` for 20 epochs.
- [ ] Reuse existing ratio `0.25` results from `panda_ipanda50_id70_rottrans_masked_hf_b16_lr2e3_e30_4090`.
- [ ] Evaluate checkpoints `10`, `15`, and `20` with `scripts/eval_transformer_self_removal_manifest.py`.
- [ ] Save each result JSON in its experiment output directory.

### Task 4: Summarize Sensitivity

**Files:**
- Create: `outputs/RotTrans/panda_ratio_stage1_4090/summary.json`

- [ ] Parse self-removal JSON files.
- [ ] Produce a compact table with best epoch per ratio.
- [ ] Compare against the current ratio `0.25` baseline.
- [ ] Decide whether Stage 2 should use `0.25`, `0.35`, or another ratio.

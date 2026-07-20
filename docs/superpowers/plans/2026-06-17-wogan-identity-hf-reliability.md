# Wogan Identity-Aware HF Reliability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and quickly test identity-aware high-frequency reliability variants on the local Wogan dataset.

**Architecture:** Extend the existing RotTrans high-frequency auxiliary branch with sample-level reliability terms that multiply the current area/connectivity score. The first run keeps inference unchanged and only changes training-time high-frequency loss scaling.

**Tech Stack:** PyTorch, RotTrans training scripts, Wogan manifest protocol.

---

### Task 1: Reliability Helpers

**Files:**
- Modify: `third_party/RotTrans/processor/processor.py`
- Modify: `third_party/RotTrans/config/defaults.py`
- Test: `tests/test_rottrans_identity_hf_reliability.py`

- [x] Add config switches for `HF_IDENTITY_RELIABILITY_MODE`, highlight thresholds, consistency noise, and identity fallback.
- [x] Add anti-highlight, mask consistency, identity-lite, and reliability-combination helpers.
- [x] Verify the helpers with a small torch-only test runner in the `veggie_cuda` environment.

### Task 2: Training Integration

**Files:**
- Modify: `third_party/RotTrans/processor/processor.py`

- [x] Request high-frequency masks when identity reliability mode is enabled.
- [x] Multiply the base high-frequency reliability by enabled A/B/C terms.
- [x] Keep inference and main branch loss unchanged.

### Task 3: Local Wogan Quick Run

**Files:**
- Create: `scripts/run_local_wogan_ihr_hf_quick.ps1`

- [ ] Build local Wogan `2train/2gallery/rest-query` manifest if missing.
- [ ] Train `HF no region`, `HF reliability`, `IHR highlight`, `IHR consistency`, and `IHR identity-lite` for 10 epochs.
- [ ] Evaluate each checkpoint and write a compact TSV summary.

# Wogan HF Reliability Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the missing Wogan `2train/2gallery/restquery` experiments needed to support HF reliability as the main method.

**Architecture:** Reuse the existing RotTrans/AdaFreq training and manifest evaluation scripts. Add one small RotTrans config switch for reliability-score formula ablations while preserving the old default formula.

**Tech Stack:** Bash remote queues, Python manifest/eval scripts, RotTrans/AdaFreq, PyTorch, yacs config.

---

### Task 1: Reliability Formula Switch

**Files:**
- Modify: `third_party/RotTrans/config/defaults.py`
- Modify: `third_party/RotTrans/processor/processor.py`
- Test: `tests/test_rottrans_hf_loss_weights.py`

- [x] **Step 1: Add failing tests**

Add tests that call `_frequency_reliability_weights(..., score_mode="area")`, `"connectivity"`, and `"area_x_connectivity"`.

- [x] **Step 2: Verify RED on 4090**

Run:

```bash
cd /root/Fruit_reid_transformer
source /root/fruit_reid_venv_cloud/bin/activate
python -m pytest tests/test_rottrans_hf_loss_weights.py::test_frequency_reliability_score_mode_can_isolate_area_and_connectivity -q
```

Expected: FAIL with unexpected keyword argument `score_mode`.

- [x] **Step 3: Implement the config switch**

Add `MODEL.HF_RELIABILITY_SCORE_MODE`, defaulting to `sqrt_area_x_connectivity`, and branch the reliability calculation.

- [x] **Step 4: Verify GREEN on 4090**

Run:

```bash
cd /root/Fruit_reid_transformer
source /root/fruit_reid_venv_cloud/bin/activate
python -m pytest tests/test_rottrans_hf_loss_weights.py -q
```

Expected: all tests pass.

### Task 2: 4090 Main Wogan Queue

**Files:**
- Create: `scripts/remote/run_4090_wogan_hf_reliability_ablation_stage17.sh`

- [ ] **Step 1: Ensure split**

Build `wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_linux_deranged.json` if missing.

- [ ] **Step 2: Run missing internal methods for seeds 1234, 2027, 3407**

Run:

```text
HF no region
rotation reliability only
dual reliability
```

Reuse existing `RotTrans`, `AdaFreq`, and `HF reliability only` outputs from `wogan_followup_blur_split_4090/split_2train_2gallery_restquery`.

- [ ] **Step 3: Run `HF_MASK_RATIO` sweep**

Run HF reliability with:

```text
HF_MASK_RATIO=0.25
HF_MASK_RATIO=0.75
```

The `0.50` setting is already the main HF reliability run.

- [ ] **Step 4: Write summaries**

Write:

```text
wogan_2train_2gallery_stage17_seed_rows.tsv
wogan_2train_2gallery_stage17_mean_std.tsv
wogan_hf_mask_ratio_stage17_seed_rows.tsv
wogan_hf_mask_ratio_stage17_mean_std.tsv
```

### Task 3: 3090 Parameter Wogan Queue

**Files:**
- Create: `scripts/remote/run_3090_wogan_hf_reliability_param_stage17.sh`

- [ ] **Step 1: Sync code and split**

Copy code changes to 3090 and ensure the same 2train/2gallery manifest exists.

- [ ] **Step 2: Run `min_scale` representative sweep**

Run seed `2027`:

```text
HF_RELIABILITY_MIN_SCALE=0.00
HF_RELIABILITY_MIN_SCALE=0.50
HF_RELIABILITY_MIN_SCALE=1.00
```

The `0.25` setting is already the main method.

- [ ] **Step 3: Run reliability formula representative sweep**

Run seed `2027`:

```text
HF_RELIABILITY_SCORE_MODE=area
HF_RELIABILITY_SCORE_MODE=connectivity
HF_RELIABILITY_SCORE_MODE=area_x_connectivity
```

The default `sqrt_area_x_connectivity` is already the main method.

- [ ] **Step 4: Run HF loss-weight representative sweep**

Run seed `2027`:

```text
HF_ID/TRIPLET/EXTRA=0.03
HF_ID/TRIPLET/EXTRA=0.10
```

The `0.05` setting is already the main method.

- [ ] **Step 5: Write parameter summary**

Write:

```text
wogan_param_stage17_rows.tsv
wogan_param_stage17_summary.tsv
```

### Task 4: Monitoring

**Files:**
- Remote logs under `outputs/RotTrans/*stage17*`

- [ ] **Step 1: Confirm both GPUs are active**

Run `nvidia-smi` on both servers after queue start.

- [ ] **Step 2: Record expected completion**

4090 target: main ablation first, then ratio sweep. 3090 target: representative parameter sweeps.

- [ ] **Step 3: Summarize when asked**

Report full tables first, then explain whether HF reliability beats HF no region and whether the stability claim holds.

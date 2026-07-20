# Corn SAM-White Self-Removal Experiment Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run corn ReID self-removal experiments on SAM-white images for RotTrans, AdaFreq, HFA-RW, and HFA-RW+C_dark.

**Architecture:** Use the folder name under `data/玉米dataset` as the corn identity, upload the dataset to ASCII remote path `/root/Fruit_reid_transformer/data/corn91_dataset/images`, generate SAM masks, build foreground-white images, then train/evaluate only the self-removal protocol. Reuse existing RotTrans/AdaFreq training scripts and existing C_dark blind-spot reliability implementation.

**Tech Stack:** Python, Bash, Paramiko, SAM vit_b, RotTrans, AdaFreq.

---

### Task 1: Build Corn Manifests

**Files:**
- Create: `scripts/build_corn_open_set_self_removal_manifest.py`

- [ ] Generate ID-disjoint split with `63` train IDs, `14` validation IDs, and `14` test IDs.
- [ ] Use folder names such as `corn13` as `pid`; do not parse IDs from filenames.
- [ ] Produce query=gallery self-removal manifests.
- [ ] Verify the test split has `70` query/gallery images from `14` IDs when every ID has five images.

### Task 2: Build Remote Experiment Script

**Files:**
- Create: `scripts/remote/run_corn_sam_white_selfremoval_stage1.sh`

- [ ] Generate SAM masks with `generate_manifest_sam_masks.py` and full-image box prompt plus centerfix.
- [ ] Build `foreground-white` preprocessed images using `build_wogan_sam_preprocessed_dataset.py`.
- [ ] Train/evaluate `SAM-white + RotTrans`.
- [ ] Train/evaluate `SAM-white + AdaFreq`.
- [ ] Train/evaluate `SAM-white + HFA-RW`.
- [ ] Train/evaluate `SAM-white + HFA-RW + C_dark gamma=0.10`.
- [ ] Train/evaluate `SAM-white + HFA-RW + C_dark gamma=0.30`.

### Task 3: Launch on 3090 and 4090

**Files:**
- Create: `scripts/local_private/run_remote_corn_sam_white_selfremoval_stage1.py`

- [ ] Upload the corn dataset to both servers under ASCII paths.
- [ ] Upload the new scripts and supporting manifest/SAM/eval scripts.
- [ ] Compile-check uploaded Python files remotely.
- [ ] Launch 4090 with `rottrans adafreq hfa_rw`.
- [ ] Launch 3090 with `cdark` and gamma values `0.10 0.30`.

### Task 4: Runtime Estimate

- [ ] SAM preprocessing: about `10-30` minutes per server for 455 images if SAM checkpoint is available, longer if checkpoint must download.
- [ ] Single-seed five-method run split across two GPUs: about `1.5-3` hours.
- [ ] Three-seed full run: about `5-8` hours.

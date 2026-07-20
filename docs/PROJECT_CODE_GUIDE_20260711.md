# 果蔬 ReID 项目代码讲解指南

更新时间：2026-07-11

本文用于快速熟悉 `D:\REID_code_proj` 归档后的项目结构，以及向老师讲解代码主线。

## 1. 项目总入口

归档目录：

```text
D:\REID_code_proj
```

建议从下面几个文件开始看：

```text
00_START_HERE_20260710.txt
README_20260710.md
EXPORT_MANIFEST_20260710.tsv
PROJECT_CODE_GUIDE_20260711.md
```

其中 `EXPORT_MANIFEST_20260710.tsv` 记录每个归档文件从原始工作区的哪个位置复制过来，方便追溯。

## 2. 目录结构说明

### 2.1 datasets

```text
D:\REID_code_proj\datasets
  apple\
  wogan\
  corn\
```

这里放论文用到的数据集。

`datasets\apple`：

- `raw_apple350`：苹果原始数据。
- `mixed_reid`：苹果 mixed 混合输入，用于 self-removal 实验。

`datasets\wogan`：

- `yolo_raw_bbox`：沃柑 YOLO/raw bbox 处理后的 ReID 输入。
- 其中包含 `images`、`object_masks`、`splits` 等，沃柑主实验主要使用这里。

`datasets\corn`：

- `raw_reid`：玉米原始 ReID 数据。
- `yolo_box_crop`：只用 YOLO box 裁剪后的玉米输入，不做分割。
- `yolo_seg_white`：YOLO-box 定位后，再用 YOLO-seg 分割并白底化的玉米输入。
- `yolo_box_training_dataset`：玉米 YOLO box 训练数据。
- `yolo_seg_training_dataset`：玉米 YOLO-seg 训练数据。
- `yolo_seg_annotations`：玉米分割标注源文件。

论文中最重要的玉米输入版本是：

```text
datasets\corn\yolo_box_crop
datasets\corn\yolo_seg_white
```

前者用于“不使用分割”的对照，后者用于“分割后输入”的主实验。

### 2.2 code

```text
D:\REID_code_proj\code
  core\
  third_party\
  paper_visualization_scripts\
```

`code\core` 是本项目自己写的脚本：

- `scripts`：数据集构建、训练调度、评估、后处理、可视化等脚本。
- `tools`：人工标注工具，例如沃柑暗斑标注。
- `docs`：项目说明和计划文档。
- `tests`：少量测试脚本。

`code\third_party` 是 baseline 工程：

- `TransReID`：普通 ViT/TransReID baseline。
- `RotTrans`：RotTrans baseline，同时也是 HFA-RW 的主要改造位置。
- `AdaFreq`：频域注意力 baseline。
- `EDITOR`：Object-ReID / EDITOR 对比方法。
- `fast-reid`：用于部分传统 ReID baseline 和权重。

注意：虽然很多 HFA-RW 结果历史上放在 `outputs\RotTrans`，但算法意义上 HFA-RW 是在 RotTrans/TransReID 主干上增加高频分支和可靠性权重，不等于普通 RotTrans。

`code\paper_visualization_scripts` 是单独整理出来的论文图脚本：

- `paper_figures`：论文成图，例如 OASCH 流程图、corn60 检索案例、Lab/HSV 图。
- `diagnostics`：颜色分支、沃柑色素区域、高频图等诊断图。
- `segmentation_quality`：玉米 YOLO-seg / SAM / YOLO-box 质量可视化。

### 2.3 models

```text
D:\REID_code_proj\models
  pretrained\
  yolo_base\
  yolo_trained\
  reid_checkpoints\
```

`pretrained`：

- TransReID / ViT / fast-reid 等预训练权重。

`yolo_base`：

- `yolo11n.pt`
- `yolo11n-seg.pt`
- `yolo26n.pt`

`yolo_trained`：

- `corn_yolo_box_from_visible_v3_cuda`：玉米 YOLO-box 检测模型。
- `corn_yolo_seg_visible_v5_merged_img960`：玉米 YOLO-seg 分割模型。

`reid_checkpoints`：

- 已经训练出的 ReID 模型权重，包括 TransReID、RotTrans、AdaFreq、HFA、EDITOR 等。

### 2.4 results

```text
D:\REID_code_proj\results
  reid\
  reports\
  visualizations\
  source_selected\
```

`results\reid` 已按算法拆分：

```text
TransReID
RotTrans
AdaFreq
HFA_NoRW
HFA_RW
HFA_RW_Color
OASCH
ViT_Plain
EDITOR
Summary_Mixed
```

这比原始 `outputs\RotTrans` 更适合讲论文，因为不会让人误以为所有方法都是 RotTrans。

`results\reports`：

- 汇总表、seed 结果表、均值方差表。

`results\visualizations`：

- 论文图和关键诊断图。

`results\source_selected`：

- 选中的原始结果目录快照，用于追溯结果来源。

## 3. 整体实验流程

项目主线可以按下面顺序讲：

```text
原始果蔬图像
  ↓
预处理
  - 苹果：mixed 输入
  - 沃柑：YOLO/raw bbox 或 SAM-white
  - 玉米：YOLO-box crop 或 YOLO-box + YOLO-seg white
  ↓
构建 ReID manifest
  ↓
训练/测试 baseline
  - TransReID
  - RotTrans
  - AdaFreq
  - EDITOR
  ↓
训练/测试本文方法
  - HFA-NoRW
  - HFA-RW
  ↓
颜色/空间颜色后处理
  - C_deltaE / CCR
  - OASCH
  ↓
输出 mAP / Rank-1 / mINP、可视化案例和消融表
```

## 4. 核心算法位置

### 4.1 HFA-RW 高频可靠性方法

HFA-RW 的核心代码在：

```text
code\third_party\RotTrans\processor\high_frequency.py
code\third_party\RotTrans\processor\processor.py
code\third_party\RotTrans\config\defaults.py
code\third_party\RotTrans\configs\Apple\vit_rottrans_hf_consistency_stride.yml
```

对应原始工作区：

```text
D:\Fruit_reid_transformer\third_party\RotTrans\processor\high_frequency.py
D:\Fruit_reid_transformer\third_party\RotTrans\processor\processor.py
```

关键函数：

- `build_high_frequency_batch`：从原图构造高频输入图。
- `build_patch_energy_mask`：根据高频能量选择 patch 区域。
- `_frequency_reliability_weights`：根据高频区域面积、连通性等计算可靠性。
- `_reliability_loss_scale_from_cfg`：将可靠性图转换为高频分支 loss 权重。

HFA-RW 的核心思想：

```text
主分支学习整体图像特征
+ 高频分支学习纹理/边缘等局部高频线索
+ 可靠性权重抑制不稳定高频区域
```

HFA-NoRW 和 HFA-RW 的区别：

- HFA-NoRW：有高频辅助分支，但不使用 reliability weighting。
- HFA-RW：在高频辅助分支上加入可靠性权重，降低无效/不稳定高频区域对训练的干扰。

### 4.2 RotTrans / TransReID 主干

主干网络位置：

```text
code\third_party\RotTrans\model\make_model.py
code\third_party\RotTrans\model\backbones\vit_pytorch.py
```

重要点：

- backbone 是 `vit_base_patch16_224_TransReID`。
- RotTrans 在 TransReID 基础上加入 patch shuffle / rotation 相关结构。
- HFA-RW 使用这个 RotTrans/TransReID 风格的 ViT 主干，再叠加高频辅助训练。

因此，“TransReID backbone”和“RotTrans 主干”不是完全冲突的说法：

```text
底层 Transformer 类型：TransReID ViT
训练结构/增强方式：RotTrans
本文增强：HFA 高频分支 + reliability weighting
```

### 4.3 C_deltaE / CCR 颜色分支

颜色分支代码主要在：

```text
code\third_party\RotTrans\processor\high_frequency.py
code\third_party\RotTrans\processor\processor.py
```

关键函数：

- `build_pigment_dark_nonhf_map`：暗色/局部变暗 cue。
- `build_pigment_chromatic_map`：Lab/HSV 风格的综合色差 cue。
- `build_pigment_map_batch`：按配置生成 C_dark、C_deltaE、CCR 等颜色可靠性图。
- `_combine_pigment_hf_reliability`：将颜色图与 HFA 高频可靠性进行 blind-spot 融合。

基本逻辑：

```text
C_deltaE 不是直接训练一个新网络分支，
而是在训练阶段构造颜色可靠性图，
再把颜色可靠性作为高频分支的互补区域权重。
```

典型配置项：

```text
MODEL.HF_PIGMENT_RELIABILITY_MODE blind_spot
MODEL.HF_PIGMENT_MAP_MODE deltae_nonhf_clean
MODEL.HF_PIGMENT_BLUR_KERNEL 33
MODEL.HF_PIGMENT_RELIABILITY_GAMMA 0.10 / 0.30
```

### 4.4 OASCH 目标对齐空间颜色直方图

OASCH 代码在：

```text
code\core\scripts\posthoc_spatial_color_self_removal.py
```

对应论文第五章。

OASCH 不是训练阶段方法，而是推理阶段后处理重排序方法。

核心流程：

```text
YOLO-seg mask
  ↓
PCA 估计目标主轴
  ↓
沿目标主轴划分 1x3 条带或 2x3 网格
  ↓
每个区域统计 Lab/HSV 颜色直方图
  ↓
计算颜色距离
  ↓
考虑 180° 翻转匹配
  ↓
D_final = D_HFA + alpha * D_color
```

关键函数：

- `aligned_coordinates`：根据 mask 中前景像素做 PCA 主轴对齐。
- `aligned_hist_feature`：在目标坐标系下做空间颜色直方图。
- `flip_cosine_dist`：同时比较正向和 180° 翻转方向。
- `candidate_refine_fusion`：将颜色距离融合到 HFA 距离。

适用场景：

- 对玉米这种长条形、方向结构明显的目标有效。
- 对沃柑、苹果等近圆形目标，PCA 主轴不稳定，收益有限。

### 4.5 玉米 YOLO-box / YOLO-seg 预处理

玉米预处理相关代码：

```text
code\core\scripts\train_corn_yolo_box_from_visible_v3.py
code\core\scripts\train_corn_yolo_visible_v5_merged.py
code\core\scripts\annotate_corn_yolo_boxes.py
code\core\scripts\annotate_corn_yolo_seg.py
code\core\scripts\build_corn_yolo_box_seg_full_dataset.py
code\core\scripts\build_corn_yolo_seg_reid_dataset.py
code\core\scripts\corn_yolo_seg_utils.py
```

逻辑：

```text
组合玉米原图
  ↓
YOLO-box 定位单根玉米
  ↓
YOLO-seg 分割玉米可见主体
  ↓
背景置白
  ↓
生成 ReID 输入：corn_yoloseg_white
```

论文中要强调：

- YOLO-seg 是 OASCH 稳定工作的前提。
- 如果没有干净前景 mask，PCA 主轴会受背景、塑料袋边缘、旁边玉米干扰。
- SAM 对简单果体可以使用，但玉米真空包装反光、遮挡和多目标情况下不够稳定，因此训练专用 YOLO-seg 更适合批量预处理。

## 5. 常用运行命令

下面命令主要在 4090/3090 Linux 服务器运行。

### 5.1 玉米 YOLO-seg white，HFA-NoRW / HFA-RW

```bash
cd /root/Fruit_reid_transformer

OUT=/root/Fruit_reid_transformer/outputs/RotTrans/corn_yoloseg_hfa_3seed_4090
mkdir -p "$OUT"

nohup bash -lc "cd /root/Fruit_reid_transformer && \
METHODS='hfa_norw hfa_rw' \
SEEDS='2027 1234 777' \
EPOCH=20 \
RUN_COLOR_VIS=0 \
BASE_OUT='$OUT' \
bash scripts/remote/run_corn_yoloseg_selfremoval_stage55.sh" \
> "$OUT/nohup.log" 2>&1 &
```

脚本位置：

```text
code\core\scripts\remote\run_corn_yoloseg_selfremoval_stage55.sh
```

输入数据：

```text
data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/corn_visible_white/images
data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/masks/corn_visible
```

### 5.2 玉米 YOLO-box crop，不使用分割

```bash
cd /root/Fruit_reid_transformer

OUT=/root/Fruit_reid_transformer/outputs/RotTrans/corn_yolobox_hfa_3seed_4090
mkdir -p "$OUT"

nohup bash -lc "cd /root/Fruit_reid_transformer && \
METHODS='hfa_norw hfa_rw' \
SEEDS='2027 1234 777' \
EPOCH=20 \
RUN_COLOR_VIS=0 \
BASE_OUT='$OUT' \
bash scripts/remote/run_corn_yolobox_selfremoval_stage56.sh" \
> "$OUT/nohup.log" 2>&1 &
```

脚本位置：

```text
code\core\scripts\remote\run_corn_yolobox_selfremoval_stage56.sh
```

### 5.3 沃柑 YOLO/raw bbox，HFA-NoRW / HFA-RW

```bash
cd /root/Fruit_reid_transformer

OUT=/root/Fruit_reid_transformer/outputs/RotTrans/wogan_hfa_raw_selfremoval_stage62_4090
mkdir -p "$OUT"

nohup bash -lc "cd /root/Fruit_reid_transformer && \
METHODS='hfa_norw hfa_rw' \
SEEDS='222 333 777 999 2026' \
MAX_EPOCHS=20 \
BASE_OUT='$OUT' \
bash scripts/remote/run_wogan_hfa_raw_selfremoval_stage62.sh" \
> "$OUT/nohup.log" 2>&1 &
```

脚本位置：

```text
code\core\scripts\remote\run_wogan_hfa_raw_selfremoval_stage62.sh
```

### 5.4 OASCH 后处理

OASCH 不是重新训练模型，而是读取已训练模型权重，提取 HFA 特征，再做颜色距离融合。

核心脚本：

```text
code\core\scripts\posthoc_spatial_color_self_removal.py
```

常见运行方式在下面脚本里：

```text
code\core\scripts\remote\run_color_spatial_stage61_4090.sh
code\core\scripts\remote\run_spatial_color_stage65_4090.sh
```

讲解时可以概括为：

```bash
python scripts/posthoc_spatial_color_self_removal.py \
  --framework rottrans \
  --config-file <HFA config> \
  --manifest <test manifest> \
  --weight <trained HFA checkpoint> \
  --pretrain <pretrain weight> \
  --mask-root <YOLO-seg mask dir> \
  --out-dir <OASCH output dir> \
  --schemes aligned_flip \
  --aligned-stripes 3 \
  --alphas 0.05,0.10,0.20
```

### 5.5 评估单个 checkpoint

通用评估脚本：

```text
code\core\scripts\eval_transformer_self_removal_manifest.py
```

用途：

- 读取训练好的 `transformer_20.pth`。
- 按 manifest 构造 query/gallery。
- 输出 mAP、Rank-1、mINP。

典型命令结构：

```bash
python scripts/eval_transformer_self_removal_manifest.py \
  --framework rottrans \
  --repo-root /root/Fruit_reid_transformer \
  --config-file third_party/RotTrans/configs/Apple/vit_rottrans_hf_consistency_stride.yml \
  --manifest <test_manifest.json> \
  --split normal \
  --weight <checkpoint.pth> \
  --pretrain weights/TransReID/jx_vit_base_p16_224-80ecf9dd.pth \
  --batch-size 96 \
  --device-id 0 \
  --out <result.json>
```

## 6. 给老师讲代码时的推荐顺序

建议不要从所有脚本开始讲。可以按下面顺序：

1. 先讲 `datasets`：苹果、沃柑、玉米三类数据，各自有哪些输入版本。
2. 再讲 `third_party`：TransReID、RotTrans、AdaFreq、EDITOR 是对比方法。
3. 讲为什么 HFA-RW 放在 `RotTrans` 里：因为它复用了 RotTrans 的 ViT 主干和训练框架。
4. 打开 `processor/high_frequency.py`：讲高频图怎么构造。
5. 打开 `processor/processor.py`：讲高频分支怎样参与训练，RW 怎样影响 loss。
6. 打开 `posthoc_spatial_color_self_removal.py`：讲 OASCH 是推理阶段颜色重排序，不改变模型训练。
7. 打开 `scripts/remote/run_*.sh`：讲实验是如何批量跑 seed 和方法的。
8. 最后看 `results/reports` 和 `results/reid`：讲实验结果如何保存和统计。

## 7. 一句话总结代码主线

本项目是在 TransReID/RotTrans 的 ViT ReID 框架上，针对果蔬表面纹理和颜色差异设计了两类增强：训练阶段的 HFA-RW 高频可靠性分支，以及推理阶段的 OASCH 目标对齐空间颜色直方图；同时通过 YOLO-box 和 YOLO-seg 为玉米这类包装复杂、方向敏感的目标提供更稳定的前景输入。


from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

# 创建整个项目的默认配置树。训练时先读取这里，再依次被 YAML 和命令行参数覆盖。
_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
# MODEL 分组保存骨干网络、损失结构以及 HFA-RW 相关开关。
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'resnet50'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''
_C.MODEL.RESUME_PATH = '' 

# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' , 'self' , 'finetune'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'

# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no' # 中心损失

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0

# --------------------------- HFA-RW 核心参数 ---------------------------
# HF_BRANCH 是高频辅助分支总开关；关闭时，后续高频参数不会进入主训练流程。
_C.MODEL.HF_BRANCH = False
# 高频分支身份分类损失的权重。
_C.MODEL.HF_ID_WEIGHT = 0.3
# 负数表示沿用 HF_ID_WEIGHT，而不是给损失乘以负权重。
_C.MODEL.HF_TRIPLET_WEIGHT = -1.0
_C.MODEL.HF_EXTRA_WEIGHT = -1.0
# 主分支与高频分支特征一致性损失的固定系数。
_C.MODEL.HF_CONSISTENCY_WEIGHT = 0.1
# True 表示把主分支特征作为停止梯度的学习目标。
_C.MODEL.HF_CONSISTENCY_DETACH = True
# HFA-NoRW 与 HFA-RW 的核心区别：是否根据高频空间结构缩放辅助损失。
_C.MODEL.HF_RELIABILITY_WEIGHTING = False
_C.MODEL.HF_RELIABILITY_SCORE_MODE = "sqrt_area_x_connectivity"
_C.MODEL.HF_RELIABILITY_MIN_SCALE = 0.25
_C.MODEL.HF_RELIABILITY_GATE_MODE = "off"
_C.MODEL.HF_RELIABILITY_GATE_THRESHOLD = 0.30
_C.MODEL.HF_RELIABILITY_GATE_QUANTILE = 0.10
_C.MODEL.HF_RELIABILITY_MULTISCALE_GRIDS = [7, 14, 21]
_C.MODEL.HF_RELIABILITY_MULTISCALE_WEIGHTS = [0.5, 0.3, 0.2]

# ---------------------- 高频可靠性扩展实验参数 ----------------------
# 以下持久性、目标掩码、身份难度和区域旋转参数默认关闭，
# 属于后续探索功能，不应自动视为论文基础 HFA-RW 的组成部分。
_C.MODEL.HF_RELIABILITY_PERSISTENCE_MODE = "off"
_C.MODEL.HF_RELIABILITY_PERSISTENCE_AUG = "noise"
_C.MODEL.HF_RELIABILITY_PERSISTENCE_NOISE_STD = 0.03
_C.MODEL.HF_RELIABILITY_PERSISTENCE_GAMMA = 0.10
_C.MODEL.HF_RELIABILITY_PERSISTENCE_CROP_SCALE = 0.90
_C.MODEL.HF_OBJECT_MASK_MODE = "off"
_C.MODEL.HF_OBJECT_MASK_DIR = ""
_C.MODEL.HF_OBJECT_MASK_MISSING_POLICY = "ones"
_C.MODEL.HF_OBJECT_INNER_ERODE = 1
_C.MODEL.HF_OBJECT_EDGE_WEIGHT = 0.50
_C.MODEL.HF_OBJECT_OUTSIDE_PENALTY = 1.00
_C.MODEL.HF_IDENTITY_RELIABILITY_MODE = "off"
_C.MODEL.HF_IDENTITY_RELIABILITY_COMBINE = "product"
_C.MODEL.HF_IDENTITY_RELIABILITY_ID_GAMMA = 0.10
_C.MODEL.HF_IDENTITY_RELIABILITY_CONS_GAMMA = 0.10
_C.MODEL.HF_HIGHLIGHT_PENALTY_ETA = 0.10
_C.MODEL.HF_HIGHLIGHT_VALUE_THRESHOLD = 0.90
_C.MODEL.HF_HIGHLIGHT_SATURATION_THRESHOLD = 0.12
_C.MODEL.HF_CONSISTENCY_AUG_NOISE_STD = 0.03
_C.MODEL.HF_IDENTITY_RELIABILITY_FALLBACK = 0.25
_C.MODEL.HF_DIFFICULTY_WEIGHTING = False
_C.MODEL.HF_DIFFICULTY_MODE = "ce_minmax"
_C.MODEL.EASY_PROTECT_DISTILL_WEIGHT = 0.0
_C.MODEL.EASY_PROTECT_TEACHER_PATH = ""
_C.MODEL.EASY_PROTECT_MODE = "ce_below_mean"
_C.MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT = 0.0
_C.MODEL.HF_REGION_ROT_CONSISTENCY_DETACH = True
_C.MODEL.HF_REGION_ROT_VALID_MASK = False
_C.MODEL.HF_REGION_ROT_ADAPTIVE = False
_C.MODEL.HF_REGION_ROT_HARD_SAMPLE_MODE = "off"
_C.MODEL.HF_REGION_ROT_WARMUP_MODE = "constant"
_C.MODEL.HF_REGION_ROT_WARMUP_START_EPOCH = 1
_C.MODEL.HF_REGION_ROT_WARMUP_END_EPOCH = 1
_C.MODEL.HF_REGION_ROT_TEXTURE_MODE = "off"
_C.MODEL.HF_REGION_ROT_TEXTURE_RETENTION_THRESH = 0.75
_C.MODEL.HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH = 0.20
_C.MODEL.HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY = True

# ------------------------ 高频图像构造参数 ------------------------
# 高斯高通滤波尺度，传给 high_frequency.py 中的频域滤波公式。
_C.MODEL.HF_FILTER_D = 70.0
# 是否将 Top-r 块级掩码真正应用于高频分支输入。
_C.MODEL.HF_MASK_BRANCH = False
# Top-r 保留比例；只有相关分支打开后才会产生作用。
_C.MODEL.HF_MASK_RATIO = 0.25
# 高频筛选和连通性计算使用的块级网格尺寸。
_C.MODEL.HF_MASK_GRID = [21, 21]
_C.MODEL.HF_ATTENTION_MASK_BRANCH = False
_C.MODEL.HF_ATTENTION_KEEP_RATIO = 0.70
_C.MODEL.HF_MASK_STRATEGY = 'frequency'
_C.MODEL.HF_ATTENTION_GAMMA = 0.2
_C.MODEL.HF_AUX_MAP_MODE = "high_frequency"
_C.MODEL.HF_PIGMENT_BLUR_KERNEL = 31
_C.MODEL.HF_PIGMENT_DARK_WEIGHT = 0.70
_C.MODEL.HF_PIGMENT_LIGHT_WEIGHT = 0.00
_C.MODEL.HF_PIGMENT_COLOR_WEIGHT = 0.30
_C.MODEL.HF_PIGMENT_MIX_WEIGHT = 0.30
_C.MODEL.HF_PIGMENT_MAP_MODE = "residual"
_C.MODEL.HF_PIGMENT_BLACKHAT_KERNEL = 15
_C.MODEL.HF_PIGMENT_CLEAN_INNER_ERODE = 0
_C.MODEL.HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS = False
_C.MODEL.HF_PIGMENT_HIGHLIGHT_VALUE_THRESHOLD = 0.92
_C.MODEL.HF_PIGMENT_HIGHLIGHT_SATURATION_THRESHOLD = 0.30
_C.MODEL.HF_PIGMENT_RELIABILITY_MODE = "off"
_C.MODEL.HF_PIGMENT_RELIABILITY_GAMMA = 0.10
_C.MODEL.HF_PIGMENT_RELIABILITY_TOPK_RATIO = 0.10

_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = False
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = False
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False

# Transformer 基础设置：随机深度、Dropout、骨干类型和 Patch 滑动步长。
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0
_C.MODEL.TRANSFORMER_TYPE = 'None'
_C.MODEL.STRIDE_SIZE = [16, 16]

# JPM 是基线模型的局部特征结构，不是 HFA-RW 新增的高频分支。
_C.MODEL.JPM = False
_C.MODEL.SHIFT_NUM = 5
_C.MODEL.SHUFFLE_GROUP = 2
_C.MODEL.DEVIDE_LENGTH = 4
_C.MODEL.RE_ARRANGE = True
_C.MODEL.JPM_ROTATION = True

# SIE 用于注入相机或视角侧信息；果蔬实验通常关闭这两个开关。
_C.MODEL.SIE_COE = 3.0
_C.MODEL.SIE_CAMERA = False
_C.MODEL.SIE_VIEW = False

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
# INPUT 分组定义图像尺寸、数据增强和归一化方式。
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [384, 128]
# Size of the image during test
_C.INPUT.SIZE_TEST = [384, 128]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
# DATASETS 分组决定数据集实现、根目录、身份划分文件和评估划分。
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('market1501')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('../data')
_C.DATASETS.SPLIT_FILE = ''
_C.DATASETS.EVAL_SPLIT = 'test'
_C.DATASETS.SUPPORT_PER_ID = 1
_C.DATASETS.QUERY_SEED = 42


# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
# DATALOADER 分组控制读取线程和批次身份采样方式。
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'softmax'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
# SOLVER 分组控制优化器、学习率、训练轮数、随机种子和保存/验证周期。
_C.SOLVER = CN()
# Name of optimizer
_C.SOLVER.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.MAX_EPOCHS = 100
_C.SOLVER.START_EPOCH = 1
# Base learning rate
_C.SOLVER.BASE_LR = 3e-4
# Whether using larger learning rate for fc layer
_C.SOLVER.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.BIAS_LR_FACTOR = 1
# Factor of learning bias
_C.SOLVER.SEED = 1234
# Momentum
_C.SOLVER.MOMENTUM = 0.9
# Margin of triplet loss
_C.SOLVER.MARGIN = 0.3
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.WEIGHT_DECAY = 0.0005
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.0005

# decay rate of learning rate
_C.SOLVER.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STEPS = (40, 70)
# warm up factor
_C.SOLVER.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.WARMUP_EPOCHS = 5
# method of warm up, option: 'constant','linear'
_C.SOLVER.WARMUP_METHOD = "linear"

_C.SOLVER.COSINE_MARGIN = 0.5
_C.SOLVER.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.EVAL_PERIOD = 10
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch
_C.SOLVER.IMS_PER_BATCH = 64

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

# TEST 分组控制推理批大小、测试权重、特征归一化和传统重排序开关。
_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'True','False'
_C.TEST.RE_RANKING = False
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'

# Name for saving the distmat after testing.
_C.TEST.DIST_MAT = "dist_mat.npy"
# Whether calculate the eval score option: 'True', 'False'
_C.TEST.EVAL = False
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""

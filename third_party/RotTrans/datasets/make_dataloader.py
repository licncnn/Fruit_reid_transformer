import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from utils.detector import Rotation
from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing

from .prai1581 import PRAI1581
from .sampler import RandomIdentitySampler
from .uavhuman import UAVHuman
from .sampler_ddp import RandomIdentitySampler_DDP
import torch.distributed as dist
from .vrai import VRAI
from .uav_veid import UAVVeID
from .apple_reid import AppleReID
from .apple_manifest_reid import AppleManifestReID


# 数据集工厂：配置中的 DATASETS.NAMES 会作为键，选择对应的数据集解析类。
__factory = {
    'uavhuman': UAVHuman,
    'prai1581': PRAI1581,
    'vrai': VRAI,
    'uav_veid': UAVVeID,
    'apple_reid': AppleReID,
    'apple_manifest_reid': AppleManifestReID,

}

# 将 ImageDataset 逐张返回的样本整理成一个训练批次。
# 图像堆叠为 [批大小, 通道, 高, 宽]，身份/相机/视角标签转换为整型张量。
def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids, img_paths

# 整理验证批次。原始 camids 列表用于评估，camids_batch 张量用于模型前向。
def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

# 数据加载总入口：构建训练/验证图像变换，读取身份划分，选择采样器，
# 最终返回 train_loader、val_loader、查询图像数以及训练身份/相机/视角数量。
def make_dataloader(cfg):
    # 训练阶段包含缩放、边缘填充、随机裁剪、归一化和随机擦除。
    # 这些随机变换只用于训练，用来提高模型对位置变化和局部遮挡的适应能力。
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
        ])
    # 验证阶段不使用随机增强，确保同一模型重复评估时输入保持一致。
    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])
    num_workers = cfg.DATALOADER.NUM_WORKERS

    # 根据配置选择数据集类，并由划分文件生成 train/query/gallery 三组记录。
    dataset = __factory[cfg.DATASETS.NAMES](
        root=cfg.DATASETS.ROOT_DIR,
        split_file=cfg.DATASETS.SPLIT_FILE,
        eval_split=cfg.DATASETS.EVAL_SPLIT,
        support_per_id=cfg.DATASETS.SUPPORT_PER_ID,
        query_seed=cfg.DATASETS.QUERY_SEED,
    )

    # ImageDataset 在真正取样时读取图片，并应用上面定义的 transform 流水线。
    train_set = ImageDataset(dataset.train, train_transforms)
    # 使用验证变换重新包装训练集，便于无随机增强地提取训练图像特征。
    train_set_normal = ImageDataset(dataset.train, val_transforms)
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    # 三元组采样要求一个批次内同一身份出现多张图像，才能构造正样本对。
    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=True,
            )
        else:
            # 单GPU训练使用 RandomIdentitySampler，按 P 个身份 × K 张图像组成批次。
            train_loader = DataLoader(
                train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
                sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
                num_workers=num_workers, collate_fn=train_collate_fn
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        # 仅使用分类损失时可普通随机打乱，不强制每个身份在批次中重复出现。
        print('using softmax sampler')
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate_fn
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    # 将 query 放在前、gallery 放在后；评估器通过 len(dataset.query) 划分两部分。
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )

    train_loader_normal = DataLoader(
        train_set_normal, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    # num_query 用于评估时区分查询集和候选库；num_classes 决定身份分类头输出维度。
    return train_loader, train_loader_normal, val_loader, len(dataset.query), num_classes, cam_num, view_num

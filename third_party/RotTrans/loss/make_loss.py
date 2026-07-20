# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
import torch
import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss


# 损失函数工厂：根据采样器和配置组合身份分类损失、三元组损失和可选中心损失。
# 返回的 loss_func 同时供主分支使用，其 components 接口还会被 HFA 高频辅助损失复用。
def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    # 中心损失模块始终创建，但只有 IF_WITH_CENTER 打开并在训练循环加入时才产生贡献。
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    l1loss = torch.nn.SmoothL1Loss()
    # NO_MARGIN=True 使用软间隔三元组损失，否则使用 SOLVER.MARGIN 指定的固定间隔。
    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        if cfg.MODEL.NO_MARGIN:
            triplet = TripletLoss()
            print("using soft triplet loss for training")
        else:
            triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
            print("using triplet loss with margin:{}".format(cfg.SOLVER.MARGIN))
    else:
        print('expected METRIC_LOSS_TYPE should be triplet'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))


    # 标签平滑降低分类目标的绝对置信度，可缓解训练身份上的过拟合。
    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)

    # 对多个局部分支的损失或特征求平均，兼容 JPM 等多输出模型。
    def _mean_loss(losses):
        return sum(losses) / len(losses)

    # 将总损失拆成身份分类、三元组和额外一致性三部分。
    # HFA-RW 会分别读取这些分量，再乘以高频分支专用权重。
    def _softmax_triplet_components(score, feat, target, target_cam):
        if cfg.MODEL.METRIC_LOSS_TYPE != 'triplet':
            print('expected METRIC_LOSS_TYPE should be triplet'
                  'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))
            return None

        if cfg.MODEL.IF_LABELSMOOTH == 'on':
            id_loss_fn = xent
        else:
            id_loss_fn = F.cross_entropy

        # score 为列表时，score[0] 通常是全局分类结果，其余元素是局部分支结果。
        if isinstance(score, list):
            if len(score) > 1:
                branch_id_loss = _mean_loss([id_loss_fn(scor, target) for scor in score[1:]])
                id_loss = 0.5 * branch_id_loss + 0.5 * id_loss_fn(score[0], target)
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    extra_id_loss = id_loss.new_tensor(0.0)
                else:
                    mean_score = _mean_loss([scor for scor in score[1:]])
                    extra_id_loss = l1loss(score[0], mean_score)
            else:
                id_loss = id_loss_fn(score[0], target)
                extra_id_loss = id_loss.new_tensor(0.0)
        else:
            id_loss = id_loss_fn(score, target)
            extra_id_loss = id_loss.new_tensor(0.0)

        # feat 为列表时分别计算全局和局部三元组损失；单张量则只计算一次。
        if isinstance(feat, list):
            if len(feat) > 1:
                branch_tri_loss = _mean_loss([triplet(feats, target)[0] for feats in feat[1:]])
                tri_loss = branch_tri_loss + triplet(feat[0], target)[0]
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    extra_tri_loss = tri_loss.new_tensor(0.0)
                else:
                    mean_feat = _mean_loss([feats for feats in feat[1:]])
                    extra_tri_loss = l1loss(feat[0], mean_feat)
            else:
                tri_loss = triplet(feat[0], target)[0]
                extra_tri_loss = tri_loss.new_tensor(0.0)
        else:
            tri_loss = triplet(feat, target)[0]
            extra_tri_loss = tri_loss.new_tensor(0.0)

        return {
            'id': id_loss,
            'triplet': tri_loss,
            'extra': extra_id_loss + extra_tri_loss,
        }

    # 仅 softmax 采样时只返回普通交叉熵分类损失。
    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return F.cross_entropy(score, target)

    # 论文主训练通常使用 softmax_triplet，同时优化身份分类和特征距离。
    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target, target_cam):
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                components = _softmax_triplet_components(score, feat, target, target_cam)
                return cfg.MODEL.ID_LOSS_WEIGHT * components['id'] + \
                           cfg.MODEL.TRIPLET_LOSS_WEIGHT * components['triplet'] + components['extra']
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))
        # 暴露分量接口，使 processor.py 能对高频 ID/Triplet 损失分别加权。
        loss_func.components = _softmax_triplet_components

    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion



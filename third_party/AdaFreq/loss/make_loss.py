import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
import torch.nn as nn
import torch




def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    l1loss = torch.nn.SmoothL1Loss()
    try:
        rc_pos_weight = float(cfg.MODEL.RC_HF_POS_CONSISTENCY_WEIGHT)
    except AttributeError:
        rc_pos_weight = 0.0

    def positive_cosine_loss(features, target):
        if features.size(0) < 2:
            return features.sum() * 0.0
        norm_feat = F.normalize(features, dim=1)
        sim = torch.mm(norm_feat, norm_feat.t())
        same = target.view(-1, 1).eq(target.view(1, -1))
        eye = torch.eye(features.size(0), dtype=torch.bool, device=features.device)
        mask = same & (~eye)
        if not torch.any(mask):
            return features.sum() * 0.0
        return (1.0 - sim[mask]).mean()

    def remember_components(loss_func, id_loss, tri_loss, rc_pos, hf_scale=None):
        loss_func.last_components = {
            "id_loss": float(id_loss.detach().item()),
            "tri_loss": float(tri_loss.detach().item()),
            "rc_pos": float(rc_pos.detach().item()),
            "hf_scale": float(hf_scale.detach().item()) if hf_scale is not None else 1.0,
        }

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

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)

    if sampler == 'softmax':
        def loss_func(score, feat, target, hf_loss_scale=None):
            return F.cross_entropy(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target):
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    scale = hf_loss_scale.to(target.device).float() if hf_loss_scale is not None else None
                    if isinstance(score, list):
                        hf_id = xent(score[2], target)
                        if scale is not None:
                            hf_id = hf_id * scale
                        ID_LOSS = 0.5 * hf_id + 0.5 * xent(score[0], target)
                    else:
                        ID_LOSS = xent(score, target)

                    if isinstance(feat, list):
                            hf_tri = triplet(feat[2], target)[0]
                            if scale is not None:
                                hf_tri = hf_tri * scale
                            TRI_LOSS = 0.5 * hf_tri + 0.5 * triplet(feat[0], target)[0]
                    else:
                            TRI_LOSS = triplet(feat, target)[0]

                    RC_POS = ID_LOSS * 0.0
                    if isinstance(feat, list) and rc_pos_weight > 0:
                        RC_POS = positive_cosine_loss(feat[1], target)
                    total = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + \
                               cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS + rc_pos_weight * RC_POS
                    remember_components(loss_func, ID_LOSS, TRI_LOSS, RC_POS, scale)
                    return total
                else:

                    scale = hf_loss_scale.to(target.device).float() if hf_loss_scale is not None else None
                    if isinstance(score, list):

                        hf_id = F.cross_entropy(score[1], target)
                        if scale is not None:
                            hf_id = hf_id * scale
                        ID_LOSS = F.cross_entropy(score[0], target)*0.9 + hf_id*0.1


                    else:
                        ID_LOSS = F.cross_entropy(score, target)

                    if isinstance(feat, list):

                            feat_1 = feat[2][:, 1:]
                            feat_2 = feat[3][:, 1:]
                            L1_LOSS = 0
                            for i, (f_1, f_2) in enumerate(zip(feat_1, feat_2)):
                                L1_LOSS_TR = []
                                for i in range(f_1.size(0)):
                                    L1_LOSS_TR.append(l1loss(f_1[i], f_2[i]))
                                mean = sum(L1_LOSS_TR) / len(L1_LOSS_TR)
                                L1_LOSS += mean
                            hf_tri = triplet(feat[1], target)[0]
                            if scale is not None:
                                hf_tri = hf_tri * scale
                            TRI_LOSS = triplet(feat[0], target)[0]*0.7 + hf_tri*0.2 +L1_LOSS*0.1
                            RC_POS = feat[1].sum() * 0.0
                            if rc_pos_weight > 0:
                                RC_POS = positive_cosine_loss(feat[1], target)


                    else:
                            TRI_LOSS = triplet(feat, target)[0]
                            RC_POS = feat.sum() * 0.0

                    total = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS + rc_pos_weight * RC_POS
                    remember_components(loss_func, ID_LOSS, TRI_LOSS, RC_POS, scale)
                    return total
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion

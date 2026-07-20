import torch


# 根据配置为模型的可训练参数建立优化器。
# 每个参数可以拥有独立学习率和权重衰减，中心损失参数使用单独的 SGD 优化器。
def make_optimizer(cfg, model, center_criterion):
    params = []
    # named_parameters 同时返回参数名称和张量，便于识别偏置、分类层等特殊参数。
    for key, value in model.named_parameters():
        # requires_grad=False 表示参数被冻结，不参与反向传播和更新。
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        # 偏置参数可使用单独的学习率倍率和权重衰减。
        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        # 可选地让新建分类层使用两倍学习率，加快适应新的果蔬训练身份。
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2
                print('Using two times learning rate for fc ')

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    # 根据名称选择 SGD、AdamW 或其他 PyTorch 内置优化器。
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    # 即使当前关闭中心损失，也统一创建该优化器，保持训练函数接口不变。
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)

    return optimizer, optimizer_center

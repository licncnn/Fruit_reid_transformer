from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer # Adam、AdamW SGD
from solver.scheduler_factory import create_scheduler
from loss import make_loss
from processor import do_train
import random
import torch
import numpy as np
import os
import argparse
from config import cfg


# 固定 Python、NumPy 和 PyTorch 的随机状态，减少不同训练轮次之间的随机波动。
# 同时设置 CUDA/cuDNN 行为，使论文中的多随机种子实验具有较好的可重复性。
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed) # 相同种子的初始化尽量一致
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

# 训练程序总入口：读取 YAML 与命令行覆盖参数，构建数据、模型、损失和优化器，
# 最后将所有组件交给 processor.do_train 执行完整训练与周期性验证。
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )

    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER) # 命令行剩下的参数全部交给 opts   MODEL.HF_RELIABILITY_WEIGHTING True
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args() 

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN: #多GPU分布式训练
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    # 按配置文件中的数据集名称、划分文件和采样策略构建训练集与验证集。
    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    # 构建 TransReID/RotTrans 骨干。HFA-RW 不创建独立高频骨干，
    # 训练时主图像和高频图像会在 processor.py 中复用这里生成的同一个 model。
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    if cfg.MODEL.RESUME_PATH:
        model.load_param(cfg.MODEL.RESUME_PATH)

    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)

    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)

    scheduler = create_scheduler(cfg, optimizer)

    do_train(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,
        loss_func,
        num_query, args.local_rank
    )

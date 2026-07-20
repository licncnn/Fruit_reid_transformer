from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a TransReID-style model on one manifest split.")
    parser.add_argument("--framework", choices=("rottrans", "adafreq"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/home/bb/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)

    framework_dir = "RotTrans" if args.framework == "rottrans" else "AdaFreq"
    framework_root = args.repo_root / "third_party" / framework_dir
    sys.path.insert(0, str(framework_root.resolve()))

    from config import cfg
    from datasets.apple_manifest_reid import AppleManifestReID
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model
    from utils.metrics import R1_mAP_eval

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.DATASETS.SPLIT_FILE = str(args.manifest.resolve())
    cfg.DATASETS.EVAL_SPLIT = args.split
    cfg.TEST.IMS_PER_BATCH = args.batch_size
    cfg.freeze()

    dataset = AppleManifestReID(root="", split_file=str(args.manifest.resolve()), eval_split=args.split)
    model = make_model(cfg, num_class=dataset.num_train_pids, camera_num=dataset.num_train_cams, view_num=dataset.num_train_vids)
    model.load_param(str(args.weight))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    loader = torch.utils.data.DataLoader(
        ImageDataset(dataset.query + dataset.gallery, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )
    evaluator = R1_mAP_eval(len(dataset.query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()
    for img, pid, camid, camids, viewids, _paths in loader:
        img = img.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(img, cam_label=camids, view_label=viewids)
        evaluator.update((feat, pid, camid))

    cmc, mAP, mINP, _, _, _, _, _ = evaluator.compute()
    payload = {
        "framework": args.framework,
        "split": args.split,
        "manifest": str(args.manifest),
        "weight": str(args.weight),
        "num_train_ids": dataset.num_train_pids,
        "num_query": len(dataset.query),
        "num_gallery": len(dataset.gallery),
        "metrics": {
            "mAP": float(mAP),
            "mINP": float(mINP),
            "rank1": float(cmc[0]),
            "rank5": float(cmc[min(4, len(cmc) - 1)]),
            "rank10": float(cmc[min(9, len(cmc) - 1)]),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

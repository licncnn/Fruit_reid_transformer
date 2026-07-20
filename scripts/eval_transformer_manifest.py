from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a RotTrans/AdaFreq model on normal, hard, and mixed manifest splits."
    )
    parser.add_argument("--framework", choices=("rottrans", "adafreq"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Optional config overrides.")
    return parser.parse_args()


@torch.no_grad()
def evaluate_split(cfg, make_model, manifest: Path, split_name: str, args: argparse.Namespace) -> dict[str, float]:
    from datasets.apple_manifest_reid import AppleManifestReID
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from utils.metrics import R1_mAP_eval

    cfg.defrost()
    cfg.DATASETS.EVAL_SPLIT = split_name
    cfg.DATASETS.SPLIT_FILE = str(manifest.resolve())
    cfg.TEST.IMS_PER_BATCH = args.batch_size
    cfg.freeze()

    dataset = AppleManifestReID(root="", split_file=str(manifest.resolve()), eval_split=split_name)
    num_classes = args.num_classes if args.num_classes > 0 else dataset.num_train_pids
    model = make_model(cfg, num_class=num_classes, camera_num=dataset.num_train_cams, view_num=dataset.num_train_vids)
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
    val_set = ImageDataset(dataset.query + dataset.gallery, transform)
    loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )

    evaluator = R1_mAP_eval(len(dataset.query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()
    for img, pid, camid, camids, viewids, _ in loader:
        img = img.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(img, cam_label=camids, view_label=viewids)
        evaluator.update((feat, pid, camid))

    cmc, mAP, minp, _, _, _, _, _ = evaluator.compute()
    return {
        "num_query": len(dataset.query),
        "num_gallery": len(dataset.gallery),
        "num_query_ids": dataset.num_query_pids,
        "num_gallery_ids": dataset.num_gallery_pids,
        "mAP": float(mAP),
        "mINP": float(minp),
        "rank1": float(cmc[0]),
        "rank5": float(cmc[min(4, len(cmc) - 1)]),
        "rank10": float(cmc[min(9, len(cmc) - 1)]),
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)

    framework_dir = "RotTrans" if args.framework == "rottrans" else "AdaFreq"
    framework_root = args.repo_root / "third_party" / framework_dir
    sys.path.insert(0, str(framework_root.resolve()))

    from config import cfg
    from model import make_model

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.freeze()

    results = {}
    for split_name in ("normal", "hard", "mixed"):
        metrics = evaluate_split(cfg, make_model, args.manifest, split_name, args)
        results[split_name] = metrics
        print(
            "{split}: mAP={mAP:.2%} Rank-1={rank1:.2%} mINP={mINP:.2%} q={q} g={g}".format(
                split=split_name,
                mAP=metrics["mAP"],
                rank1=metrics["rank1"],
                mINP=metrics["mINP"],
                q=metrics["num_query"],
                g=metrics["num_gallery"],
            )
        )

    payload = {
        "config": {
            "framework": args.framework,
            "config_file": str(args.config_file),
            "manifest": str(args.manifest),
            "weight": str(args.weight),
            "pretrain": str(args.pretrain),
            "batch_size": args.batch_size,
            "num_classes": args.num_classes,
            "opts": args.opts,
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

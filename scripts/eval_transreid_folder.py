from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(value: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def scan_folder_per_id(data_root: Path) -> dict[str, list[Path]]:
    identities: dict[str, list[Path]] = {}
    for identity_dir in sorted([p for p in data_root.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
        images = [
            path
            for path in sorted(identity_dir.iterdir(), key=lambda p: natural_key(p.name))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if images:
            identities[identity_dir.name] = images
    if len(identities) < 2:
        raise RuntimeError(f"Need at least two identities under {data_root}")
    return identities


def build_protocol(
    identities: dict[str, list[Path]],
    *,
    seed: int,
    support_shots: int,
) -> tuple[list[tuple[Path, str, int]], list[tuple[Path, str, int]]]:
    rng = random.Random(seed)
    query: list[tuple[Path, str, int]] = []
    gallery: list[tuple[Path, str, int]] = []

    for identity, image_paths in identities.items():
        paths = list(image_paths)
        if len(paths) <= support_shots:
            continue
        rng.shuffle(paths)
        for path in paths[:support_shots]:
            gallery.append((path, identity, 1))
        for path in paths[support_shots:]:
            query.append((path, identity, 0))

    if not query or not gallery:
        raise RuntimeError("Protocol produced empty query/gallery sets")
    return query, gallery


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    samples: list[tuple[Path, str, int]],
    transform,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, list[str], list[str]]:
    features = []
    labels: list[str] = []
    paths: list[str] = []
    model.eval()

    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        images = []
        camids = []
        for image_path, label, camid in batch:
            image = Image.open(image_path).convert("RGB")
            images.append(transform(image))
            labels.append(label)
            paths.append(str(image_path))
            camids.append(camid)

        image_tensor = torch.stack(images, dim=0).to(device)
        cam_tensor = torch.tensor(camids, dtype=torch.long, device=device)
        view_tensor = torch.ones(len(batch), dtype=torch.long, device=device)
        feat = model(image_tensor, cam_label=cam_tensor, view_label=view_tensor)
        feat = F.normalize(feat, dim=1, p=2)
        features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0), labels, paths


def evaluate_retrieval(
    query_features: np.ndarray,
    query_labels: list[str],
    gallery_features: np.ndarray,
    gallery_labels: list[str],
    ranks: Iterable[int],
) -> dict[str, float]:
    qf = torch.tensor(query_features, dtype=torch.float32)
    gf = torch.tensor(gallery_features, dtype=torch.float32)
    dist = (
        torch.pow(qf, 2).sum(dim=1, keepdim=True)
        + torch.pow(gf, 2).sum(dim=1, keepdim=True).t()
        - 2 * qf @ gf.t()
    ).numpy()
    order = np.argsort(dist, axis=1)

    rank_values = sorted({int(rank) for rank in ranks if int(rank) > 0})
    hits = {rank: 0 for rank in rank_values}
    ap_sum = 0.0
    valid_queries = 0

    gallery_array = np.asarray(gallery_labels)
    for row_index, query_label in enumerate(query_labels):
        ranked_gallery_labels = gallery_array[order[row_index]]
        matches = (ranked_gallery_labels == query_label).astype(np.int32)
        if not np.any(matches):
            continue

        valid_queries += 1
        first_match = int(np.where(matches == 1)[0][0])
        for rank in rank_values:
            if first_match < rank:
                hits[rank] += 1

        cumulative = matches.cumsum()
        precision = cumulative / (np.arange(len(matches)) + 1.0)
        ap_sum += float((precision * matches).sum() / matches.sum())

    if valid_queries == 0:
        raise RuntimeError("No query identity appears in gallery")

    metrics = {
        "num_queries": float(valid_queries),
        "mAP": ap_sum / valid_queries,
    }
    for rank in rank_values:
        metrics[f"rank{rank}"] = hits[rank] / valid_queries
    return metrics


def aggregate(metrics_by_seed: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = [key for key in metrics_by_seed[0] if key != "num_queries"]
    out = {}
    for key in keys:
        values = np.asarray([metrics[key] for metrics in metrics_by_seed], dtype=np.float64)
        out[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a TransReID checkpoint on a folder-per-ID dataset.")
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--transreid-root", type=Path, default=Path("third_party/TransReID"))
    parser.add_argument("--num-classes", type=int, default=246)
    parser.add_argument("--camera-num", type=int, default=2)
    parser.add_argument("--view-num", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--support-shots", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 13, 21, 42, 77, 101, 123, 202, 3407])
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    transreid_root = args.transreid_root.resolve()
    sys.path.insert(0, str(transreid_root))

    from config import cfg
    from model import make_model

    cfg.merge_from_file(str(args.config_file))
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.TEST.IMS_PER_BATCH = int(args.batch_size)
    cfg.freeze()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model = make_model(cfg, num_class=args.num_classes, camera_num=args.camera_num, view_num=args.view_num)
    model.load_param(str(args.weight))
    model.to(device)

    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )

    identities = scan_folder_per_id(args.data_root)
    per_seed = []
    for seed in args.seeds:
        query, gallery = build_protocol(identities, seed=seed, support_shots=args.support_shots)
        query_features, query_labels, query_paths = extract_features(
            model, query, transform, batch_size=args.batch_size, device=device
        )
        gallery_features, gallery_labels, gallery_paths = extract_features(
            model, gallery, transform, batch_size=args.batch_size, device=device
        )
        metrics = evaluate_retrieval(query_features, query_labels, gallery_features, gallery_labels, args.ranks)
        per_seed.append(
            {
                "seed": seed,
                "metrics": metrics,
                "num_query_images": len(query_paths),
                "num_gallery_images": len(gallery_paths),
            }
        )
        print(
            "seed={seed} mAP={mAP:.2%} rank1={rank1:.2%} rank3={rank3:.2%}".format(
                seed=seed,
                mAP=metrics["mAP"],
                rank1=metrics.get("rank1", 0.0),
                rank3=metrics.get("rank3", 0.0),
            )
        )

    payload = {
        "config": {
            "config_file": str(args.config_file),
            "data_root": str(args.data_root),
            "weight": str(args.weight),
            "pretrain": str(args.pretrain),
            "support_shots": args.support_shots,
            "seeds": args.seeds,
            "ranks": args.ranks,
            "batch_size": args.batch_size,
            "num_classes": args.num_classes,
            "camera_num": args.camera_num,
            "view_num": args.view_num,
        },
        "dataset": {
            "num_ids": len(identities),
            "num_images": sum(len(paths) for paths in identities.values()),
            "images_per_id": {identity: len(paths) for identity, paths in identities.items()},
        },
        "per_seed": per_seed,
        "summary": aggregate([item["metrics"] for item in per_seed]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Saved report: {args.out}")


if __name__ == "__main__":
    main()

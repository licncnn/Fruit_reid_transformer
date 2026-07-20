from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a TransReID-style model with query=gallery self-removal.")
    parser.add_argument("--framework", choices=("transreid", "rottrans", "adafreq"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="panda")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--rotation-degrees", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Optional config overrides.")
    return parser.parse_args()


def compute_self_removal_metrics(
    distmat: np.ndarray,
    pids: list[int],
    records: list[dict[str, str]] | None = None,
    max_rank: int = 50,
    topk: int = 10,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    if distmat.shape[0] != distmat.shape[1]:
        raise ValueError("self-removal evaluation expects a square distance matrix")
    num_images = distmat.shape[0]
    if num_images < 2:
        raise ValueError("self-removal evaluation needs at least two images")

    ranked = np.argsort(distmat.copy(), axis=1)
    pids_array = np.asarray(pids)
    cmc_rows: list[np.ndarray] = []
    aps: list[float] = []
    inps: list[float] = []
    per_query: list[dict[str, object]] = []

    for query_index in range(num_images):
        order = ranked[query_index]
        order = order[order != query_index]
        matches = (pids_array[order] == pids_array[query_index]).astype(np.int32)
        if not np.any(matches):
            continue

        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inps.append(float(cumulative[hardest_positive] / (hardest_positive + 1.0)))

        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])

        precision_at_k = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        ap = float((precision_at_k * matches).sum() / matches.sum())
        inp = float(cumulative[hardest_positive] / (hardest_positive + 1.0))
        aps.append(ap)

        if records is not None:
            query_record = records[query_index]
            top_items: list[dict[str, object]] = []
            for rank, gallery_index in enumerate(order[:topk], start=1):
                gallery_record = records[int(gallery_index)]
                top_items.append(
                    {
                        "rank": rank,
                        "index": int(gallery_index),
                        "pid": str(gallery_record["pid"]),
                        "path": str(gallery_record["path"]),
                        "distance": float(distmat[query_index, int(gallery_index)]),
                        "match": bool(pids_array[int(gallery_index)] == pids_array[query_index]),
                    }
                )
            positive_ranks = [int(index) + 1 for index in np.where(matches == 1)[0]]
            per_query.append(
                {
                    "index": int(query_index),
                    "pid": str(query_record["pid"]),
                    "path": str(query_record["path"]),
                    "ap": ap,
                    "inp": inp,
                    "rank1": bool(matches[0] == 1),
                    "first_positive_rank": int(positive_ranks[0]) if positive_ranks else None,
                    "hardest_positive_rank": int(positive_ranks[-1]) if positive_ranks else None,
                    "positive_ranks": positive_ranks,
                    "topk": top_items,
                }
            )

    if not cmc_rows:
        raise RuntimeError("No valid query identity appears more than once")

    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return {
        "valid_queries": float(len(cmc_rows)),
        "mAP": float(np.mean(aps)),
        "mINP": float(np.mean(inps)),
        "rank1": float(cmc_mean[0]),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }, per_query


def records_for_split(manifest: Path, split: str) -> tuple[dict[str, object], list[dict[str, str]]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    query = eval_payload["query"]
    gallery = eval_payload["gallery"]
    query_pairs = {(str(item["pid"]), str(item["path"])) for item in query}
    gallery_pairs = {(str(item["pid"]), str(item["path"])) for item in gallery}
    if query_pairs != gallery_pairs:
        raise ValueError("self-removal evaluation expects query and gallery to contain the same pid/path pairs")
    return payload, query


def build_eval_transform(cfg, rotation_degrees: float = 0.0) -> T.Compose:
    steps = [T.Resize(cfg.INPUT.SIZE_TEST)]
    if abs(rotation_degrees) > 1e-8:
        fill = tuple(int(round(value * 255)) for value in cfg.INPUT.PIXEL_MEAN)
        steps.append(
            T.Lambda(
                lambda image: TF.rotate(
                    image,
                    rotation_degrees,
                    interpolation=T.InterpolationMode.BILINEAR,
                    expand=False,
                    fill=fill,
                )
            )
        )
    steps.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    return T.Compose(steps)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    framework_dirs = {
        "transreid": "TransReID",
        "rottrans": "RotTrans",
        "adafreq": "AdaFreq",
    }
    framework_dir = framework_dirs[args.framework]
    framework_root = args.repo_root / "third_party" / framework_dir
    sys.path.insert(0, str(framework_root.resolve()))

    from config import cfg
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model

    payload, records = records_for_split(args.manifest, args.split)
    pid_names = sorted({str(record["pid"]) for record in records})
    pid_to_label = {pid: index for index, pid in enumerate(pid_names)}
    dataset = [(record["path"], pid_to_label[str(record["pid"])], 0, 1) for record in records]

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = args.device_id
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.freeze()

    num_classes = args.num_classes if args.num_classes > 0 else int(payload["protocol"]["train_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    camera_num = 2 if bool(getattr(cfg.MODEL, "SIE_CAMERA", False)) else 1
    view_num = 2 if bool(getattr(cfg.MODEL, "SIE_VIEW", False)) else 1
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    original_torch_load = torch.load
    if device.type == "cpu":
        def _cpu_torch_load(*load_args, **load_kwargs):
            load_kwargs.setdefault("map_location", "cpu")
            return original_torch_load(*load_args, **load_kwargs)

        torch.load = _cpu_torch_load
    try:
        model.load_param(str(args.weight))
    finally:
        torch.load = original_torch_load
    model.to(device)
    model.eval()

    transform = build_eval_transform(cfg, args.rotation_degrees)
    loader = torch.utils.data.DataLoader(
        ImageDataset(dataset, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )

    features: list[torch.Tensor] = []
    pids: list[int] = []
    for images, pid, _camid, camids, viewids, _paths in loader:
        images = images.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(images, cam_label=camids, view_label=viewids)
        feat = torch.nn.functional.normalize(feat, dim=1, p=2)
        features.append(feat.cpu())
        pids.extend(pid)

    feat_matrix = torch.cat(features, dim=0)
    distmat = (
        torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix))
        + torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix)).t()
    )
    distmat.addmm_(feat_matrix, feat_matrix.t(), beta=1, alpha=-2)
    metrics, per_query = compute_self_removal_metrics(distmat.numpy(), pids, records=records)

    result = {
        "protocol": payload.get("protocol", {}),
        "framework": args.framework,
        "split": args.split,
        "weight": str(args.weight),
        "rotation_degrees": args.rotation_degrees,
        "num_images": len(dataset),
        "num_ids": len(pid_names),
        "metrics": metrics,
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EDITOR with query=gallery self-removal.")
    parser.add_argument("--editor-root", type=Path, required=True)
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_eval_records(manifest: Path, split: str) -> tuple[dict, list[dict]]:
    payload = read_json(manifest)
    section = payload.get("eval", {}).get(split)
    if section is None:
        available = ", ".join(sorted(payload.get("eval", {}).keys()))
        raise RuntimeError(f"Split '{split}' missing in {manifest}. Available: {available}")
    query = section.get("query", [])
    gallery = section.get("gallery", [])
    q_pairs = {(str(item["pid"]), str(item["path"])) for item in query}
    g_pairs = {(str(item["pid"]), str(item["path"])) for item in gallery}
    if q_pairs != g_pairs:
        raise RuntimeError("Self-removal requires query and gallery to contain the same images.")
    return payload, query


def count_train_classes(train_manifest: Path) -> int:
    payload = read_json(train_manifest)
    return len({str(item["pid"]) for item in payload.get("train", [])})


def pid_int(pid: object) -> int:
    text = str(pid)
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits)
    return abs(hash(text)) % 1_000_000_000


def compute_self_removal_metrics(
    distmat: np.ndarray,
    pids: list[int],
    records: list[dict],
    max_rank: int = 50,
    topk: int = 10,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    if distmat.shape[0] != distmat.shape[1]:
        raise ValueError("Expected square distance matrix for self-removal.")
    pids_array = np.asarray(pids)
    order_matrix = np.argsort(distmat.copy(), axis=1)
    cmc_rows: list[np.ndarray] = []
    aps: list[float] = []
    inps: list[float] = []
    per_query: list[dict[str, object]] = []

    for query_index in range(distmat.shape[0]):
        order = order_matrix[query_index]
        order = order[order != query_index]
        matches = (pids_array[order] == pids_array[query_index]).astype(np.int32)
        if not np.any(matches):
            continue

        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        precision = cumulative / (np.arange(1, len(matches) + 1, dtype=np.float32))
        ap = float((precision * matches).sum() / matches.sum())
        inp = float(cumulative[hardest_positive] / (hardest_positive + 1.0))
        aps.append(ap)
        inps.append(inp)

        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])

        query_record = records[query_index]
        top_items = []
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
        positive_ranks = [int(index) + 1 for index in positive_indexes]
        per_query.append(
            {
                "index": int(query_index),
                "pid": str(query_record["pid"]),
                "path": str(query_record["path"]),
                "ap": ap,
                "inp": inp,
                "rank1": bool(matches[0] == 1),
                "first_positive_rank": positive_ranks[0],
                "hardest_positive_rank": positive_ranks[-1],
                "positive_ranks": positive_ranks,
                "topk": top_items,
            }
        )

    if not cmc_rows:
        raise RuntimeError("No valid query with at least one remaining positive.")
    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return (
        {
            "valid_queries": float(len(cmc_rows)),
            "mAP": float(np.mean(aps)),
            "mINP": float(np.mean(inps)),
            "rank1": float(cmc_mean[0]),
            "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
            "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
        },
        per_query,
    )


@torch.no_grad()
def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    sys.path.insert(0, str(args.editor_root.resolve()))

    from config import cfg
    from data.datasets.bases import ImageDataset
    from data.datasets.make_dataloader import val_collate_fn
    from modeling import make_model

    payload, records = get_eval_records(args.manifest, args.split)
    if not records:
        raise RuntimeError(f"No eval records found in {args.manifest}:{args.split}")
    for record in records:
        path = Path(str(record["path"]))
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise RuntimeError(f"Unsupported image extension: {path}")

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = args.device_id
    cfg.MODEL.PRETRAIN_PATH_T = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.freeze()

    num_classes = count_train_classes(args.train_manifest)
    model = make_model(cfg, num_class=num_classes, camera_num=1)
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
    pid_names = sorted({str(record["pid"]) for record in records})
    pid_to_label = {pid: index for index, pid in enumerate(pid_names)}
    dataset = [
        ([str(record["path"]), str(record["path"]), str(record["path"])], pid_to_label[str(record["pid"])], 0, 0)
        for record in records
    ]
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
        images = {key: value.to(device) for key, value in images.items()}
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(images, cam_label=camids, view_label=viewids, mode=1, img_path=_paths)
        feat = torch.nn.functional.normalize(feat, dim=1, p=2)
        features.append(feat.cpu())
        pids.extend(int(value) for value in pid)

    feat_matrix = torch.cat(features, dim=0)
    squared = torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True)
    distmat = squared.expand(len(feat_matrix), len(feat_matrix)) + squared.expand(
        len(feat_matrix), len(feat_matrix)
    ).t()
    distmat.addmm_(feat_matrix, feat_matrix.t(), beta=1, alpha=-2)
    metrics, per_query = compute_self_removal_metrics(distmat.numpy(), pids, records)

    result = {
        "method": "EDITOR",
        "paper": "Magic Tokens: Select Diverse Tokens for Multi-modal Object Re-Identification",
        "github": "https://github.com/924973292/EDITOR",
        "adaptation": "single_rgb_repeated_as_rgb_ni_ti",
        "manifest": str(args.manifest),
        "train_manifest": str(args.train_manifest),
        "weight": str(args.weight),
        "split": args.split,
        "num_images": len(records),
        "num_ids": len(pid_names),
        "protocol": payload.get("protocol", {}),
        "metrics": metrics,
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

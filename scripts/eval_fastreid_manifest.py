from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


def records_for_split(payload, split_name: str):
    if split_name == "mixed":
        query = payload["eval"]["normal"]["query"] + payload["eval"]["hard"]["query"]
        gallery = payload["eval"]["normal"]["gallery"] + payload["eval"]["hard"]["gallery"]
    else:
        query = payload["eval"][split_name]["query"]
        gallery = payload["eval"][split_name]["gallery"]
    return query, gallery


@torch.no_grad()
def extract_features(model, records, transform, *, batch_size: int, device: torch.device):
    features = []
    labels = []
    paths = []
    model.eval()
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        images = []
        for record in batch:
            image = Image.open(record["path"]).convert("RGB")
            images.append(transform(image))
            labels.append(str(record["pid"]))
            paths.append(record["path"])
        image_tensor = torch.stack(images, dim=0).to(device)
        feat = model({"images": image_tensor})
        feat = F.normalize(feat, dim=1, p=2)
        features.append(feat.cpu().numpy())
    return np.concatenate(features, axis=0), labels, paths


def evaluate_retrieval(query_features, query_labels, gallery_features, gallery_labels, ranks):
    qf = torch.tensor(query_features, dtype=torch.float32)
    gf = torch.tensor(gallery_features, dtype=torch.float32)
    dist = (
        torch.pow(qf, 2).sum(dim=1, keepdim=True)
        + torch.pow(gf, 2).sum(dim=1, keepdim=True).t()
        - 2 * qf @ gf.t()
    ).numpy()
    order = np.argsort(dist, axis=1)
    gallery_array = np.asarray(gallery_labels)
    rank_values = sorted({int(rank) for rank in ranks if int(rank) > 0})
    hits = {rank: 0 for rank in rank_values}
    ap_sum = 0.0
    valid_queries = 0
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
    metrics = {"num_queries": valid_queries, "mAP": ap_sum / valid_queries}
    for rank in rank_values:
        metrics[f"rank{rank}"] = hits[rank] / valid_queries
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FastReID on normal, hard, and mixed manifest splits.")
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--fastreid-root", type=Path, default=Path("third_party/fast-reid"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--opts", nargs=argparse.REMAINDER, default=[])
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(args.fastreid_root.resolve()))

    from fastreid.config import get_cfg
    from fastreid.data.transforms.transforms import ToTensor
    from fastreid.engine import DefaultTrainer
    from fastreid.utils.checkpoint import Checkpointer

    cfg = get_cfg()
    cfg.merge_from_file(str(args.config_file))
    cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.WEIGHTS = str(args.weight)
    cfg.TEST.IMS_PER_BATCH = int(args.batch_size)
    cfg.freeze()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(str(args.weight))
    model.to(device)

    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST, interpolation=T.InterpolationMode.BICUBIC),
            ToTensor(),
        ]
    )

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    results = {}
    for split_name in ("normal", "hard", "mixed"):
        query, gallery = records_for_split(payload, split_name)
        query_features, query_labels, _ = extract_features(model, query, transform, batch_size=args.batch_size, device=device)
        gallery_features, gallery_labels, _ = extract_features(model, gallery, transform, batch_size=args.batch_size, device=device)
        metrics = evaluate_retrieval(query_features, query_labels, gallery_features, gallery_labels, args.ranks)
        results[split_name] = {
            "num_query": len(query),
            "num_gallery": len(gallery),
            "num_query_ids": len({str(record["pid"]) for record in query}),
            "num_gallery_ids": len({str(record["pid"]) for record in gallery}),
            **metrics,
        }
        print(
            "{split}: mAP={mAP:.2%} Rank-1={rank1:.2%} Rank-5={rank5:.2%} q={q} g={g}".format(
                split=split_name,
                mAP=metrics["mAP"],
                rank1=metrics.get("rank1", 0.0),
                rank5=metrics.get("rank5", 0.0),
                q=len(query),
                g=len(gallery),
            )
        )

    report = {
        "config": {
            "config_file": str(args.config_file),
            "manifest": str(args.manifest),
            "weight": str(args.weight),
            "batch_size": args.batch_size,
            "opts": args.opts,
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

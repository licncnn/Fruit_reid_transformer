from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def _load_wildlife_records(dataset_name: str, root: Path) -> list[dict[str, str]]:
    try:
        from wildlife_datasets import datasets
    except ImportError as exc:
        raise RuntimeError("wildlife-datasets is required. Install it with `pip install wildlife-datasets`.") from exc

    dataset_cls = getattr(datasets, dataset_name)
    dataset = dataset_cls(root=str(root), check_files=False)
    records: list[dict[str, str]] = []
    for row in dataset.df.to_dict("records"):
        identity = row.get("identity")
        rel_path = row.get("path")
        if identity is None or rel_path is None:
            continue
        path = (root / str(rel_path)).resolve()
        records.append({"path": str(path), "pid": str(identity)})
    return records


def _group_by_pid(records: list[dict[str, str]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[str(record["pid"])].append(str(record["path"]))
    return {pid: sorted(paths) for pid, paths in grouped.items()}


def build_manifest_from_records(
    records: list[dict[str, str]],
    dataset_name: str,
    seed: int,
    train_ratio: float,
    gallery_shots: int,
    domain: str,
    eval_protocol: str = "gallery_shots",
) -> dict[str, object]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if gallery_shots < 1:
        raise ValueError("gallery_shots must be at least 1")
    if eval_protocol not in {"gallery_shots", "self_removal"}:
        raise ValueError("eval_protocol must be one of gallery_shots, self_removal")

    min_images = 2 if eval_protocol == "self_removal" else gallery_shots + 1
    grouped = {pid: paths for pid, paths in _group_by_pid(records).items() if len(paths) >= min_images}
    if len(grouped) < 2:
        raise ValueError("Need at least two identities with enough images")

    rng = random.Random(seed)
    pids = sorted(grouped)
    rng.shuffle(pids)
    train_count = max(1, min(len(pids) - 1, round(len(pids) * train_ratio)))
    train_pids = set(pids[:train_count])
    eval_pids = pids[train_count:]

    train: list[dict[str, str]] = []
    query: list[dict[str, str]] = []
    gallery: list[dict[str, str]] = []

    for pid in sorted(train_pids):
        for path in grouped[pid]:
            train.append({"path": path, "pid": f"{domain}_{pid}", "domain": domain})

    for pid in sorted(eval_pids):
        paths = list(grouped[pid])
        rng.shuffle(paths)
        mapped_pid = f"{domain}_{pid}"
        if eval_protocol == "self_removal":
            records_for_pid = [{"path": path, "pid": mapped_pid, "domain": domain} for path in paths]
            query.extend(records_for_pid)
            gallery.extend(records_for_pid)
        else:
            for path in paths[:gallery_shots]:
                gallery.append({"path": path, "pid": mapped_pid, "domain": domain})
            for path in paths[gallery_shots:]:
                query.append({"path": path, "pid": mapped_pid, "domain": domain})

    return {
        "protocol": {
            "name": "wildlife_single_species_reid",
            "dataset": dataset_name,
            "seed": seed,
            "train_ratio": train_ratio,
            "eval_protocol": eval_protocol,
            "gallery_shots": gallery_shots,
            "train_ids": len(train_pids),
            "eval_ids": len(eval_pids),
            "self_removal": eval_protocol == "self_removal",
        },
        "train": train,
        "eval": {
            domain: {
                "query": query,
                "gallery": gallery,
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a single-species wildlife ReID manifest.")
    parser.add_argument("--dataset", required=True, help="wildlife-datasets class name, e.g. IPanda50")
    parser.add_argument("--root", type=Path, required=True, help="Root passed to wildlife-datasets")
    parser.add_argument("--domain", required=True, help="Domain name used inside the manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--gallery-shots", type=int, default=1)
    parser.add_argument(
        "--eval-protocol",
        choices=("gallery_shots", "self_removal"),
        default="gallery_shots",
        help="gallery_shots uses one or more gallery images per eval ID; self_removal uses every eval image as both query and gallery.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = _load_wildlife_records(args.dataset, args.root)
    payload = build_manifest_from_records(
        records=records,
        dataset_name=args.dataset,
        seed=args.seed,
        train_ratio=args.train_ratio,
        gallery_shots=args.gallery_shots,
        domain=args.domain,
        eval_protocol=args.eval_protocol,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    train_ids = {item["pid"] for item in payload["train"]}
    eval_payload = payload["eval"][args.domain]
    eval_ids = {item["pid"] for item in eval_payload["gallery"]}
    print(f"wrote {args.out}")
    print(f"train images={len(payload['train'])} ids={len(train_ids)}")
    print(f"query images={len(eval_payload['query'])} gallery images={len(eval_payload['gallery'])} ids={len(eval_ids)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise

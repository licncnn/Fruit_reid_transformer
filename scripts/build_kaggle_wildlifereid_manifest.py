from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def load_records(
    metadata: Path,
    root: Path,
    dataset: str,
    species: str | None,
    check_files: bool,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with metadata.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"identity", "path", "dataset"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"metadata missing columns: {sorted(missing)}")

        for row in reader:
            if row["dataset"] != dataset:
                continue
            if species is not None and row.get("species", "") != species:
                continue
            identity = row["identity"].strip()
            rel_path = row["path"].strip()
            if not identity or not rel_path:
                continue
            path = (root / rel_path).resolve()
            if check_files and not path.exists():
                continue
            records.append({"path": str(path), "pid": identity})
    return records


def group_by_pid(records: list[dict[str, str]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[record["pid"]].append(record["path"])
    return {pid: sorted(paths) for pid, paths in grouped.items()}


def build_manifest(
    records: list[dict[str, str]],
    dataset: str,
    domain: str,
    seed: int,
    train_ratio: float,
    gallery_shots: int,
    eval_protocol: str,
) -> dict[str, object]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if gallery_shots < 1:
        raise ValueError("gallery_shots must be at least 1")
    if eval_protocol not in {"gallery_shots", "self_removal"}:
        raise ValueError("eval_protocol must be gallery_shots or self_removal")

    min_images = 2 if eval_protocol == "self_removal" else gallery_shots + 1
    grouped = {pid: paths for pid, paths in group_by_pid(records).items() if len(paths) >= min_images}
    if len(grouped) < 2:
        raise ValueError(f"Need at least two identities with >= {min_images} images")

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
        mapped_pid = f"{domain}_{pid}"
        for path in grouped[pid]:
            train.append({"path": path, "pid": mapped_pid, "domain": domain})

    for pid in sorted(eval_pids):
        paths = list(grouped[pid])
        rng.shuffle(paths)
        mapped_pid = f"{domain}_{pid}"
        if eval_protocol == "self_removal":
            items = [{"path": path, "pid": mapped_pid, "domain": domain} for path in paths]
            query.extend(items)
            gallery.extend(items)
        else:
            gallery.extend(
                {"path": path, "pid": mapped_pid, "domain": domain}
                for path in paths[:gallery_shots]
            )
            query.extend(
                {"path": path, "pid": mapped_pid, "domain": domain}
                for path in paths[gallery_shots:]
            )

    return {
        "protocol": {
            "name": "kaggle_wildlifereid_single_species_reid",
            "dataset": dataset,
            "seed": seed,
            "train_ratio": train_ratio,
            "eval_protocol": eval_protocol,
            "gallery_shots": gallery_shots,
            "train_ids": len(train_pids),
            "eval_ids": len(eval_pids),
            "self_removal": eval_protocol == "self_removal",
            "source": "kaggle:wildlifedatasets/wildlifereid-10k",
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
    parser = argparse.ArgumentParser(description="Build ReID manifest from Kaggle WildLifeReID-10K metadata.csv.")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Extracted Kaggle root containing metadata.csv and images/")
    parser.add_argument("--dataset", required=True, help="Dataset column value, e.g. LeopardID2022")
    parser.add_argument("--species", help="Optional species column filter, e.g. zebra")
    parser.add_argument("--domain", required=True, help="Manifest eval split/domain name, e.g. leopard_kaggle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--gallery-shots", type=int, default=1)
    parser.add_argument("--eval-protocol", choices=("gallery_shots", "self_removal"), default="self_removal")
    parser.add_argument("--skip-file-check", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = load_records(
        metadata=args.metadata,
        root=args.root,
        dataset=args.dataset,
        species=args.species,
        check_files=not args.skip_file_check,
    )
    payload = build_manifest(
        records=records,
        dataset=args.dataset,
        domain=args.domain,
        seed=args.seed,
        train_ratio=args.train_ratio,
        gallery_shots=args.gallery_shots,
        eval_protocol=args.eval_protocol,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    train_ids = {item["pid"] for item in payload["train"]}
    eval_payload = payload["eval"][args.domain]
    eval_ids = {item["pid"] for item in eval_payload["gallery"]}
    print(f"wrote {args.out}")
    print(f"records={len(records)}")
    print(f"train images={len(payload['train'])} ids={len(train_ids)}")
    print(f"query images={len(eval_payload['query'])} gallery images={len(eval_payload['gallery'])} ids={len(eval_ids)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise

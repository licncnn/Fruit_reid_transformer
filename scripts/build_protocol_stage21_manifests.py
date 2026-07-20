from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _records_by_pid(records: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        grouped[str(record["pid"])].append(record)
    return {pid: sorted(items, key=lambda item: item["path"]) for pid, items in grouped.items()}


def _self_removal_eval(records: list[dict[str, str]], min_images: int = 2) -> list[dict[str, str]]:
    grouped = _records_by_pid(records)
    kept: list[dict[str, str]] = []
    for pid in sorted(grouped):
        items = grouped[pid]
        if len(items) >= min_images:
            kept.extend(items)
    return kept


def _write_manifest(path: Path, protocol: dict[str, object], train: list[dict[str, str]], eval_records: list[dict[str, str]], split: str) -> None:
    train_ids = {str(item["pid"]) for item in train}
    eval_ids = {str(item["pid"]) for item in eval_records}
    protocol = dict(protocol)
    protocol.update(
        {
            "train_ids": len(train_ids),
            "train_images": len(train),
            "eval_ids": len(eval_ids),
            "eval_images": len(eval_records),
            "eval_protocol": "self_removal",
            "self_removal": True,
        }
    )
    payload = {
        "protocol": protocol,
        "train": train,
        "eval": {
            split: {
                "query": eval_records,
                "gallery": eval_records,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote {path} | train={len(train)} images/{len(train_ids)} ids | "
        f"eval={len(eval_records)} images/{len(eval_ids)} ids | split={split}"
    )


def _load_kaggle_metadata(metadata: Path, root: Path, dataset: str, split: str | None = None) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with metadata.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("dataset") != dataset:
                continue
            if split is not None and row.get("split") != split:
                continue
            rel_path = row.get("path", "").strip()
            identity = row.get("identity", "").strip()
            if not rel_path or not identity:
                continue
            path = (root / rel_path).resolve()
            if not path.exists():
                continue
            records.append({"path": str(path), "pid": identity, "domain": dataset})
    return records


def _build_atrw_official_train_metadata_test(repo: Path, metadata: Path, kaggle_root: Path, out_dir: Path) -> None:
    train_csv = repo / "data/adafreq_wildlife/atrw_anno_reid_train/reid_list_train.csv"
    train_dir = repo / "data/adafreq_wildlife/atrw_reid_train/train"
    train: list[dict[str, str]] = []
    with train_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            pid, filename = row[0].strip(), row[1].strip()
            path = (train_dir / filename).resolve()
            if path.exists():
                train.append({"path": str(path), "pid": f"atrw_train_{pid}", "domain": "atrw"})

    eval_all = [
        record
        for record in _load_kaggle_metadata(metadata, kaggle_root, "ATRW", split=None)
        if "/atrw_reid_test/test/" in record["path"].replace("\\", "/")
    ]
    eval_records = _self_removal_eval(eval_all)
    _write_manifest(
        out_dir / "stage21_atrw_official_train_metadata_test_self_removal.json",
        {
            "name": "stage21_atrw_official_train_metadata_test",
            "dataset": "ATRW",
            "source": "official ATRW reid train csv/images + WildLifeReID metadata labels on ATRW reid test images",
            "note": "Public ATRW reid_list_test.csv has image names but no identity labels; test labels here come from WildLifeReID metadata for self-removal evaluation.",
        },
        train,
        eval_records,
        "atrw_official",
    )


def _ipanda_key(path: Path) -> str:
    parts = path.stem.split("_")
    if parts and re.fullmatch(r"[0-9a-fA-F]{8,}", parts[-1]):
        return "_".join(parts[:-1]) + path.suffix.lower()
    if len(parts) >= 4 and re.fullmatch(r"[0-9a-fA-F]{8,}", parts[-1]):
        return "_".join(parts[:3]) + path.suffix.lower()
    return path.name.lower()


def _ipanda_loose_key(filename: str) -> str:
    path = Path(filename)
    parts = path.stem.split("_")
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[1]}_{parts[-1]}{path.suffix.lower()}".lower()
    return path.name.lower()


def _build_ipanda_split0(repo: Path, out_dir: Path) -> None:
    root = repo / "data/adafreq_wildlife/IPanda50"
    images_dir = root / "iPanda50-images"
    split_dir = root / "iPanda50-split"
    index: dict[str, Path] = {}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            index[path.name.lower()] = path.resolve()
            index[_ipanda_key(path)] = path.resolve()
            index[_ipanda_loose_key(path.name)] = path.resolve()

    def load_split(name: str) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        missing: list[str] = []
        for raw in (split_dir / name).read_text(encoding="utf-8").splitlines():
            item = raw.strip()
            if not item:
                continue
            key = item.lower()
            path = index.get(key) or index.get(_ipanda_loose_key(item))
            if path is None:
                missing.append(item)
                continue
            pid = path.parent.name
            records.append({"path": str(path), "pid": f"ipanda50_{pid}", "domain": "ipanda50"})
        if missing:
            print(f"warning: {name} missing {len(missing)} files; first={missing[:5]}")
        return records

    train = load_split("split0_train.txt")
    eval_records = _self_removal_eval(load_split("split0_test.txt"))
    train_ids = {item["pid"] for item in train}
    eval_ids = {item["pid"] for item in eval_records}
    _write_manifest(
        out_dir / "stage21_ipanda50_split0_self_removal.json",
        {
            "name": "stage21_ipanda50_official_split0",
            "dataset": "IPanda50",
            "source": "official iPanda50 split0 train/test files",
            "id_overlap_train_eval": len(train_ids & eval_ids),
            "note": "IPanda50 split0 is image-level; train and test identities overlap.",
        },
        train,
        eval_records,
        "ipanda50_split0",
    )


def _build_whaleshark_id_disjoint(metadata: Path, kaggle_root: Path, out_dir: Path, seed: int) -> None:
    records = _load_kaggle_metadata(metadata, kaggle_root, "WhaleSharkID", split=None)
    grouped = {pid: items for pid, items in _records_by_pid(records).items() if len(items) >= 2}
    pids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(pids)
    train_count = max(1, min(len(pids) - 1, round(len(pids) * 0.7)))
    train_pids = set(pids[:train_count])
    eval_pids = pids[train_count:]
    train = [record for pid in sorted(train_pids) for record in grouped[pid]]
    eval_records = [record for pid in sorted(eval_pids) for record in grouped[pid]]
    _write_manifest(
        out_dir / "stage21_whalesharkid_iddisjoint_seed42_self_removal.json",
        {
            "name": "stage21_whalesharkid_id_disjoint",
            "dataset": "WhaleSharkID",
            "source": "Kaggle WildLifeReID-10K metadata, ID-disjoint 70/30 split",
            "seed": seed,
            "train_ratio": 0.7,
            "id_overlap_train_eval": 0,
        },
        train,
        eval_records,
        "whaleshark_iddisjoint",
    )


def _build_whaleshark_metadata_split(metadata: Path, kaggle_root: Path, out_dir: Path) -> None:
    train = _load_kaggle_metadata(metadata, kaggle_root, "WhaleSharkID", split="train")
    eval_records = _self_removal_eval(_load_kaggle_metadata(metadata, kaggle_root, "WhaleSharkID", split="test"))
    train_ids = {item["pid"] for item in train}
    eval_ids = {item["pid"] for item in eval_records}
    _write_manifest(
        out_dir / "stage21_whalesharkid_kaggle_metadata_split_self_removal.json",
        {
            "name": "stage21_whalesharkid_kaggle_metadata_split",
            "dataset": "WhaleSharkID",
            "source": "Kaggle WildLifeReID-10K metadata split=train/test",
            "id_overlap_train_eval": len(train_ids & eval_ids),
            "note": "This is an image-level metadata split and is not strict ID-disjoint open-set ReID.",
        },
        train,
        eval_records,
        "whaleshark_metadata",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stage21 protocol comparison manifests.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--kaggle-root", type=Path, default=Path("/home/aa/datasets/wildlifereid-10k/extracted"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    kaggle_root = args.kaggle_root.resolve()
    metadata = kaggle_root / "metadata.csv"
    out_dir = repo / "data/adafreq_wildlife/manifests"

    _build_atrw_official_train_metadata_test(repo, metadata, kaggle_root, out_dir)
    _build_ipanda_split0(repo, out_dir)
    _build_whaleshark_id_disjoint(metadata, kaggle_root, out_dir, args.seed)
    _build_whaleshark_metadata_split(metadata, kaggle_root, out_dir)


if __name__ == "__main__":
    main()

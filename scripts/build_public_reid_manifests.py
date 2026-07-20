from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path


def write_manifest(path: Path, protocol: dict[str, object], train: list[dict[str, object]], query: list[dict[str, object]], gallery: list[dict[str, object]], split: str) -> None:
    payload = {
        "protocol": {
            **protocol,
            "train_ids": len({str(item["pid"]) for item in train}),
            "train_images": len(train),
            "query_ids": len({str(item["pid"]) for item in query}),
            "query_images": len(query),
            "gallery_ids": len({str(item["pid"]) for item in gallery}),
            "gallery_images": len(gallery),
        },
        "train": train,
        "eval": {
            split: {
                "query": query,
                "gallery": gallery,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote {path} | train={len(train)}/{payload['protocol']['train_ids']} ids | "
        f"query={len(query)}/{payload['protocol']['query_ids']} ids | "
        f"gallery={len(gallery)}/{payload['protocol']['gallery_ids']} ids"
    )


def market_records(dir_path: Path, relabel: bool = False) -> list[dict[str, object]]:
    pattern = re.compile(r"([-\d]+)_c(\d)")
    paths = sorted(dir_path.glob("*.jpg"))
    pids = sorted({int(pattern.search(path.name).group(1)) for path in paths if pattern.search(path.name) and int(pattern.search(path.name).group(1)) != -1})
    pid_to_label = {pid: index for index, pid in enumerate(pids)}
    records: list[dict[str, object]] = []
    for path in paths:
        match = pattern.search(path.name)
        if not match:
            continue
        pid, camid = map(int, match.groups())
        if pid == -1:
            continue
        records.append(
            {
                "path": str(path.resolve()),
                "pid": pid_to_label[pid] if relabel else pid,
                "original_pid": pid,
                "camid": camid - 1,
                "domain": "market1501",
            }
        )
    return records


def build_market(root: Path, out_dir: Path) -> None:
    base = root / "market1501"
    write_manifest(
        out_dir / "market1501_standard_manifest.json",
        {
            "name": "market1501_standard",
            "dataset": "Market-1501",
            "source": "standard bounding_box_train/query/bounding_box_test split",
            "eval_split": "market1501",
        },
        market_records(base / "bounding_box_train", relabel=True),
        market_records(base / "query", relabel=False),
        market_records(base / "bounding_box_test", relabel=False),
        "market1501",
    )


def prai_record(image_dir: Path, name: str, relabel_map: dict[int, int] | None = None) -> dict[str, object]:
    parts = Path(name).name.split("_")
    pid = int(parts[0])
    camid = int(parts[1]) - 1
    return {
        "path": str((image_dir / Path(name).name).resolve()),
        "pid": relabel_map[pid] if relabel_map is not None else pid,
        "original_pid": pid,
        "camid": camid,
        "domain": "prai1581",
    }


def build_prai(root: Path, out_dir: Path) -> None:
    base = root / "PRAI-1581" / "PRAI-1581"
    if not base.exists():
        base = root / "PRAI-1581"
    image_dir = base / "images"
    partitions = pickle.loads((base / "partitions.pkl").read_bytes())
    train_names = [Path(name).name for name in partitions["train_im_names"]]
    train_pids = sorted({int(name.split("_")[0]) for name in train_names})
    train_map = {pid: index for index, pid in enumerate(train_pids)}
    test_query = [
        Path(name).name for name, mark in zip(partitions["test_im_names"], partitions["test_marks"]) if int(mark) == 0
    ]
    test_gallery = [
        Path(name).name for name, mark in zip(partitions["test_im_names"], partitions["test_marks"]) if int(mark) == 1
    ]
    write_manifest(
        out_dir / "prai1581_official_partition_manifest.json",
        {
            "name": "prai1581_official_partition",
            "dataset": "PRAI-1581",
            "source": "official partitions.pkl train_im_names/test_im_names/test_marks",
            "eval_split": "prai1581",
        },
        [prai_record(image_dir, name, train_map) for name in train_names],
        [prai_record(image_dir, name) for name in test_query],
        [prai_record(image_dir, name) for name in test_gallery],
        "prai1581",
    )


def vrai_record(image_dir: Path, name: str, pid: int | None = None, relabel_map: dict[int, int] | None = None) -> dict[str, object]:
    filename = Path(name).name
    if pid is None:
        pid = int(filename.split("_")[0])
    cam_match = re.search(r"_C(\d)\.jpg$", filename, flags=re.IGNORECASE)
    if cam_match:
        camid = int(cam_match.group(1)) - 1
    else:
        parts = filename.split("_")
        camid = int(parts[1]) - 1 if len(parts) > 1 and parts[1].isdigit() else 0
    return {
        "path": str((image_dir / filename).resolve()),
        "pid": relabel_map[pid] if relabel_map is not None else pid,
        "original_pid": pid,
        "camid": camid,
        "domain": "vrai",
    }


def build_vrai(root: Path, out_dir: Path) -> None:
    base = root / "VRAI" / "VRAI"
    if not base.exists():
        base = root / "VRAI"
    train_ann = pickle.loads((base / "train_annotation.pkl").read_bytes())
    dev_ann = pickle.loads((base / "test_dev_annotation.pkl").read_bytes())
    train_dir = base / "images_train"
    dev_dir = base / "images_dev"
    train_names = [Path(name).name for name in train_ann["train_im_names"]]
    train_pids = sorted({int(name.split("_")[0]) for name in train_names})
    train_map = {pid: index for index, pid in enumerate(train_pids)}
    train = [vrai_record(train_dir, name, relabel_map=train_map) for name in train_names]

    dev_names = set(Path(name).name for name in dev_ann["dev_im_names"])
    query_names = [Path(name).name for name in dev_ann["query_order"] if Path(name).name in dev_names]
    gallery_names = [Path(name).name for name in dev_ann["gallery_order"] if Path(name).name in dev_names]

    # The dev annotations do not expose explicit identity labels for the random names.
    # For deployable evaluation, use the filename stem before _C as identity proxy.
    def proxy_pid(name: str) -> int:
        stem = Path(name).stem
        key = stem.rsplit("_C", 1)[0]
        return abs(hash(key)) % (10**9)

    write_manifest(
        out_dir / "vrai_dev_manifest.json",
        {
            "name": "vrai_dev",
            "dataset": "VRAI",
            "source": "train_annotation.pkl + test_dev_annotation.pkl",
            "eval_split": "vrai_dev",
            "note": "Dev query/gallery filenames are random; pid uses filename stem proxy before _C. Verify against official evaluation if exact VRAI labels are required.",
        },
        train,
        [vrai_record(dev_dir, name, proxy_pid(name)) for name in query_names],
        [vrai_record(dev_dir, name, proxy_pid(name)) for name in gallery_names],
        "vrai_dev",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/home/bb/Fruit_reid_transformer/data"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--datasets", nargs="*", default=["market", "prai", "vrai"])
    args = parser.parse_args()
    out_dir = args.out_dir or (args.data_root / "public_reid_manifests")
    selected = {item.lower() for item in args.datasets}
    if "market" in selected:
        build_market(args.data_root, out_dir)
    if "prai" in selected:
        build_prai(args.data_root, out_dir)
    if "vrai" in selected:
        build_vrai(args.data_root, out_dir)


if __name__ == "__main__":
    main()

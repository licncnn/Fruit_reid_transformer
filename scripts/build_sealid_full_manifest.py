from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _record(image_dir: Path, pid: str, filename: str, domain: str) -> dict[str, object]:
    path = image_dir / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "pid": f"seal_{pid}",
        "original_pid": pid,
        "domain": domain,
    }


def build_sealid_full(root: Path, out: Path) -> None:
    base = root / "full images"
    annotation = base / "annotation.csv"
    source_database = base / "source_database"
    source_query = base / "source_query"
    if not annotation.exists():
        raise FileNotFoundError(annotation)
    if not source_database.exists() or not source_query.exists():
        raise FileNotFoundError(f"missing source dirs under {base}")

    train: list[dict[str, object]] = []
    query: list[dict[str, object]] = []
    gallery: list[dict[str, object]] = []
    with annotation.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pid = str(row["class_id"]).strip()
            filename = str(row["file"]).strip()
            split = str(row["reid_split"]).strip().lower()
            if not filename or Path(filename).suffix.lower() not in IMAGE_EXTS:
                continue
            if split == "database":
                item = _record(source_database, pid, filename, "seal_full_database")
                train.append(item)
                gallery.append(item)
            elif split == "query":
                query.append(_record(source_query, pid, filename, "seal_full_query"))

    train_ids = {str(item["pid"]) for item in train}
    query_ids = {str(item["pid"]) for item in query}
    gallery_ids = {str(item["pid"]) for item in gallery}
    payload = {
        "protocol": {
            "name": "sealid_full_official_database_query",
            "dataset": "SealID full images",
            "source": "Official SealID full images annotation.csv; source_database is used as train/gallery, source_query is used as query.",
            "eval_split": "seal_full",
            "id_overlap_train_eval": len(train_ids & query_ids),
            "closed_set": True,
            "train_ids": len(train_ids),
            "train_images": len(train),
            "query_ids": len(query_ids),
            "query_images": len(query),
            "gallery_ids": len(gallery_ids),
            "gallery_images": len(gallery),
        },
        "train": train,
        "eval": {
            "seal_full": {
                "query": query,
                "gallery": gallery,
            }
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote {out} | train/gallery={len(train)}/{len(train_ids)} ids | "
        f"query={len(query)}/{len(query_ids)} ids | overlap={len(train_ids & query_ids)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SealID full-image official database/query manifest.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/root/Fruit_reid_transformer/data/sealid_full_official/full images"),
        help="Path to the extracted 'full images' directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/root/Fruit_reid_transformer/data/adafreq_wildlife/manifests/sealid_full_official_database_query.json"),
    )
    args = parser.parse_args()
    build_sealid_full(args.root.parent if args.root.name == "full images" else args.root, args.out)


if __name__ == "__main__":
    main()

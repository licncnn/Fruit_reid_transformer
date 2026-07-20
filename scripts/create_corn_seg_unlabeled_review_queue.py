from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import load_seg_annotations, save_seg_annotations
from scripts.create_corn_seg_full_review_queue import mask_to_polygons
from scripts.corn_yolo_seg_utils import SegAnnotationRecord


def canonical_key(pid: str, image_path: str | Path) -> str:
    path = Path(image_path)
    stem = path.stem
    if "__corn" in stem:
        stem = stem.split("__corn", 1)[0]
    # Full review crops append pid twice, e.g. original__corn10__corn10.
    if "__" in stem and stem.rsplit("__", 1)[-1].lower().startswith("corn"):
        maybe_original = stem.rsplit("__", 1)[0]
        if "__corn" in maybe_original:
            stem = maybe_original.split("__corn", 1)[0]
    return f"{str(pid).lower()}::{stem}"


def manual_keys(annotation_paths: list[Path]) -> set[str]:
    keys: set[str] = set()
    for annotation_path in annotation_paths:
        records = load_seg_annotations(annotation_path)
        for record in records.values():
            if record.skipped:
                continue
            if not any(poly.source == "manual" for poly in record.polygons):
                continue
            keys.add(canonical_key(record.pid, record.image_path))
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a review queue excluding corn images already manually segmented.")
    parser.add_argument("--manifest", type=Path, default=Path("data/corn_yolo_box_seg_full_yumi_v4_adaptive_640_1280/manifest.jsonl"))
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_unlabeled_review_v1_annotations/corn_visible_unlabeled_review_v1.jsonl"))
    parser.add_argument(
        "--manual-annotation-path",
        type=Path,
        action="append",
        default=[
            Path("data/corn_yolo_visible_seg_annotations/corn_visible_seg_annotations.jsonl"),
            Path("data/corn_yolo_visible_v2_annotations/corn_visible_v2_annotations.jsonl"),
            Path("data/corn_yolo_visible_v3_annotations/corn_visible_v3_annotations.jsonl"),
            Path("data/corn_yolo_visible_v4_yolocrop_annotations/corn_visible_v4_yolocrop_annotations.jsonl"),
        ],
    )
    parser.add_argument("--replace-existing", action="store_true")
    parser.add_argument("--source", default="prelabel_yolo_seg_v4_adaptive")
    args = parser.parse_args()

    excluded = manual_keys(args.manual_annotation_path)
    records = {} if args.replace_existing else load_seg_annotations(args.annotation_path)
    total = 0
    added = 0
    skipped_manual = 0
    kept = 0
    missing = 0
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total += 1
            pid = str(row.get("pid") or "")
            key_for_manual = canonical_key(pid, row.get("source", row.get("source_rel", "")))
            if key_for_manual in excluded:
                skipped_manual += 1
                continue
            crop_path = Path(row["box_crop"]).resolve()
            mask_path = Path(row["mask"]).resolve()
            key = str(crop_path)
            if key in records and records[key].polygons and not args.replace_existing:
                kept += 1
                continue
            if not crop_path.exists() or not mask_path.exists():
                missing += 1
                continue
            from PIL import Image

            with Image.open(crop_path) as image:
                width, height = image.size
            polygons = mask_to_polygons(mask_path, label="corn_visible", source=args.source, max_components=1)
            records[key] = SegAnnotationRecord(
                image_path=crop_path,
                width=width,
                height=height,
                pid=pid or crop_path.parent.name,
                polygons=polygons,
                skipped=False,
                note=f"source_manifest={args.manifest}; excluded_manual_keys={len(excluded)}",
            )
            added += 1

    save_seg_annotations(args.annotation_path, records)
    summary = {
        "manifest": str(args.manifest),
        "annotation_path": str(args.annotation_path),
        "manual_annotation_paths": [str(path) for path in args.manual_annotation_path],
        "manual_excluded_keys": len(excluded),
        "total_manifest_rows": total,
        "added": added,
        "kept": kept,
        "skipped_already_manual": skipped_manual,
        "missing": missing,
        "records": len(records),
    }
    args.annotation_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

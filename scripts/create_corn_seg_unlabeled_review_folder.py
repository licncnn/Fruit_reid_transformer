from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import SegAnnotationRecord, load_seg_annotations, save_seg_annotations
from scripts.create_corn_seg_full_review_queue import mask_to_polygons
from scripts.create_corn_seg_unlabeled_review_queue import canonical_key, manual_keys


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a physical folder containing only corn crops without manual visible-seg annotations.")
    parser.add_argument("--manifest", type=Path, default=Path("data/corn_yolo_box_seg_full_yumi_v4_adaptive_640_1280/manifest.jsonl"))
    parser.add_argument("--queue-root", type=Path, default=Path("data/corn_yolo_visible_unlabeled_review_v1_queue/images"))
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
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--source", default="prelabel_yolo_seg_v4_adaptive")
    args = parser.parse_args()

    excluded = manual_keys(args.manual_annotation_path)
    if args.replace and args.queue_root.exists():
        shutil.rmtree(args.queue_root)
    args.queue_root.mkdir(parents=True, exist_ok=True)

    records: dict[str, SegAnnotationRecord] = {}
    mapping_rows: list[dict] = []
    total = copied = skipped_manual = missing = 0
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total += 1
            pid = str(row.get("pid") or "")
            if canonical_key(pid, row.get("source", row.get("source_rel", ""))) in excluded:
                skipped_manual += 1
                continue
            crop_path = Path(row["box_crop"]).resolve()
            mask_path = Path(row["mask"]).resolve()
            if not crop_path.exists() or not mask_path.exists():
                missing += 1
                continue

            target = (args.queue_root / pid / crop_path.name).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(crop_path, target)

            from PIL import Image

            with Image.open(target) as image:
                width, height = image.size
            polygons = mask_to_polygons(mask_path, label="corn_visible", source=args.source, max_components=1)
            records[str(target)] = SegAnnotationRecord(
                image_path=target,
                width=width,
                height=height,
                pid=pid,
                polygons=polygons,
                skipped=False,
                note=f"original_crop={crop_path}; original_source={row.get('source')}; manifest={args.manifest}",
            )
            mapping_rows.append(
                {
                    "pid": pid,
                    "queue_image": str(target),
                    "original_crop": str(crop_path),
                    "original_source": row.get("source"),
                    "source_rel": row.get("source_rel"),
                    "mask": row.get("mask"),
                }
            )
            copied += 1

    save_seg_annotations(args.annotation_path, records)
    mapping_path = args.annotation_path.with_name(args.annotation_path.stem + ".mapping.jsonl")
    with mapping_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in mapping_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "manifest": str(args.manifest),
        "queue_root": str(args.queue_root),
        "annotation_path": str(args.annotation_path),
        "mapping_path": str(mapping_path),
        "manual_excluded_keys": len(excluded),
        "total_manifest_rows": total,
        "copied_unlabeled": copied,
        "skipped_already_manual": skipped_manual,
        "missing": missing,
    }
    args.annotation_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

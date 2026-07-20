from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import (
    SegAnnotationRecord,
    export_yolo_seg_dataset,
    infer_pid_from_path,
    load_seg_annotations,
    record_from_image,
    save_seg_annotations,
)


def annotation_lookup(records: dict[str, SegAnnotationRecord]) -> dict[tuple[str, str], SegAnnotationRecord]:
    lookup: dict[tuple[str, str], SegAnnotationRecord] = {}
    for record in records.values():
        lookup[(record.pid, record.image_path.name)] = record
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a corn_visible YOLO-seg dataset from YOLO box crop images.")
    parser.add_argument("--crop-root", type=Path, default=Path("data/corn_yolo_box_reid_rotated_v1/images_crop"))
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_v3_annotations/corn_visible_v3_annotations.jsonl"))
    parser.add_argument("--out-annotation", type=Path, default=Path("data/corn_yolo_visible_v4_yolocrop_annotations/corn_visible_v4_yolocrop_annotations.jsonl"))
    parser.add_argument("--export-root", type=Path, default=Path("data/corn_yolo_visible_v4_yolocrop_dataset"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    source_records = load_seg_annotations(args.annotation_path)
    lookup = annotation_lookup(source_records)
    mapped: dict[str, SegAnnotationRecord] = {}
    missing: list[dict[str, str]] = []

    for image_path in sorted(path for path in args.crop_root.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        pid = infer_pid_from_path(image_path)
        source = lookup.get((pid, image_path.name))
        if source is None:
            missing.append({"pid": pid, "image": str(image_path)})
            continue
        target = record_from_image(image_path)
        if target.width != source.width or target.height != source.height:
            missing.append(
                {
                    "pid": pid,
                    "image": str(image_path),
                    "reason": f"size_mismatch source={source.width}x{source.height} target={target.width}x{target.height}",
                }
            )
            continue
        mapped[str(image_path.resolve())] = SegAnnotationRecord(
            image_path=image_path.resolve(),
            width=target.width,
            height=target.height,
            pid=pid,
            polygons=source.polygons,
            skipped=False,
            note=(source.note + ";mapped_from_yolo_box_crop").strip(";"),
        )

    if not mapped:
        raise ValueError("No YOLO crop images matched existing corn_visible annotations.")
    save_seg_annotations(args.out_annotation, mapped)
    export_yolo_seg_dataset(mapped, args.export_root, val_ratio=args.val_ratio, class_names=["corn_visible"])
    summary = {
        "crop_root": str(args.crop_root),
        "source_annotation": str(args.annotation_path),
        "matched": len(mapped),
        "missing": len(missing),
        "out_annotation": str(args.out_annotation),
        "export_root": str(args.export_root),
        "missing_examples": missing[:20],
    }
    args.out_annotation.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

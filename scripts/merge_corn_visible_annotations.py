from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import (
    SegAnnotationRecord,
    export_yolo_seg_dataset,
    load_seg_annotations,
    save_seg_annotations,
    select_primary_polygon,
)


def merge_annotations(paths: list[Path], force_single_instance: bool = True) -> tuple[dict[str, SegAnnotationRecord], dict]:
    merged: dict[str, SegAnnotationRecord] = {}
    sample_key_to_record_key: dict[str, str] = {}
    stats = {
        "input_records": 0,
        "kept_records": 0,
        "skipped_empty": 0,
        "multi_polygon_reduced": 0,
        "overwritten": 0,
        "duplicate_sample_replaced": 0,
    }
    for path in paths:
        records = load_seg_annotations(path)
        for key, record in records.items():
            stats["input_records"] += 1
            if record.skipped:
                stats["skipped_empty"] += 1
                continue
            polygons = [polygon for polygon in record.polygons if polygon.label == "corn_visible" and len(polygon.points) >= 3]
            if not polygons:
                stats["skipped_empty"] += 1
                continue
            if force_single_instance:
                selected = select_primary_polygon(polygons, width=record.width, height=record.height, class_name="corn_visible")
                if selected is None:
                    stats["skipped_empty"] += 1
                    continue
                if len(polygons) > 1:
                    stats["multi_polygon_reduced"] += 1
                polygons = [selected]
            sample_key = f"{record.pid}/{record.image_path.name}"
            old_key = sample_key_to_record_key.get(sample_key)
            if old_key is not None and old_key in merged:
                del merged[old_key]
                stats["duplicate_sample_replaced"] += 1
            elif key in merged:
                stats["overwritten"] += 1
            merged[key] = SegAnnotationRecord(
                image_path=record.image_path,
                width=record.width,
                height=record.height,
                pid=record.pid,
                polygons=polygons,
                skipped=False,
                note=(record.note + ";merged_single_instance").strip(";"),
            )
            sample_key_to_record_key[sample_key] = key
    stats["kept_records"] = len(merged)
    return merged, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge corn_visible annotation JSONLs and optionally keep one primary instance per image.")
    parser.add_argument("--annotation-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--out-annotation", type=Path, default=Path("data/corn_yolo_visible_v2_annotations/corn_visible_v2_annotations.jsonl"))
    parser.add_argument("--export-root", type=Path, default=Path("data/corn_yolo_visible_v2_dataset"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--allow-multi-instance", action="store_true")
    args = parser.parse_args()

    merged, stats = merge_annotations(args.annotation_paths, force_single_instance=not args.allow_multi_instance)
    save_seg_annotations(args.out_annotation, merged)
    export_yolo_seg_dataset(merged, args.export_root, val_ratio=args.val_ratio, class_names=["corn_visible"])
    stats_path = args.out_annotation.with_suffix(".summary.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out_annotation}")
    print(f"Exported {args.export_root}")


if __name__ == "__main__":
    main()

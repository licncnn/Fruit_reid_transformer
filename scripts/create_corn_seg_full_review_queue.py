from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import (
    SegAnnotationRecord,
    SegPolygon,
    contour_to_polygon,
    load_seg_annotations,
    save_seg_annotations,
)


def mask_to_polygons(mask_path: Path, label: str, source: str, max_components: int = 1) -> list[SegPolygon]:
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"), dtype=np.uint8)
    binary = (mask > 127).astype(np.uint8)
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[SegPolygon] = []
    image_area = max(1.0, float(binary.shape[0] * binary.shape[1]))
    min_area = max(48.0, image_area * 0.0015)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:max_components]:
        if float(cv2.contourArea(contour)) < min_area:
            continue
        points = contour_to_polygon(contour, epsilon_ratio=0.0035, max_points=140)
        if len(points) >= 3:
            polygons.append(SegPolygon(label=label, points=points, source=source))
    return polygons


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a full manual-review queue from current corn YOLO-seg masks.")
    parser.add_argument("--manifest", type=Path, default=Path("data/corn_yolo_box_seg_full_yumi_v4_adaptive_640_1280/manifest.jsonl"))
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_full_review_v1_annotations/corn_visible_full_review_v1.jsonl"))
    parser.add_argument("--replace-existing", action="store_true")
    parser.add_argument("--source", default="prelabel_yolo_seg_v4_adaptive")
    args = parser.parse_args()

    records = {} if args.replace_existing else load_seg_annotations(args.annotation_path)
    added = 0
    kept = 0
    missing = 0
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            import json

            row = json.loads(line)
            crop_path = Path(row["box_crop"]).resolve()
            mask_path = Path(row["mask"]).resolve()
            key = str(crop_path)
            if key in records and records[key].polygons and not args.replace_existing:
                kept += 1
                continue
            if not crop_path.exists() or not mask_path.exists():
                missing += 1
                continue
            with Image.open(crop_path) as image:
                width, height = image.size
            polygons = mask_to_polygons(mask_path, label="corn_visible", source=args.source, max_components=1)
            records[key] = SegAnnotationRecord(
                image_path=crop_path,
                width=width,
                height=height,
                pid=str(row.get("pid") or crop_path.parent.name),
                polygons=polygons,
                skipped=False,
                note=f"source_manifest={args.manifest}",
            )
            added += 1

    save_seg_annotations(args.annotation_path, records)
    print(f"wrote={args.annotation_path} records={len(records)} added={added} kept={kept} missing={missing}")


if __name__ == "__main__":
    main()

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
    infer_pid_from_path,
    iter_crop_images,
    load_seg_annotations,
    record_from_image,
    save_seg_annotations,
)


def masks_to_polygons(mask: np.ndarray, label: str, min_area_ratio: float = 0.003) -> list[SegPolygon]:
    height, width = mask.shape[:2]
    min_area = max(32.0, height * width * min_area_ratio)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[SegPolygon] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if float(cv2.contourArea(contour)) < min_area:
            continue
        points = contour_to_polygon(contour, epsilon_ratio=0.004, max_points=100)
        if len(points) >= 3:
            polygons.append(SegPolygon(label=label, points=points, source="yolo_prelabel"))
    return polygons


def main() -> None:
    parser = argparse.ArgumentParser(description="Prelabel corn_visible annotations with a trained YOLO-seg model.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotation-path", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=0)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    records = load_seg_annotations(args.annotation_path)
    image_paths = iter_crop_images(args.input_root, limit=None, shuffle=False)
    updated = 0
    for image_path in image_paths:
        image_path = image_path.resolve()
        key = str(image_path)
        if key in records and records[key].polygons and not args.replace:
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        result = model.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        polygons: list[SegPolygon] = []
        if result.masks is not None:
            names = getattr(result, "names", {}) or {}
            masks = result.masks.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else np.zeros((len(masks),), dtype=int)
            scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.ones((len(masks),), dtype=float)
            for mask, cls, score in zip(masks, classes, scores):
                label = str(names.get(int(cls), cls))
                if label != "corn_visible" or float(score) < args.conf:
                    continue
                resized = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
                polygons.extend(masks_to_polygons((resized > 0.5).astype(np.uint8) * 255, label="corn_visible"))
        if not polygons:
            record = record_from_image(image_path)
            margin_x = width * 0.04
            margin_y = height * 0.03
            polygons = [
                SegPolygon(
                    label="corn_visible",
                    points=[
                        (margin_x, margin_y),
                        (width - margin_x, margin_y),
                        (width - margin_x, height - margin_y),
                        (margin_x, height - margin_y),
                    ],
                    source="fallback_box",
                )
            ]
        else:
            record = record_from_image(image_path)
        records[key] = SegAnnotationRecord(
            image_path=image_path,
            width=record.width,
            height=record.height,
            pid=infer_pid_from_path(image_path),
            polygons=polygons,
            skipped=False,
            note="round2_yolo_prelabel",
        )
        updated += 1
    save_seg_annotations(args.annotation_path, records)
    print(f"Updated {updated} records in {args.annotation_path}")


if __name__ == "__main__":
    main()

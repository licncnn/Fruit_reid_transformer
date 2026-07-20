from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import (
    SegAnnotationRecord,
    SegPolygon,
    contour_to_polygon,
    load_seg_annotations,
    save_seg_annotations,
)


def canonical_key(pid: str, image_path: Path | str) -> str:
    stem = Path(image_path).stem
    if "__corn" in stem:
        stem = stem.split("__corn", 1)[0]
    if "__" in stem and stem.rsplit("__", 1)[-1].lower().startswith("corn"):
        maybe = stem.rsplit("__", 1)[0]
        if "__corn" in maybe:
            stem = maybe.split("__corn", 1)[0]
    return f"{pid.lower()}::{stem}"


def polygon_mask(record: SegAnnotationRecord, labels: set[str]) -> np.ndarray:
    mask = Image.new("L", (record.width, record.height), 0)
    draw = ImageDraw.Draw(mask)
    for polygon in record.polygons:
        if polygon.label not in labels or len(polygon.points) < 3:
            continue
        draw.polygon([(float(x), float(y)) for x, y in polygon.points], fill=255)
    return np.asarray(mask, dtype=np.uint8)


def merged_polygons_from_record(record: SegAnnotationRecord, source: str) -> list[SegPolygon]:
    mask = polygon_mask(record, {"corn_visible"})
    if not np.any(mask > 0):
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = max(1.0, float(record.width * record.height))
    min_area = max(64.0, image_area * 0.002)
    polygons: list[SegPolygon] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if float(cv2.contourArea(contour)) < min_area:
            continue
        points = contour_to_polygon(contour, epsilon_ratio=0.003, max_points=160)
        if len(points) >= 3:
            polygons.append(SegPolygon(label="corn_visible", points=points, source=source))
    return polygons


def choose_records(annotation_paths: list[Path]) -> tuple[dict[str, SegAnnotationRecord], dict[str, dict[str, str]]]:
    chosen: dict[str, SegAnnotationRecord] = {}
    provenance: dict[str, dict[str, str]] = {}
    for priority, path in enumerate(annotation_paths):
        records = load_seg_annotations(path)
        for record in records.values():
            if record.skipped:
                continue
            if not any(poly.label == "corn_visible" and len(poly.points) >= 3 for poly in record.polygons):
                continue
            key = canonical_key(record.pid, record.image_path)
            # Later paths have higher priority. Put review/corrections last.
            if key in chosen and priority < int(provenance[key]["priority"]):
                continue
            chosen[key] = record
            provenance[key] = {"source_annotation": str(path), "priority": str(priority)}
    return chosen, provenance


def make_preview_sheet(records: list[SegAnnotationRecord], out_path: Path, limit: int = 120) -> None:
    import math

    thumb = (220, 320)
    label_h = 44
    cols = 5
    selected = records[:limit]
    rows = max(1, math.ceil(len(selected) / cols))
    sheet = Image.new("RGB", (cols * thumb[0], 34 + rows * (thumb[1] + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), "Merged corn_visible annotations: image + union polygon overlay", fill=(0, 0, 0))
    for idx, record in enumerate(selected):
        col = idx % cols
        rr = idx // cols
        x = col * thumb[0]
        y = 34 + rr * (thumb[1] + label_h)
        try:
            with Image.open(record.image_path) as image:
                image = image.convert("RGBA")
        except Exception:
            continue
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for polygon in record.polygons:
            pts = [(float(px), float(py)) for px, py in polygon.points]
            od.polygon(pts, fill=(40, 180, 255, 85))
            od.line(pts + [pts[0]], fill=(40, 180, 255, 255), width=4)
        preview = Image.alpha_composite(image, overlay).convert("RGB")
        preview.thumbnail(thumb, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", thumb, (245, 245, 245))
        canvas.paste(preview, ((thumb[0] - preview.width) // 2, (thumb[1] - preview.height) // 2))
        sheet.paste(canvas, (x, y))
        draw.text((x + 4, y + thumb[1] + 4), f"{record.pid} polys={len(record.polygons)}", fill=(0, 0, 0))
        draw.text((x + 4, y + thumb[1] + 22), Path(record.image_path).name[:32], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge corn_visible annotation sets with manual/review annotations taking priority.")
    parser.add_argument(
        "--annotation-path",
        type=Path,
        action="append",
        default=[
            Path("data/corn_yolo_visible_v3_annotations/corn_visible_v3_annotations.jsonl"),
            Path("data/corn_yolo_visible_v4_yolocrop_annotations/corn_visible_v4_yolocrop_annotations.jsonl"),
            Path("data/corn_yolo_visible_unlabeled_review_v1_annotations/corn_visible_unlabeled_review_v1.jsonl"),
        ],
    )
    parser.add_argument("--out-path", type=Path, default=Path("data/corn_yolo_visible_merged_v5_annotations/corn_visible_merged_v5.jsonl"))
    parser.add_argument("--preview-dir", type=Path, default=Path("outputs/analysis/corn_visible_merged_v5_annotations"))
    args = parser.parse_args()

    chosen, provenance = choose_records(args.annotation_path)
    merged_records: dict[str, SegAnnotationRecord] = {}
    multi_before = 0
    multi_after = 0
    for key, record in sorted(chosen.items()):
        if sum(1 for poly in record.polygons if poly.label == "corn_visible") > 1:
            multi_before += 1
        source = "manual_union" if any(poly.source == "manual" for poly in record.polygons) else "prelabel_union"
        polygons = merged_polygons_from_record(record, source=source)
        if len(polygons) > 1:
            multi_after += 1
        merged_records[str(record.image_path)] = SegAnnotationRecord(
            image_path=record.image_path,
            width=record.width,
            height=record.height,
            pid=record.pid,
            polygons=polygons,
            skipped=False,
            note=json.dumps(provenance[key], ensure_ascii=False),
        )

    save_seg_annotations(args.out_path, merged_records)
    summary = {
        "annotation_paths": [str(path) for path in args.annotation_path],
        "out_path": str(args.out_path),
        "records": len(merged_records),
        "multi_polygon_records_before_union": multi_before,
        "multi_polygon_records_after_union": multi_after,
    }
    args.out_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_preview_sheet(list(merged_records.values()), args.preview_dir / "merged_v5_preview_first120.jpg", limit=120)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

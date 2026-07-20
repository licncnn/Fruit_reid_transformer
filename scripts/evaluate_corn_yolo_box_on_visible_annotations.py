from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_corn_yolo_box_seg_full_dataset import BoxCandidate, choose_primary_box, detect_boxes
from scripts.corn_yolo_seg_utils import imread_rgb


def polygon_mask(width: int, height: int, polygons: list[dict]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        if polygon.get("label") != "corn_visible":
            continue
        points = polygon.get("points") or []
        if len(points) < 3:
            continue
        contour = np.asarray(points, dtype=np.float32).round().astype(np.int32)
        cv2.fillPoly(mask, [contour], 1)
    return mask


def box_mask(width: int, height: int, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = box
    mask[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)] = 1
    return mask


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def polygon_sources(polygons: list[dict]) -> str:
    values = sorted({str(poly.get("source", "")) for poly in polygons if poly.get("label") == "corn_visible"})
    return ",".join(values)


def draw_overlay(
    image: Image.Image,
    gt_mask: np.ndarray,
    pred: BoxCandidate | None,
    gt_box: tuple[int, int, int, int],
    out_path: Path,
    title: str,
) -> None:
    overlay = image.convert("RGBA")
    gt_alpha = Image.fromarray((gt_mask * 70).astype(np.uint8), mode="L")
    green = Image.new("RGBA", overlay.size, (40, 220, 80, 90))
    overlay = Image.composite(green, overlay, gt_alpha)
    draw = ImageDraw.Draw(overlay)
    gx1, gy1, gx2, gy2 = gt_box
    draw.rectangle((gx1, gy1, gx2, gy2), outline=(40, 220, 80, 255), width=4)
    if pred is not None:
        px1, py1, px2, py2 = pred.xyxy
        draw.rectangle((px1, py1, px2, py2), outline=(255, 40, 40, 255), width=5)
        draw.text((px1 + 6, py1 + 6), f"pred {pred.score:.2f}", fill=(255, 40, 40, 255))
    draw.text((8, 8), title, fill=(0, 0, 0, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(out_path, quality=92)


def make_sheet(rows: list[dict], out_path: Path, title: str, limit: int = 80) -> None:
    selected = rows[:limit]
    thumb_size = (240, 300)
    label_h = 64
    columns = 4
    sheet_rows = math.ceil(len(selected) / columns) or 1
    sheet = Image.new("RGB", (columns * thumb_size[0], 42 + sheet_rows * (thumb_size[1] + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(0, 0, 0))
    for index, row in enumerate(selected):
        col = index % columns
        rr = index // columns
        x = col * thumb_size[0]
        y = 42 + rr * (thumb_size[1] + label_h)
        image = Image.open(row["overlay_path"]).convert("RGB")
        image.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", thumb_size, (245, 245, 245))
        canvas.paste(image, ((thumb_size[0] - image.width) // 2, (thumb_size[1] - image.height) // 2))
        sheet.paste(canvas, (x, y))
        draw.text((x + 4, y + thumb_size[1] + 4), f"{row['pid']} cover={row['gt_coverage']:.3f} IoU={row['box_iou']:.3f}", fill=(0, 0, 0))
        draw.text((x + 4, y + thumb_size[1] + 22), f"score={row['pred_score']:.2f} src={row['polygon_source']}", fill=(0, 0, 0))
        draw.text((x + 4, y + thumb_size[1] + 40), Path(row["image_path"]).name[:34], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def summarize(rows: list[dict], name: str) -> dict[str, object]:
    if not rows:
        return {"name": name, "n": 0}
    covers = np.asarray([float(row["gt_coverage"]) for row in rows], dtype=np.float32)
    ious = np.asarray([float(row["box_iou"]) for row in rows], dtype=np.float32)
    return {
        "name": name,
        "n": len(rows),
        "coverage_ge_090": int((covers >= 0.90).sum()),
        "coverage_ge_095": int((covers >= 0.95).sum()),
        "coverage_mean": float(covers.mean()),
        "coverage_median": float(np.median(covers)),
        "coverage_min": float(covers.min()),
        "iou_mean": float(ious.mean()),
        "iou_median": float(np.median(ious)),
        "missing_pred": int(sum(1 for row in rows if row["pred_missing"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO box coverage against corn_visible polygon annotations.")
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_v3_annotations/corn_visible_v3_annotations.jsonl"))
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/runs/detect/corn_yolo_v1/weights/best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_yolo_box_eval_on_visible_v3"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--box-pad", type=int, default=12)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("This script requires ultralytics.") from exc

    records = [json.loads(line) for line in args.annotation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = YOLO(str(args.weights))
    rows: list[dict] = []
    for index, record in enumerate(records, start=1):
        image_path = Path(record["image_path"])
        rgb = imread_rgb(image_path)
        image = Image.fromarray(rgb, mode="RGB")
        width, height = image.size
        gt_mask = polygon_mask(width, height, record.get("polygons", []))
        gt_area = int(gt_mask.sum())
        if gt_area <= 0:
            continue
        candidates = detect_boxes(model, image_path, width, height, args.imgsz, args.conf, args.device, args.box_pad)
        pred = choose_primary_box(candidates, width, height)
        gt_box = bbox_from_mask(gt_mask)
        if pred is None:
            pred_mask = np.zeros_like(gt_mask)
            pred_box = (0, 0, 0, 0)
            pred_score = 0.0
        else:
            pred_mask = box_mask(width, height, pred.xyxy)
            pred_box = pred.xyxy
            pred_score = pred.score
        coverage = float(((gt_mask > 0) & (pred_mask > 0)).sum() / max(gt_area, 1))
        iou = box_iou(gt_box, pred_box)
        source = polygon_sources(record.get("polygons", []))
        pid = str(record.get("pid", image_path.parent.name))
        overlay_path = args.out_dir / "overlays" / pid / f"{image_path.stem}_box_eval.jpg"
        title = f"green=GT polygon red=YOLO box cover={coverage:.3f} iou={iou:.3f}"
        draw_overlay(image, gt_mask, pred, gt_box, overlay_path, title)
        rows.append(
            {
                "image_path": str(image_path),
                "pid": pid,
                "polygon_source": source,
                "gt_area": gt_area,
                "gt_box": list(gt_box),
                "pred_box": list(pred_box),
                "pred_score": float(pred_score),
                "pred_candidates": len(candidates),
                "pred_missing": pred is None,
                "gt_coverage": coverage,
                "box_iou": iou,
                "overlay_path": str(overlay_path),
            }
        )
        if index % 50 == 0:
            print(f"processed={index}/{len(records)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "box_eval.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    worst = sorted(rows, key=lambda row: (float(row["gt_coverage"]), float(row["box_iou"])))
    make_sheet(worst, args.out_dir / "box_eval_worst_coverage.jpg", "Worst YOLO-box coverage on corn_visible annotations")
    manual_rows = [row for row in rows if row["polygon_source"] == "manual"]
    make_sheet(
        sorted(manual_rows, key=lambda row: (float(row["gt_coverage"]), float(row["box_iou"]))),
        args.out_dir / "box_eval_worst_manual_coverage.jpg",
        "Worst YOLO-box coverage on manual corn_visible annotations",
    )
    summary = {
        "annotation_path": str(args.annotation_path),
        "weights": str(args.weights),
        "all": summarize(rows, "all"),
        "manual": summarize(manual_rows, "manual"),
        "non_manual": summarize([row for row in rows if row["polygon_source"] != "manual"], "non_manual"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

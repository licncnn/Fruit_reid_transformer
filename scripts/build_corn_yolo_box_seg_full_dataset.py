from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_corn_yolo_seg_reid_dataset import result_masks_by_class
from scripts.corn_yolo_seg_utils import IMAGE_EXTENSIONS, infer_pid_from_path, imread_rgb


@dataclass(frozen=True)
class BoxCandidate:
    xyxy: tuple[int, int, int, int]
    score: float
    label: str

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.xyxy
        return max(0, x2 - x1) * max(0, y2 - y1)


def iter_images(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def save_rgb(image: Image.Image, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.convert("RGB").save(path, quality=quality, subsampling=0)
    else:
        image.save(path)


def clamp_box(box: tuple[float, float, float, float], width: int, height: int, pad: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, int(round(x1)) - pad),
        max(0, int(round(y1)) - pad),
        min(width, int(round(x2)) + pad),
        min(height, int(round(y2)) + pad),
    )


def detect_boxes(model, image_path: Path, width: int, height: int, imgsz: int, conf: float, device: str | None, pad: int) -> list[BoxCandidate]:
    result = model.predict(str(image_path), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    names = getattr(result, "names", {}) or {}
    candidates: list[BoxCandidate] = []
    if result.boxes is None:
        return candidates
    for box in result.boxes:
        xyxy_f = tuple(float(value) for value in box.xyxy[0].tolist())
        score = float(box.conf[0])
        cls = int(box.cls[0]) if box.cls is not None else -1
        candidates.append(BoxCandidate(clamp_box(xyxy_f, width, height, pad), score, str(names.get(cls, cls))))
    return candidates


def choose_primary_box(candidates: list[BoxCandidate], width: int, height: int) -> BoxCandidate | None:
    if not candidates:
        return None
    image_area = max(1.0, float(width * height))
    diag = max(1.0, float((width**2 + height**2) ** 0.5))

    def score(candidate: BoxCandidate) -> float:
        x1, y1, x2, y2 = candidate.xyxy
        area_ratio = candidate.area / image_area
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        center_dist = ((center_x - width / 2.0) ** 2 + (center_y - height / 2.0) ** 2) ** 0.5 / diag
        touches_edge = x1 <= 2 or y1 <= 2 or x2 >= width - 3 or y2 >= height - 3
        edge_penalty = 0.25 if touches_edge and area_ratio < 0.20 else 0.0
        tiny_penalty = 0.45 if area_ratio < 0.03 else 0.0
        return area_ratio + 0.25 * candidate.score - 0.35 * center_dist - edge_penalty - tiny_penalty

    return max(candidates, key=score)


def fallback_center_box(width: int, height: int, pad_ratio: float = 0.04) -> BoxCandidate:
    pad_x = int(width * pad_ratio)
    pad_y = int(height * pad_ratio)
    return BoxCandidate((pad_x, pad_y, width - pad_x, height - pad_y), 0.0, "fallback_full_image")


def draw_box_overlay(image: Image.Image, candidates: list[BoxCandidate], selected: BoxCandidate, path: Path) -> None:
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay, "RGBA")
    for candidate in candidates:
        color = (255, 180, 0, 210)
        width = 3
        if candidate == selected:
            color = (255, 40, 40, 235)
            width = 5
        x1, y1, x2, y2 = candidate.xyxy
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        draw.text((x1 + 6, y1 + 6), f"{candidate.label} {candidate.score:.2f}", fill=color)
    save_rgb(overlay, path, quality=92)


def draw_seg_overlay(image: Image.Image, mask: Image.Image, path: Path) -> None:
    rgb = image.convert("RGB")
    overlay = rgb.convert("RGBA")
    mask_arr = np.asarray(mask, dtype=np.uint8)
    tint = Image.new("RGBA", overlay.size, (40, 180, 255, 70))
    overlay = Image.composite(tint, overlay, mask)
    contours, _hierarchy = cv2.findContours(mask_arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    draw = ImageDraw.Draw(overlay)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        if cv2.contourArea(contour) < 64:
            continue
        epsilon = max(1.0, 0.004 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        points = [(float(x), float(y)) for x, y in approx]
        draw.line(points + [points[0]], fill=(40, 180, 255, 255), width=3)
    save_rgb(overlay.convert("RGB"), path, quality=92)


def mask_geometry(mask: Image.Image) -> dict[str, float]:
    array = np.asarray(mask, dtype=np.uint8) > 127
    if not array.any():
        return {
            "coverage": 0.0,
            "bbox_width_ratio": 0.0,
            "bbox_height_ratio": 0.0,
            "long_axis_ratio": 0.0,
        }
    height, width = array.shape
    ys, xs = np.where(array)
    bbox_width_ratio = float((xs.max() - xs.min() + 1) / max(1, width))
    bbox_height_ratio = float((ys.max() - ys.min() + 1) / max(1, height))
    return {
        "coverage": float(array.mean()),
        "bbox_width_ratio": bbox_width_ratio,
        "bbox_height_ratio": bbox_height_ratio,
        "long_axis_ratio": max(bbox_width_ratio, bbox_height_ratio),
    }


def mask_quality(mask: Image.Image) -> float:
    geom = mask_geometry(mask)
    coverage = geom["coverage"]
    long_axis = geom["long_axis_ratio"]
    if coverage <= 0.0:
        return -1.0
    low_penalty = max(0.0, 0.24 - coverage) * 1.4
    high_penalty = max(0.0, coverage - 0.82) * 1.2
    short_penalty = max(0.0, 0.70 - long_axis) * 1.0
    return long_axis + 0.35 * coverage - low_penalty - high_penalty - short_penalty


def infer_visible_mask(seg_model, crop: Image.Image, args: argparse.Namespace) -> tuple[Image.Image, dict[str, object]]:
    candidates: list[dict[str, object]] = []
    image_sizes = [int(args.seg_imgsz)]
    if args.seg_imgsz_alt is not None and int(args.seg_imgsz_alt) not in image_sizes:
        image_sizes.append(int(args.seg_imgsz_alt))
    for imgsz in image_sizes:
        result = seg_model.predict(crop, imgsz=imgsz, conf=args.seg_conf, device=args.device, verbose=False)[0]
        masks = result_masks_by_class(result, crop.size, conf=args.seg_conf, class_names=["corn_visible"])
        mask = masks["corn_visible"]
        geom = mask_geometry(mask)
        candidates.append(
            {
                "imgsz": imgsz,
                "mask": mask,
                "quality": mask_quality(mask),
                **geom,
            }
        )
    selected = max(candidates, key=lambda item: float(item["quality"]))
    metadata = {
        "seg_selected_imgsz": int(selected["imgsz"]),
        "seg_selected_quality": float(selected["quality"]),
        "seg_candidates": [
            {
                "imgsz": int(item["imgsz"]),
                "quality": float(item["quality"]),
                "coverage": float(item["coverage"]),
                "long_axis_ratio": float(item["long_axis_ratio"]),
            }
            for item in candidates
        ],
    }
    return selected["mask"], metadata


def process_one(
    image_path: Path,
    input_root: Path,
    out_root: Path,
    box_model,
    seg_model,
    args: argparse.Namespace,
) -> dict[str, object]:
    rgb = imread_rgb(image_path)
    image = Image.fromarray(rgb, mode="RGB")
    width, height = image.size
    pid = infer_pid_from_path(image_path)
    rel_stem = image_path.stem

    box_candidates = detect_boxes(box_model, image_path, width, height, args.box_imgsz, args.box_conf, args.device, args.box_pad)
    selected = choose_primary_box(box_candidates, width, height)
    used_fallback = selected is None
    if selected is None:
        selected = fallback_center_box(width, height)

    x1, y1, x2, y2 = selected.xyxy
    crop = image.crop((x1, y1, x2, y2))
    mask, seg_metadata = infer_visible_mask(seg_model, crop, args)
    mask_array = np.asarray(mask, dtype=np.uint8)
    mask_coverage = float((mask_array > 127).mean()) if mask_array.size else 0.0
    if mask_coverage <= 0.0 and args.fallback_empty_mask:
        mask = Image.new("L", crop.size, 255)
        mask_array = np.asarray(mask, dtype=np.uint8)
        mask_coverage = 1.0

    visible = Image.composite(crop, Image.new("RGB", crop.size, (255, 255, 255)), mask)

    crop_path = out_root / "box_crops" / pid / f"{rel_stem}__{pid}.jpg"
    white_path = out_root / "corn_visible_white" / "images" / pid / f"{rel_stem}__{pid}.jpg"
    mask_path = out_root / "masks" / "corn_visible" / pid / f"{rel_stem}__{pid}.png"
    box_overlay_path = out_root / "box_overlays" / pid / f"{rel_stem}__{pid}_box.jpg"
    seg_overlay_path = out_root / "overlays" / pid / f"{rel_stem}__{pid}_overlay.jpg"

    save_rgb(crop, crop_path)
    save_rgb(visible, white_path)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)
    draw_box_overlay(image, box_candidates, selected, box_overlay_path)
    draw_seg_overlay(crop, mask, seg_overlay_path)

    return {
        "source": str(image_path),
        "pid": pid,
        "box_crop": str(crop_path),
        "corn_visible_white": str(white_path),
        "mask": str(mask_path),
        "box_overlay": str(box_overlay_path),
        "overlay": str(seg_overlay_path),
        "box_xyxy": list(selected.xyxy),
        "box_score": float(selected.score),
        "box_label": selected.label,
        "box_candidates": len(box_candidates),
        "box_used_fallback": bool(used_fallback),
        "mask_coverage": float(mask_coverage),
        **seg_metadata,
        "source_rel": str(image_path.relative_to(input_root)),
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full corn preprocessing: YOLO box crop -> YOLO-seg visible mask -> white-background ReID images.")
    parser.add_argument("--input-root", type=Path, default=Path("data/玉米dataset"))
    parser.add_argument("--out-root", type=Path, default=Path("data/corn_yolo_box_seg_full_yumi_v1"))
    parser.add_argument("--box-weights", type=Path, default=Path("runs/detect/runs/detect/corn_yolo_v1/weights/best.pt"))
    parser.add_argument("--seg-weights", type=Path, default=Path("runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v4_yolocrop/weights/best.pt"))
    parser.add_argument("--box-imgsz", type=int, default=960)
    parser.add_argument("--seg-imgsz", type=int, default=640)
    parser.add_argument("--seg-imgsz-alt", type=int, default=None)
    parser.add_argument("--box-conf", type=float, default=0.15)
    parser.add_argument("--seg-conf", type=float, default=0.15)
    parser.add_argument("--box-pad", type=int, default=12)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fallback-empty-mask", action="store_true")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("This script requires ultralytics.") from exc

    input_root = args.input_root.resolve()
    out_root = args.out_root
    image_paths = iter_images(input_root)
    if args.limit is not None:
        image_paths = image_paths[: max(0, int(args.limit))]

    box_model = YOLO(str(args.box_weights))
    seg_model = YOLO(str(args.seg_weights))

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for index, image_path in enumerate(image_paths, start=1):
        try:
            rows.append(process_one(image_path.resolve(), input_root, out_root, box_model, seg_model, args))
        except Exception as exc:
            failures.append({"source": str(image_path), "error": str(exc)})
        if index % 50 == 0:
            print(f"processed={index}/{len(image_paths)} ok={len(rows)} failures={len(failures)}", flush=True)

    write_jsonl(out_root / "manifest.jsonl", rows)
    write_jsonl(out_root / "failures.jsonl", failures)

    low_mask = sum(1 for row in rows if float(row["mask_coverage"]) < 0.15)
    high_mask = sum(1 for row in rows if float(row["mask_coverage"]) > 0.85)
    fallback_boxes = sum(1 for row in rows if bool(row["box_used_fallback"]))
    print(
        "done "
        f"images={len(image_paths)} ok={len(rows)} failures={len(failures)} "
        f"fallback_boxes={fallback_boxes} low_mask_lt015={low_mask} high_mask_gt085={high_mask} "
        f"out={out_root}"
    )


if __name__ == "__main__":
    main()

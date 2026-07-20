from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import apply_masks_to_image, draw_annotation_preview, infer_pid_from_path, iter_crop_images


def primary_mask_score(mask: np.ndarray, score: float) -> float:
    height, width = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return -1.0
    image_area = max(1.0, float(width * height))
    area_ratio = float(len(xs)) / image_area
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    diag = max(1.0, float((width**2 + height**2) ** 0.5))
    center_dist = ((center_x - width / 2.0) ** 2 + (center_y - height / 2.0) ** 2) ** 0.5 / diag
    touches_edge = x1 <= 2 or y1 <= 2 or x2 >= width - 3 or y2 >= height - 3
    edge_penalty = 0.22 if touches_edge and area_ratio < 0.28 else 0.0
    tiny_penalty = 0.35 if area_ratio < 0.05 else 0.0
    return area_ratio + 0.18 * float(score) - 0.35 * center_dist - edge_penalty - tiny_penalty


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bbox_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter / min(area_a, area_b))


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return binary * 255
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def merge_visible_masks(candidates: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Merge multiple corn_visible masks that describe the same boxed corn body."""
    valid: list[tuple[np.ndarray, float, tuple[int, int, int, int], float]] = []
    for binary, score in candidates:
        mask = (binary > 0).astype(np.uint8) * 255
        bbox = mask_bbox(mask)
        if bbox is None:
            continue
        area_ratio = float((mask > 0).mean())
        if area_ratio < 0.003:
            continue
        valid.append((mask, float(score), bbox, area_ratio))
    if not valid:
        return candidates[0][0] if candidates else np.zeros((1, 1), dtype=np.uint8)

    # The most complete visible-corn prediction is often lower confidence than
    # a partial high-confidence prediction, so anchor on coverage first.
    anchor_mask, _anchor_score, anchor_bbox, _anchor_area = max(
        valid,
        key=lambda item: (item[3], bbox_overlap_ratio(item[2], (0, 0, item[0].shape[1], item[0].shape[0])), item[1]),
    )
    union = np.zeros_like(anchor_mask, dtype=np.uint8)
    for mask, score, bbox, area_ratio in valid:
        pixel_inter = np.logical_and(mask > 0, anchor_mask > 0).sum()
        min_area = max(1, min(int((mask > 0).sum()), int((anchor_mask > 0).sum())))
        pixel_overlap = float(pixel_inter / min_area)
        box_overlap = bbox_overlap_ratio(bbox, anchor_bbox)
        if mask is anchor_mask or pixel_overlap >= 0.08 or box_overlap >= 0.18 or (score >= 0.25 and area_ratio >= 0.03):
            union = np.maximum(union, mask)

    kernel_size = max(3, int(round(min(union.shape[:2]) * 0.006)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel, iterations=1)
    return keep_largest_component(union)


def result_masks_by_class(result, image_size: tuple[int, int], conf: float, class_names: list[str]) -> dict[str, Image.Image]:
    width, height = image_size
    masks = {name: np.zeros((height, width), dtype=np.uint8) for name in class_names}
    names = getattr(result, "names", {}) or {}
    if result.masks is None or result.boxes is None:
        return {key: Image.fromarray(value, mode="L") for key, value in masks.items()}

    mask_data = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()
    candidates: dict[str, list[tuple[np.ndarray, float]]] = {name: [] for name in class_names}
    for mask, class_id, score in zip(mask_data, classes, scores):
        if float(score) < conf:
            continue
        label = str(names.get(int(class_id), class_id))
        if label not in masks:
            continue
        mask_resized = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        binary = (mask_resized > 0.5).astype(np.uint8) * 255
        candidates[label].append((binary, float(score)))
    for label, label_candidates in candidates.items():
        if not label_candidates:
            continue
        if label == "corn_visible":
            masks[label] = merge_visible_masks(label_candidates)
        else:
            for binary, _score in label_candidates:
                masks[label] = np.maximum(masks[label], binary)
    return {key: Image.fromarray(value, mode="L") for key, value in masks.items()}


def save_overlay(image: Image.Image, masks: dict[str, Image.Image], path: Path) -> None:
    from scripts.corn_yolo_seg_utils import SegPolygon

    polygons: list[SegPolygon] = []
    for label, mask in masks.items():
        array = np.asarray(mask, dtype=np.uint8)
        contours, _hierarchy = cv2.findContours(array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(contour) < 64:
                continue
            epsilon = max(1.0, 0.004 * cv2.arcLength(contour, True))
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            polygons.append(SegPolygon(label=label, points=[(float(x), float(y)) for x, y in approx], source="pred"))
    overlay = draw_annotation_preview(image, polygons)
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build kernel-only and kernel+husk corn ReID inputs from a YOLO-seg model.")
    parser.add_argument("--input-root", type=Path, default=Path("data/corn_yolo_box_reid_rotated_v1/images_crop"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("data/corn_yolo_seg_reid_v1"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--classes", nargs="+", default=None, help="Class names in the trained YOLO-seg model. Use corn_visible for single-class visible-corn segmentation.")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("This script requires ultralytics. Install it before running YOLO-seg inference.") from exc

    model = YOLO(str(args.weights))
    class_names = args.classes or [str(model.names[index]) for index in sorted(model.names)]
    image_paths = iter_crop_images(args.input_root, limit=args.limit, shuffle=False)
    manifest: list[dict] = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            result = model.predict(str(image_path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            masks = result_masks_by_class(result, image.size, conf=args.conf, class_names=class_names)
            pid = infer_pid_from_path(image_path)
            rel_name = image_path.name

            if "corn_visible" in masks:
                visible_out = args.out_root / "corn_visible_white" / "images" / pid / rel_name
                mask_visible_out = args.out_root / "masks" / "corn_visible" / pid / f"{image_path.stem}.png"
                visible = Image.composite(image, Image.new("RGB", image.size, (255, 255, 255)), masks["corn_visible"])
                outputs = [(visible_out, visible), (mask_visible_out, masks["corn_visible"])]
                kernel_out = visible_out
                husk_out = None
                overlay_masks = {"corn_visible": masks["corn_visible"]}
            else:
                kernel_only = apply_masks_to_image(image, masks["kernel"], masks["husk"], mode="kernel-only")
                kernel_husk = apply_masks_to_image(image, masks["kernel"], masks["husk"], mode="kernel-husk")
                kernel_out = args.out_root / "kernel_only" / "images" / pid / rel_name
                husk_out = args.out_root / "kernel_husk" / "images" / pid / rel_name
                mask_kernel_out = args.out_root / "masks" / "kernel" / pid / f"{image_path.stem}.png"
                mask_husk_out = args.out_root / "masks" / "husk" / pid / f"{image_path.stem}.png"
                outputs = [(kernel_out, kernel_only), (husk_out, kernel_husk), (mask_kernel_out, masks["kernel"]), (mask_husk_out, masks["husk"])]
                overlay_masks = {"kernel": masks["kernel"], "husk": masks["husk"]}
            overlay_out = args.out_root / "overlays" / pid / f"{image_path.stem}_overlay.jpg"
            for out_path, out_image in outputs:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_image.save(out_path, quality=95 if out_path.suffix.lower() in {".jpg", ".jpeg"} else None)
            save_overlay(image, overlay_masks, overlay_out)

            manifest.append(
                {
                    "source": str(image_path),
                    "pid": pid,
                    "kernel_only": str(kernel_out),
                    "kernel_husk": str(husk_out) if husk_out is not None else "",
                    "overlay": str(overlay_out),
                }
            )

    args.out_root.mkdir(parents=True, exist_ok=True)
    with (args.out_root / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Processed {len(manifest)} images into {args.out_root}")


if __name__ == "__main__":
    main()

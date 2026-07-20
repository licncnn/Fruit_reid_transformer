from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from scripts.process_corn_yolo_sam import IMAGE_EXTENSIONS


DEFAULT_CLASS_NAMES = ["kernel", "husk"]
VISIBLE_CLASS_NAMES = ["corn_visible"]
CLASS_TO_ID = {name: index for index, name in enumerate(DEFAULT_CLASS_NAMES)}
ID_TO_CLASS = {value: key for key, value in CLASS_TO_ID.items()}
CLASS_COLORS = {
    "kernel": (255, 190, 30),
    "husk": (45, 190, 90),
    "corn_visible": (40, 180, 255),
}


@dataclass(frozen=True)
class SegPolygon:
    label: str
    points: list[tuple[float, float]]
    source: str = "manual"

    def valid(self, class_names: Iterable[str] | None = None) -> bool:
        allowed = set(class_names or DEFAULT_CLASS_NAMES)
        return self.label in allowed and len(self.points) >= 3


@dataclass(frozen=True)
class SegAnnotationRecord:
    image_path: Path
    width: int
    height: int
    pid: str
    polygons: list[SegPolygon]
    skipped: bool = False
    note: str = ""


def infer_pid_from_path(image_path: Path) -> str:
    parent = image_path.parent.name
    if parent.lower().startswith("corn"):
        return parent
    stem = image_path.stem
    if "__corn" in stem:
        return "corn" + stem.rsplit("__corn", 1)[-1].split("_", 1)[0]
    return parent


def iter_crop_images(input_root: Path, limit: int | None = None, shuffle: bool = False) -> list[Path]:
    images = sorted(
        path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if shuffle:
        random.Random(2027).shuffle(images)
    if limit is not None:
        images = images[: max(0, int(limit))]
    return images


def record_from_image(image_path: Path, polygons: list[SegPolygon] | None = None, skipped: bool = False) -> SegAnnotationRecord:
    with Image.open(image_path) as image:
        width, height = image.size
    return SegAnnotationRecord(
        image_path=image_path.resolve(),
        width=width,
        height=height,
        pid=infer_pid_from_path(image_path),
        polygons=polygons or [],
        skipped=skipped,
    )


def imread_rgb(image_path: Path) -> np.ndarray:
    """Read an image as RGB while supporting non-ASCII Windows paths."""
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    if raw.size == 0:
        raise FileNotFoundError(f"Cannot read empty or missing image: {image_path}")
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot decode image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def polygon_to_payload(polygon: SegPolygon) -> dict:
    return {
        "label": polygon.label,
        "points": [[float(x), float(y)] for x, y in polygon.points],
        "source": polygon.source,
    }


def record_to_payload(record: SegAnnotationRecord) -> dict:
    return {
        "image_path": str(record.image_path),
        "width": int(record.width),
        "height": int(record.height),
        "pid": record.pid,
        "polygons": [polygon_to_payload(polygon) for polygon in record.polygons],
        "skipped": bool(record.skipped),
        "note": record.note,
    }


def polygon_from_payload(payload: dict) -> SegPolygon:
    return SegPolygon(
        label=str(payload["label"]),
        points=[(float(x), float(y)) for x, y in payload.get("points", [])],
        source=str(payload.get("source", "manual")),
    )


def record_from_payload(payload: dict) -> SegAnnotationRecord:
    return SegAnnotationRecord(
        image_path=Path(payload["image_path"]).resolve(),
        width=int(payload["width"]),
        height=int(payload["height"]),
        pid=str(payload.get("pid") or infer_pid_from_path(Path(payload["image_path"]))),
        polygons=[polygon_from_payload(item) for item in payload.get("polygons", [])],
        skipped=bool(payload.get("skipped", False)),
        note=str(payload.get("note", "")),
    )


def load_seg_annotations(path: Path) -> dict[str, SegAnnotationRecord]:
    if not path.exists():
        return {}
    records: dict[str, SegAnnotationRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = record_from_payload(json.loads(line))
            records[str(record.image_path)] = record
    return records


def save_seg_annotations(path: Path, records: dict[str, SegAnnotationRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda record: str(record.image_path))
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in ordered:
            handle.write(json.dumps(record_to_payload(record), ensure_ascii=False) + "\n")


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def class_names_to_ids(class_names: Iterable[str] | None = None) -> dict[str, int]:
    names = list(class_names or DEFAULT_CLASS_NAMES)
    if not names:
        raise ValueError("At least one class name is required.")
    return {name: index for index, name in enumerate(names)}


def normalize_polygon_yolo(
    polygon: SegPolygon,
    width: int,
    height: int,
    class_names: Iterable[str] | None = None,
) -> str:
    class_to_id = class_names_to_ids(class_names)
    if not polygon.valid(class_to_id):
        raise ValueError(f"Invalid polygon for YOLO-seg export: {polygon}")
    class_id = class_to_id[polygon.label]
    coords: list[str] = []
    for x, y in polygon.points:
        coords.append(f"{_clip01(x / float(width)):.6f}")
        coords.append(f"{_clip01(y / float(height)):.6f}")
    return f"{class_id} " + " ".join(coords)


def polygon_to_mask(polygons: Iterable[SegPolygon], size: tuple[int, int], labels: set[str] | None = None) -> Image.Image:
    width, height = size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    allowed = labels if labels is not None else set(DEFAULT_CLASS_NAMES) | set(VISIBLE_CLASS_NAMES)
    for polygon in polygons:
        if polygon.label not in allowed or len(polygon.points) < 3:
            continue
        points = [(float(x), float(y)) for x, y in polygon.points]
        draw.polygon(points, fill=255)
    return mask


def polygon_bounds(polygon: SegPolygon) -> tuple[float, float, float, float]:
    xs = [float(x) for x, _y in polygon.points]
    ys = [float(y) for _x, y in polygon.points]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(polygon: SegPolygon) -> float:
    if len(polygon.points) < 3:
        return 0.0
    points = np.asarray(polygon.points, dtype=np.float32)
    return float(abs(cv2.contourArea(points)))


def select_primary_polygon(
    polygons: Iterable[SegPolygon],
    width: int,
    height: int,
    class_name: str = "corn_visible",
) -> SegPolygon | None:
    candidates = [polygon for polygon in polygons if polygon.label == class_name and len(polygon.points) >= 3]
    if not candidates:
        return None
    image_area = max(1.0, float(width * height))
    center_x = width / 2.0
    center_y = height / 2.0
    diag = max(1.0, float((width**2 + height**2) ** 0.5))

    def score(polygon: SegPolygon) -> float:
        x1, y1, x2, y2 = polygon_bounds(polygon)
        area_ratio = polygon_area(polygon) / image_area
        poly_cx = (x1 + x2) / 2.0
        poly_cy = (y1 + y2) / 2.0
        center_dist = ((poly_cx - center_x) ** 2 + (poly_cy - center_y) ** 2) ** 0.5 / diag
        touches_edge = x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
        edge_penalty = 0.18 if touches_edge and area_ratio < 0.28 else 0.0
        tiny_penalty = 0.25 if area_ratio < 0.03 else 0.0
        return area_ratio - 0.35 * center_dist - edge_penalty - tiny_penalty

    return max(candidates, key=score)


def apply_masks_to_image(
    image: Image.Image,
    kernel_mask: Image.Image,
    husk_mask: Image.Image | None,
    mode: str,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    image = image.convert("RGB")
    if mode not in {"kernel-only", "kernel-husk"}:
        raise ValueError(f"Unsupported mode: {mode}")
    valid = kernel_mask.convert("L")
    if mode == "kernel-husk" and husk_mask is not None:
        valid = Image.fromarray(
            np.maximum(np.asarray(valid, dtype=np.uint8), np.asarray(husk_mask.convert("L"), dtype=np.uint8)),
            mode="L",
        )
    bg = Image.new("RGB", image.size, background)
    return Image.composite(image, bg, valid)


def draw_annotation_preview(image: Image.Image, polygons: Iterable[SegPolygon], alpha: float = 0.35) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    for index, polygon in enumerate(polygons):
        if len(polygon.points) < 3:
            continue
        color = CLASS_COLORS[polygon.label]
        fill = (*color, int(255 * alpha))
        points = [(float(x), float(y)) for x, y in polygon.points]
        draw_overlay.polygon(points, fill=fill)
    preview = Image.alpha_composite(base, overlay)
    draw_line = ImageDraw.Draw(preview)
    for index, polygon in enumerate(polygons):
        if len(polygon.points) < 3:
            continue
        color = CLASS_COLORS[polygon.label]
        outline = (*color, 255)
        points = [(float(x), float(y)) for x, y in polygon.points]
        draw_line.line(points + [points[0]], fill=outline, width=5, joint="curve")
        x0, y0 = points[0]
        draw_line.text((x0 + 4, y0 + 4), f"{index}:{polygon.label}", fill=outline)
    return preview.convert("RGB")


def contour_to_polygon(contour: np.ndarray, epsilon_ratio: float = 0.006, max_points: int = 80) -> list[tuple[float, float]]:
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, float(epsilon_ratio) * perimeter)
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if approx.shape[0] > max_points:
        step = int(math.ceil(approx.shape[0] / max_points))
        approx = approx[::step]
    return [(float(x), float(y)) for x, y in approx]


def _largest_polygons_from_mask(
    mask: np.ndarray,
    label: str,
    min_area_ratio: float,
    max_components: int,
    source: str,
) -> list[SegPolygon]:
    height, width = mask.shape[:2]
    min_area = max(32.0, float(height * width) * min_area_ratio)
    contours, _hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[SegPolygon] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:max_components]:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        points = contour_to_polygon(contour)
        if len(points) >= 3:
            polygons.append(SegPolygon(label=label, points=points, source=source))
    return polygons


def auto_prelabel_kernel_husk(image: Image.Image) -> list[SegPolygon]:
    """Generate rough editable polygons for single-corn crops.

    The heuristic intentionally favors under-complete but editable masks. It is
    only a prelabeling aid; manual review remains the source of truth.
    """
    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    non_white = ((v < 245) | (s > 18)).astype(np.uint8)
    corn_yellow = ((h >= 12) & (h <= 45) & (s >= 35) & (v >= 80) & (b >= 135)).astype(np.uint8)
    husk_green = (((h >= 35) & (h <= 95) & (s >= 18) & (v >= 45)) | ((a <= 126) & (b >= 120) & (s >= 12))).astype(np.uint8)

    kernel = (corn_yellow & non_white).astype(np.uint8) * 255
    husk = (husk_green & non_white & (1 - (kernel > 0).astype(np.uint8))).astype(np.uint8) * 255

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel = cv2.morphologyEx(kernel, cv2.MORPH_OPEN, open_kernel)
    kernel = cv2.morphologyEx(kernel, cv2.MORPH_CLOSE, close_kernel)
    husk = cv2.morphologyEx(husk, cv2.MORPH_OPEN, open_kernel)
    husk = cv2.morphologyEx(husk, cv2.MORPH_CLOSE, close_kernel)

    polygons: list[SegPolygon] = []
    polygons.extend(_largest_polygons_from_mask(kernel, "kernel", min_area_ratio=0.004, max_components=4, source="auto"))
    polygons.extend(_largest_polygons_from_mask(husk, "husk", min_area_ratio=0.004, max_components=4, source="auto"))
    return polygons


def auto_prelabel_corn_visible(image: Image.Image) -> list[SegPolygon]:
    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    yellow = (h >= 10) & (h <= 48) & (s >= 20) & (v >= 55)
    green = (h >= 35) & (h <= 100) & (s >= 12) & (v >= 45)
    non_bg = (gray < 248) | (s > 16)
    mask = ((yellow | green | non_bg) & (v > 25)).astype(np.uint8) * 255
    height, width = mask.shape[:2]
    open_size = max(5, int(round(min(width, height) * 0.012)))
    close_size = max(13, int(round(min(width, height) * 0.035)))
    if open_size % 2 == 0:
        open_size += 1
    if close_size % 2 == 0:
        close_size += 1
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    polygons = _largest_polygons_from_mask(mask, "corn_visible", min_area_ratio=0.015, max_components=2, source="auto")
    if polygons:
        return polygons
    # Fallback: the crop itself is already a single-corn box, so provide an
    # editable inset polygon rather than forcing the user to start empty.
    margin_x = width * 0.06
    margin_y = height * 0.03
    return [
        SegPolygon(
            label="corn_visible",
            points=[
                (margin_x, margin_y),
                (width - margin_x, margin_y),
                (width - margin_x, height - margin_y),
                (margin_x, height - margin_y),
            ],
            source="auto_box",
        )
    ]


def split_records(
    records: list[SegAnnotationRecord],
    val_ratio: float,
    class_names: Iterable[str] | None = None,
) -> tuple[list[SegAnnotationRecord], list[SegAnnotationRecord]]:
    class_to_id = class_names_to_ids(class_names)
    records = [record for record in records if not record.skipped and any(polygon.valid(class_to_id) for polygon in record.polygons)]
    if not records:
        raise ValueError("No valid segmentation annotations to export.")
    by_pid: dict[str, list[SegAnnotationRecord]] = {}
    for record in records:
        by_pid.setdefault(record.pid, []).append(record)
    pids = sorted(by_pid)
    random.Random(2027).shuffle(pids)
    val_count = int(round(len(pids) * float(val_ratio)))
    if val_ratio > 0.0 and val_count == 0 and len(pids) > 1:
        val_count = 1
    val_pids = set(pids[:val_count])
    train: list[SegAnnotationRecord] = []
    val: list[SegAnnotationRecord] = []
    for pid in sorted(by_pid):
        target = val if pid in val_pids else train
        target.extend(sorted(by_pid[pid], key=lambda item: str(item.image_path)))
    if not train and val:
        train.append(val.pop())
    return train, val


def _unique_image_name(record: SegAnnotationRecord) -> str:
    safe_pid = record.pid.replace("/", "_").replace("\\", "_")
    if safe_pid.lower() in record.image_path.stem.lower():
        return record.image_path.name
    return f"{safe_pid}__{record.image_path.stem}{record.image_path.suffix.lower()}"


def export_yolo_seg_dataset(
    records: dict[str, SegAnnotationRecord] | Iterable[SegAnnotationRecord],
    out_root: Path,
    val_ratio: float = 0.2,
    class_names: Iterable[str] | None = None,
) -> None:
    class_names = list(class_names or DEFAULT_CLASS_NAMES)
    class_to_id = class_names_to_ids(class_names)
    id_to_class = {index: name for name, index in class_to_id.items()}
    record_list = list(records.values()) if isinstance(records, dict) else list(records)
    train_records, val_records = split_records(record_list, val_ratio=val_ratio, class_names=class_names)
    out_root.mkdir(parents=True, exist_ok=True)

    metadata_records: list[dict] = []
    for split_name, split_records_ in (("train", train_records), ("val", val_records)):
        image_dir = out_root / "images" / split_name
        label_dir = out_root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for record in split_records_:
            image_name = _unique_image_name(record)
            image_out = image_dir / image_name
            label_out = label_dir / f"{Path(image_name).stem}.txt"
            shutil.copy2(record.image_path, image_out)
            label_lines = [
                normalize_polygon_yolo(polygon, record.width, record.height, class_names=class_names)
                for polygon in record.polygons
                if polygon.valid(class_to_id)
            ]
            label_out.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            payload = record_to_payload(record)
            payload.update(
                {
                    "split": split_name,
                    "yolo_image": str(image_out),
                    "yolo_label": str(label_out),
                }
            )
            metadata_records.append(payload)

    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": id_to_class,
        "corn_task": "corn_visible_segmentation" if class_names == VISIBLE_CLASS_NAMES else "kernel_husk_segmentation",
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with (out_root / "corn_seg_annotations.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for payload in metadata_records:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

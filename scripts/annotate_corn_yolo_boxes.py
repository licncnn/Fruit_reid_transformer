from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.process_corn_yolo_sam import IMAGE_EXTENSIONS, default_corn_input_root, parse_pair_folder_name


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    def normalized(self) -> "Box":
        x1, x2 = sorted((int(self.x1), int(self.x2)))
        y1, y2 = sorted((int(self.y1), int(self.y2)))
        return Box(x1, y1, x2, y2)

    def clipped(self, width: int, height: int) -> "Box":
        box = self.normalized()
        return Box(
            max(0, min(width - 1, box.x1)),
            max(0, min(height - 1, box.y1)),
            max(1, min(width, box.x2)),
            max(1, min(height, box.y2)),
        )

    def as_xyxy(self) -> list[int]:
        box = self.normalized()
        return [box.x1, box.y1, box.x2, box.y2]


@dataclass(frozen=True)
class AnnotationRecord:
    image_path: Path
    pair_folder: str
    corn_ids: tuple[str, str]
    boxes: tuple[Box, Box]
    rotation_degrees: float = 0.0
    rotated_boxes: tuple[Box, Box] | None = None


def normalize_box_yolo(box: Box, width: int, height: int, class_id: int = 0) -> str:
    box = box.clipped(width, height)
    x_center = ((box.x1 + box.x2) / 2.0) / float(width)
    y_center = ((box.y1 + box.y2) / 2.0) / float(height)
    box_width = (box.x2 - box.x1) / float(width)
    box_height = (box.y2 - box.y1) / float(height)
    return f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def rotate_image_keep_bounds(image: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(degrees), 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int(round(height * sin + width * cos))
    new_height = int(round(height * cos + width * sin))
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    inverse_matrix = cv2.invertAffineTransform(matrix)
    return rotated, matrix, inverse_matrix


def estimate_upright_rotation_degrees(image: np.ndarray) -> float:
    """Estimate a rotation that makes the dominant long corn axis vertical."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR/RGB image with shape [H, W, 3]")
    height, width = image.shape[:2]
    if height < 8 or width < 8:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    dark_or_colored = (gray < 238) | (saturation > 18)
    mask = dark_or_colored.astype(np.uint8) * 255
    kernel_size = max(5, int(round(min(height, width) * 0.02)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return 0.0
    min_area = max(64, int(height * width * 0.02))
    component_ids = [
        label
        for label in range(1, num_labels)
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area
    ]
    if not component_ids:
        component_ids = [int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)]
    selected = np.isin(labels, component_ids)
    ys, xs = np.nonzero(selected)
    if xs.size < 20:
        return 0.0

    points = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    points -= points.mean(axis=0, keepdims=True)
    _eigvals, eigvecs = np.linalg.eigh(points.T @ points)
    major = eigvecs[:, -1]
    angle_from_x = math.degrees(math.atan2(float(major[1]), float(major[0])))
    while angle_from_x <= -90.0:
        angle_from_x += 180.0
    while angle_from_x > 90.0:
        angle_from_x -= 180.0
    # OpenCV's positive affine angle rotates image content opposite to the
    # y-down image-coordinate axis angle measured by PCA, so use angle - 90.
    rotation = angle_from_x - 90.0
    if rotation > 90.0:
        rotation -= 180.0
    if rotation < -90.0:
        rotation += 180.0
    return float(max(-90.0, min(90.0, rotation)))


def estimate_upright_rotation_by_projection(image: np.ndarray) -> float:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR/RGB image with shape [H, W, 3]")
    small_height = 360
    scale = small_height / max(1, image.shape[0])
    small_width = max(1, int(round(image.shape[1] * scale)))
    small = cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    mask = ((gray < 245) | (saturation > 12)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    best_angle = 0.0
    best_score = -1.0
    for angle in range(-60, 61, 2):
        rotated, _matrix, _inverse = rotate_image_keep_bounds(mask, float(angle))
        binary = rotated > 0
        if int(binary.sum()) < 100:
            continue
        rows = np.where(binary.any(axis=1))[0]
        cols = np.where(binary.any(axis=0))[0]
        if rows.size == 0 or cols.size == 0:
            continue
        bbox_h = float(rows[-1] - rows[0] + 1)
        bbox_w = float(cols[-1] - cols[0] + 1)
        if bbox_w <= 0:
            continue
        verticality = bbox_h / bbox_w
        col_profile = binary.mean(axis=0)
        peakiness = float(np.percentile(col_profile, 95) - np.percentile(col_profile, 50))
        score = verticality + 2.0 * peakiness
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def estimate_auto_rotation_degrees(image: np.ndarray) -> float:
    projection = estimate_upright_rotation_by_projection(image)
    if abs(projection) >= 5.0:
        return projection
    return estimate_upright_rotation_degrees(image)


def choose_initial_rotation_degrees(
    current: AnnotationRecord | None,
    image: np.ndarray,
    force_auto_rotate: bool = False,
    default_rotation: float | None = None,
) -> float:
    if default_rotation is not None and (current is None or force_auto_rotate):
        return float(default_rotation)
    if force_auto_rotate or current is None:
        return estimate_auto_rotation_degrees(image)
    return float(current.rotation_degrees)


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape [N, 2]")
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    homogeneous = np.concatenate([points.astype(np.float32), ones], axis=1)
    return homogeneous @ matrix.T


def rotated_box_to_original_aabb(box: Box, inverse_matrix: np.ndarray, original_width: int, original_height: int) -> Box:
    box = box.normalized()
    points = np.asarray(
        [
            [box.x1, box.y1],
            [box.x2, box.y1],
            [box.x2, box.y2],
            [box.x1, box.y2],
        ],
        dtype=np.float32,
    )
    original = transform_points(points, inverse_matrix)
    x1 = int(math.floor(float(original[:, 0].min())))
    y1 = int(math.floor(float(original[:, 1].min())))
    x2 = int(math.ceil(float(original[:, 0].max())))
    y2 = int(math.ceil(float(original[:, 1].max())))
    return Box(x1, y1, x2, y2).clipped(original_width, original_height)


def iter_pair_images(input_root: Path) -> list[Path]:
    images: list[Path] = []
    for pair_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        try:
            parse_pair_folder_name(pair_dir.name)
        except ValueError:
            continue
        images.extend(
            sorted(
                path
                for path in pair_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        )
    return images


def default_pair_boxes(width: int, height: int, margin_ratio: float = 0.04) -> tuple[Box, Box]:
    margin_x = int(round(width * margin_ratio))
    margin_y = int(round(height * margin_ratio))
    mid = width // 2
    return (
        Box(margin_x, margin_y, mid, height - margin_y),
        Box(mid, margin_y, width - margin_x, height - margin_y),
    )


def boxes_look_like_default_pair_split(boxes: tuple[Box, Box], width: int, height: int, tolerance: int = 8) -> bool:
    expected = default_pair_boxes(width, height)
    ordered = tuple(sorted((box.normalized() for box in boxes), key=lambda box: (box.x1 + box.x2) / 2.0))
    for box, exp in zip(ordered, expected):
        if max(
            abs(box.x1 - exp.x1),
            abs(box.y1 - exp.y1),
            abs(box.x2 - exp.x2),
            abs(box.y2 - exp.y2),
        ) > tolerance:
            return False
    return True


def should_reuse_saved_boxes(
    current: AnnotationRecord | None,
    initial_rotation: float,
    width: int,
    height: int,
    force_auto_rotate: bool = False,
) -> bool:
    return (
        current is not None
        and current.rotated_boxes is not None
        and not force_auto_rotate
        and abs(float(current.rotation_degrees) - float(initial_rotation)) <= 1e-8
        and not (
            abs(float(current.rotation_degrees)) <= 1e-8
            and boxes_look_like_default_pair_split(current.rotated_boxes, width, height)
        )
    )


def image_to_record(image_path: Path, boxes: tuple[Box, Box]) -> AnnotationRecord:
    corn_ids = parse_pair_folder_name(image_path.parent.name)
    ordered = tuple(sorted((box.normalized() for box in boxes), key=lambda box: (box.x1 + box.x2) / 2.0))
    return AnnotationRecord(
        image_path=image_path,
        pair_folder=image_path.parent.name,
        corn_ids=corn_ids,
        boxes=(ordered[0], ordered[1]),
    )


def rotated_image_to_record(
    image_path: Path,
    rotated_boxes: tuple[Box, Box],
    rotation_degrees: float,
    inverse_matrix: np.ndarray,
    original_width: int,
    original_height: int,
) -> AnnotationRecord:
    corn_ids = parse_pair_folder_name(image_path.parent.name)
    ordered_rotated = tuple(
        sorted((box.normalized() for box in rotated_boxes), key=lambda box: (box.x1 + box.x2) / 2.0)
    )
    original_boxes = tuple(
        rotated_box_to_original_aabb(box, inverse_matrix, original_width, original_height)
        for box in ordered_rotated
    )
    return AnnotationRecord(
        image_path=image_path,
        pair_folder=image_path.parent.name,
        corn_ids=corn_ids,
        boxes=(original_boxes[0], original_boxes[1]),
        rotation_degrees=float(rotation_degrees),
        rotated_boxes=(ordered_rotated[0], ordered_rotated[1]),
    )


def record_to_json(record: AnnotationRecord) -> dict[str, object]:
    payload: dict[str, object] = {
        "image_path": str(record.image_path),
        "pair_folder": record.pair_folder,
        "corn_ids": list(record.corn_ids),
        "boxes_xyxy": [box.as_xyxy() for box in record.boxes],
    }
    if abs(float(record.rotation_degrees)) > 1e-8 or record.rotated_boxes is not None:
        payload["rotation_degrees"] = float(record.rotation_degrees)
        if record.rotated_boxes is not None:
            payload["rotated_boxes_xyxy"] = [box.as_xyxy() for box in record.rotated_boxes]
    return payload


def record_from_json(payload: dict[str, object]) -> AnnotationRecord:
    boxes_raw = payload["boxes_xyxy"]
    boxes = tuple(Box(*[int(v) for v in box]) for box in boxes_raw)  # type: ignore[arg-type]
    rotated_boxes_raw = payload.get("rotated_boxes_xyxy")
    rotated_boxes = None
    if rotated_boxes_raw:
        parsed = tuple(Box(*[int(v) for v in box]) for box in rotated_boxes_raw)  # type: ignore[arg-type]
        rotated_boxes = (parsed[0], parsed[1])
    return AnnotationRecord(
        image_path=Path(str(payload["image_path"])),
        pair_folder=str(payload["pair_folder"]),
        corn_ids=tuple(str(v) for v in payload["corn_ids"]),  # type: ignore[arg-type]
        boxes=(boxes[0], boxes[1]),  # type: ignore[index]
        rotation_degrees=float(payload.get("rotation_degrees", 0.0)),
        rotated_boxes=rotated_boxes,
    )


def load_annotations(path: Path) -> dict[str, AnnotationRecord]:
    if not path.exists():
        return {}
    records: dict[str, AnnotationRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = record_from_json(json.loads(line))
            records[str(record.image_path.resolve())] = record
    return records


def save_annotations(path: Path, records: dict[str, AnnotationRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda item: str(item.image_path))
    with path.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record_to_json(record), ensure_ascii=False) + "\n")


def unique_image_names(records: list[AnnotationRecord]) -> dict[str, str]:
    names = [f"{record.image_path.stem}{record.image_path.suffix.lower()}" for record in records]
    duplicates = {name for name in names if names.count(name) > 1}
    result: dict[str, str] = {}
    for record, name in zip(records, names):
        if name in duplicates:
            name = f"{record.pair_folder}__{name}"
        result[str(record.image_path.resolve())] = name
    return result


def export_image_and_boxes_for_record(record: AnnotationRecord, export_mode: str) -> tuple[Image.Image, tuple[Box, Box]]:
    mode = str(export_mode or "rotated").lower()
    image_rgb = np.asarray(Image.open(record.image_path).convert("RGB"))
    if mode == "original":
        return Image.fromarray(image_rgb), record.boxes
    if mode != "rotated":
        raise ValueError("export_mode must be 'rotated' or 'original'")

    if abs(float(record.rotation_degrees)) <= 1e-8:
        return Image.fromarray(image_rgb), record.rotated_boxes or record.boxes
    rotated_bgr, _matrix, _inverse = rotate_image_keep_bounds(
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
        record.rotation_degrees,
    )
    rotated_rgb = cv2.cvtColor(rotated_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rotated_rgb), record.rotated_boxes or record.boxes


def export_yolo_dataset(
    records: list[AnnotationRecord],
    out_root: Path,
    val_ratio: float = 0.2,
    export_mode: str = "rotated",
) -> None:
    if not records:
        raise ValueError("No annotations to export.")
    out_root.mkdir(parents=True, exist_ok=True)
    split_index = int(math.ceil(len(records) * (1.0 - float(val_ratio))))
    split_index = max(1, min(len(records), split_index))
    ordered = sorted(records, key=lambda item: str(item.image_path))
    image_names = unique_image_names(ordered)

    metadata_path = out_root / "corn_box_annotations.jsonl"
    with metadata_path.open("w", encoding="utf-8") as meta:
        for index, record in enumerate(ordered):
            split = "train" if index < split_index else "val"
            export_image, export_boxes = export_image_and_boxes_for_record(record, export_mode)
            width, height = export_image.size
            image_name = image_names[str(record.image_path.resolve())]
            label_name = f"{Path(image_name).stem}.txt"
            image_out = out_root / "images" / split / image_name
            label_out = out_root / "labels" / split / label_name
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            export_image.save(image_out, quality=95, subsampling=0)
            label_out.write_text(
                "\n".join(normalize_box_yolo(box, width, height, class_id=0) for box in export_boxes) + "\n",
                encoding="utf-8",
            )
            row = record_to_json(record)
            row.update(
                {
                    "split": split,
                    "yolo_image": str(image_out),
                    "yolo_label": str(label_out),
                    "yolo_export_mode": export_mode,
                    "yolo_image_width": width,
                    "yolo_image_height": height,
                    "yolo_boxes_xyxy": [box.as_xyxy() for box in export_boxes],
                }
            )
            meta.write(json.dumps(row, ensure_ascii=False) + "\n")

    data = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val" if (out_root / "images" / "val").exists() else "images/train",
        "names": {0: "corn"},
        "corn_export_mode": export_mode,
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def preview_records(records: list[AnnotationRecord], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records, start=1):
        image_rgb = np.asarray(Image.open(record.image_path).convert("RGB"))
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        colors = [(0, 0, 255), (255, 120, 0)]
        for box, corn_id, color in zip(record.boxes, record.corn_ids, colors):
            box = box.normalized()
            cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, 4)
            cv2.putText(image, corn_id, (box.x1 + 8, box.y1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.imwrite(str(out_dir / f"{index:04d}_{record.pair_folder}_boxes.jpg"), image)
        if record.rotated_boxes is not None or abs(float(record.rotation_degrees)) > 1e-8:
            rotated, _matrix, _inverse = rotate_image_keep_bounds(image, record.rotation_degrees)
            for box, corn_id, color in zip(record.rotated_boxes or record.boxes, record.corn_ids, colors):
                box = box.normalized()
                cv2.rectangle(rotated, (box.x1, box.y1), (box.x2, box.y2), color, 4)
                cv2.putText(rotated, corn_id, (box.x1 + 8, box.y1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            cv2.imwrite(str(out_dir / f"{index:04d}_{record.pair_folder}_rotated_boxes.jpg"), rotated)


class BoxAnnotator:
    def __init__(
        self,
        image: object,
        initial_boxes: tuple[Box, Box],
        title: str,
        initial_rotation: float = 0.0,
    ):
        self.original_image = image
        self.rotation_degrees = float(initial_rotation)
        self.image, self.rotation_matrix, self.inverse_matrix = rotate_image_keep_bounds(
            self.original_image,
            self.rotation_degrees,
        )
        self.boxes = [initial_boxes[0].normalized(), initial_boxes[1].normalized()]
        self.title = title
        self.active_index = 0
        self.dragging = False
        self.start = (0, 0)
        self.current = (0, 0)
        self._trackbar_active = False

    def reset_boxes(self) -> None:
        height, width = self.image.shape[:2]
        self.boxes = list(default_pair_boxes(width, height))

    def set_rotation(self, rotation_degrees: float, reset_boxes: bool = True) -> None:
        self.rotation_degrees = float(rotation_degrees)
        self.image, self.rotation_matrix, self.inverse_matrix = rotate_image_keep_bounds(
            self.original_image,
            self.rotation_degrees,
        )
        if reset_boxes:
            self.reset_boxes()

    def trackbar_value(self) -> int:
        return int(round(self.rotation_degrees + 90.0))

    @staticmethod
    def rotation_from_trackbar(value: int) -> float:
        return float(int(value) - 90)

    def on_trackbar(self, value: int) -> None:
        if not self._trackbar_active:
            return
        rotation = self.rotation_from_trackbar(value)
        if abs(rotation - self.rotation_degrees) >= 0.5:
            self.set_rotation(rotation)

    def draw(self):
        canvas = self.image.copy()
        colors = [(0, 0, 255), (255, 120, 0)]
        labels = ["left ID", "right ID"]
        for index, box in enumerate(self.boxes):
            color = colors[index]
            cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, 3)
            cv2.putText(canvas, labels[index], (box.x1 + 8, box.y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if self.dragging:
            color = colors[self.active_index]
            cv2.rectangle(canvas, self.start, self.current, color, 2)
        help_text = "Z/X/C/V/B=-45/-30/0/+30/+45 | A/D 1deg | W/E 15deg | slider | 1/2 box | drag | Enter save"
        angle_text = f"angle={self.rotation_degrees:+.1f}deg"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 64), (30, 30, 30), -1)
        cv2.putText(canvas, self.title, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        cv2.putText(canvas, help_text, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        cv2.putText(canvas, angle_text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 120), 1)
        return canvas

    def mouse_callback(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start = (x, y)
            self.current = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self.current = (x, y)
            self.boxes[self.active_index] = Box(self.start[0], self.start[1], self.current[0], self.current[1]).normalized()

    def annotate(self) -> tuple[str, tuple[Box, Box], float, np.ndarray]:
        window = "Corn YOLO Box Annotator"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 980, 1280)
        cv2.setMouseCallback(window, self.mouse_callback)
        cv2.createTrackbar("angle -90..90", window, self.trackbar_value(), 180, self.on_trackbar)
        self._trackbar_active = True
        while True:
            current_value = cv2.getTrackbarPos("angle -90..90", window)
            if abs(self.rotation_from_trackbar(current_value) - self.rotation_degrees) >= 0.5:
                self.on_trackbar(current_value)
            cv2.imshow(window, self.draw())
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                cv2.destroyWindow(window)
                return "save", (self.boxes[0].normalized(), self.boxes[1].normalized()), self.rotation_degrees, self.inverse_matrix
            if key in (ord("q"), ord("Q"), 27):
                cv2.destroyWindow(window)
                return "quit", (self.boxes[0].normalized(), self.boxes[1].normalized()), self.rotation_degrees, self.inverse_matrix
            if key in (ord("1"),):
                self.active_index = 0
            elif key in (ord("2"),):
                self.active_index = 1
            elif key in (ord("r"), ord("R")):
                self.reset_boxes()
            elif key in (ord("0"),):
                self.set_rotation(0.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("z"), ord("Z")):
                self.set_rotation(-45.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("x"), ord("X")):
                self.set_rotation(-30.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("c"), ord("C")):
                self.set_rotation(0.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("v"), ord("V")):
                self.set_rotation(30.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("b"), ord("B")):
                self.set_rotation(45.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("t"), ord("T")):
                self.set_rotation(estimate_auto_rotation_degrees(self.original_image))
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("a"),):
                self.set_rotation(self.rotation_degrees - 1.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("d"),):
                self.set_rotation(self.rotation_degrees + 1.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("A"),):
                self.set_rotation(self.rotation_degrees - 5.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("D"),):
                self.set_rotation(self.rotation_degrees + 5.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("e"), ord("E")):
                self.set_rotation(self.rotation_degrees + 15.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (ord("w"), ord("W")):
                self.set_rotation(self.rotation_degrees - 15.0)
                cv2.setTrackbarPos("angle -90..90", window, self.trackbar_value())
            elif key in (8, 127):
                cv2.destroyWindow(window)
                return "previous", (self.boxes[0].normalized(), self.boxes[1].normalized()), self.rotation_degrees, self.inverse_matrix


def run_gui_annotation(
    input_root: Path,
    annotation_path: Path,
    export_root: Path,
    val_ratio: float,
    preview_dir: Path,
    export_mode: str,
    force_auto_rotate: bool,
    default_rotation: float | None,
) -> None:
    images = iter_pair_images(input_root)
    existing = load_annotations(annotation_path)
    index = 0
    while index < len(images):
        image_path = images[index]
        image_rgb = np.asarray(Image.open(image_path).convert("RGB"))
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        current = existing.get(str(image_path.resolve()))
        initial_rotation = choose_initial_rotation_degrees(
            current,
            image,
            force_auto_rotate=force_auto_rotate,
            default_rotation=default_rotation,
        )
        reuse_current_boxes = should_reuse_saved_boxes(
            current,
            initial_rotation,
            width,
            height,
            force_auto_rotate=force_auto_rotate,
        )
        if reuse_current_boxes:
            initial_boxes = current.rotated_boxes
        else:
            rotated_preview, _matrix, _inverse = rotate_image_keep_bounds(image, initial_rotation)
            rotated_height, rotated_width = rotated_preview.shape[:2]
            initial_boxes = default_pair_boxes(rotated_width, rotated_height)
        status_label = "saved" if current is not None else "new"
        title = f"{index + 1}/{len(images)} [{status_label}] {image_path.parent.name}/{image_path.name}"
        action, boxes, rotation_degrees, inverse_matrix = BoxAnnotator(
            image,
            initial_boxes,
            title,
            initial_rotation=initial_rotation,
        ).annotate()
        if action == "quit":
            break
        if action == "previous":
            index = max(0, index - 1)
            continue
        existing[str(image_path.resolve())] = rotated_image_to_record(
            image_path,
            boxes,
            rotation_degrees,
            inverse_matrix,
            width,
            height,
        )
        save_annotations(annotation_path, existing)
        index += 1

    records = sorted(existing.values(), key=lambda item: str(item.image_path))
    if records:
        export_yolo_dataset(records, export_root, val_ratio=val_ratio, export_mode=export_mode)
        preview_records(records, preview_dir)
    print(
        json.dumps(
            {
                "annotated": len(records),
                "total_images": len(images),
                "annotation_path": str(annotation_path),
                "export_root": str(export_root),
                "preview_dir": str(preview_dir),
                "export_mode": export_mode,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def init_default_annotations(
    input_root: Path,
    annotation_path: Path,
    export_root: Path,
    val_ratio: float,
    preview_dir: Path,
    export_mode: str,
) -> None:
    records: dict[str, AnnotationRecord] = {}
    for image_path in iter_pair_images(input_root):
        image_rgb = np.asarray(Image.open(image_path).convert("RGB"))
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        height, width = image_bgr.shape[:2]
        rotation_degrees = estimate_auto_rotation_degrees(image_bgr)
        rotated, _matrix, inverse_matrix = rotate_image_keep_bounds(image_bgr, rotation_degrees)
        rotated_height, rotated_width = rotated.shape[:2]
        record = rotated_image_to_record(
            image_path,
            default_pair_boxes(rotated_width, rotated_height),
            rotation_degrees,
            inverse_matrix,
            width,
            height,
        )
        records[str(image_path.resolve())] = record
    save_annotations(annotation_path, records)
    ordered = sorted(records.values(), key=lambda item: str(item.image_path))
    export_yolo_dataset(ordered, export_root, val_ratio=val_ratio, export_mode=export_mode)
    preview_records(ordered, preview_dir)
    print(
        json.dumps(
            {
                "initialized": len(ordered),
                "annotation_path": str(annotation_path),
                "export_root": str(export_root),
                "preview_dir": str(preview_dir),
                "export_mode": export_mode,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate paired corn images and export YOLO detection labels.")
    parser.add_argument("--input-root", type=Path, default=default_corn_input_root())
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_annotations/corn_box_annotations.jsonl"))
    parser.add_argument("--export-root", type=Path, default=Path("data/corn_yolo_detector_dataset"))
    parser.add_argument("--preview-dir", type=Path, default=Path("data/corn_yolo_annotations/previews"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--export-mode",
        choices=("rotated", "original"),
        default="rotated",
        help="Export rotated annotation views for easier YOLO training, or original images with projected boxes.",
    )
    parser.add_argument(
        "--force-auto-rotate",
        action="store_true",
        help="Ignore saved rotation angles and recompute the upright angle when opening each image.",
    )
    parser.add_argument(
        "--default-rotation",
        type=float,
        default=None,
        help="Open every image with this rotation angle in degrees, e.g. 35 or 45 for diagonal packaged corn.",
    )
    parser.add_argument("--init-only", action="store_true", help="Create default left/right boxes without opening the GUI.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")
    if args.init_only:
        init_default_annotations(
            input_root,
            args.annotation_path,
            args.export_root,
            args.val_ratio,
            args.preview_dir,
            args.export_mode,
        )
    else:
        run_gui_annotation(
            input_root,
            args.annotation_path,
            args.export_root,
            args.val_ratio,
            args.preview_dir,
            args.export_mode,
            args.force_auto_rotate,
            args.default_rotation,
        )


if __name__ == "__main__":
    main()

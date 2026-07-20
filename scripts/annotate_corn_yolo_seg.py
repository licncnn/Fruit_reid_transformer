from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import (
    CLASS_COLORS,
    VISIBLE_CLASS_NAMES,
    SegAnnotationRecord,
    SegPolygon,
    auto_prelabel_corn_visible,
    auto_prelabel_kernel_husk,
    draw_annotation_preview,
    export_yolo_seg_dataset,
    imread_rgb,
    iter_crop_images,
    load_seg_annotations,
    record_from_image,
    save_seg_annotations,
)


HEADER_HEIGHT = 104


class SegAnnotator:
    def __init__(
        self,
        image_paths: list[Path],
        annotation_path: Path,
        preview_dir: Path,
        classes: list[str] | None = None,
        viewport_width: int = 1000,
        viewport_height: int = 1100,
        initial_view: str = "fit-window",
        autosave: bool = True,
    ) -> None:
        self.image_paths = [path.resolve() for path in image_paths]
        self.annotation_path = annotation_path
        self.preview_dir = preview_dir
        self.autosave = autosave
        self.classes = list(classes or ["kernel", "husk"])
        self.records = load_seg_annotations(annotation_path)
        self.index = 0
        self.current_label = self.classes[0]
        self.current_points: list[tuple[float, float]] = []
        self.display_scale = 1.0
        self.viewport_width = int(viewport_width)
        self.viewport_height = int(viewport_height)
        self.initial_view = initial_view
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.render_offset_x = 0
        self.render_offset_y = 0
        self._render_width = self.viewport_width
        self._render_height = self.viewport_height - HEADER_HEIGHT
        self.base_rgb: np.ndarray | None = None
        self.window_name = "corn visible YOLO-seg annotation"

    @property
    def current_path(self) -> Path:
        return self.image_paths[self.index]

    def get_record(self) -> SegAnnotationRecord:
        key = str(self.current_path)
        if key not in self.records:
            self.records[key] = record_from_image(self.current_path)
        return self.records[key]

    def set_record(self, record: SegAnnotationRecord) -> None:
        self.records[str(record.image_path)] = record

    def save_current(self) -> None:
        if self.current_points:
            # Keep unfinished points visible but do not persist invalid partial polygons.
            self.current_points = []
        if self.autosave:
            save_seg_annotations(self.annotation_path, self.records)
            self.save_preview(self.get_record())

    def save_all(self) -> None:
        save_seg_annotations(self.annotation_path, self.records)
        self.save_preview(self.get_record())

    def save_preview(self, record: SegAnnotationRecord) -> None:
        if record.skipped:
            return
        try:
            with Image.open(record.image_path) as image:
                preview = draw_annotation_preview(image, record.polygons)
            out = self.preview_dir / record.pid / f"{record.image_path.stem}_preview.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            preview.save(out, quality=92)
        except Exception:
            return

    def load_image(self) -> None:
        self.base_rgb = imread_rgb(self.current_path)
        self.reset_view()

    def reset_view(self) -> None:
        if self.base_rgb is None:
            return
        height, width = self.base_rgb.shape[:2]
        if width > 0:
            fit_width = self.viewport_width / float(width)
            fit_height = (self.viewport_height - HEADER_HEIGHT) / float(height)
            if self.initial_view == "fit-width":
                scale = fit_width
            elif self.initial_view == "fit-height":
                scale = fit_height
            elif self.initial_view == "fit-window":
                scale = min(fit_width, fit_height)
            else:
                scale = 1.0
            self.display_scale = max(0.1, min(5.0, scale))
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.clamp_pan()
        self._render_width = min(self.viewport_width, max(1, int(round(width * self.display_scale))))
        self._render_height = min(self.viewport_height - HEADER_HEIGHT, max(1, int(round(height * self.display_scale))))
        self.render_offset_x = (self.viewport_width - self._render_width) // 2
        self.render_offset_y = (self.viewport_height - HEADER_HEIGHT - self._render_height) // 2

    def render_width(self) -> int:
        return self._render_width

    def render_height(self) -> int:
        return self._render_height

    def clamp_pan(self) -> None:
        if self.base_rgb is None:
            return
        height, width = self.base_rgb.shape[:2]
        view_w = self.viewport_width / self.display_scale
        view_h = (self.viewport_height - HEADER_HEIGHT) / self.display_scale
        self.pan_x = max(0.0, min(float(max(0.0, width - view_w)), self.pan_x))
        self.pan_y = max(0.0, min(float(max(0.0, height - view_h)), self.pan_y))

    def canvas(self) -> np.ndarray:
        if self.base_rgb is None:
            self.load_image()
        assert self.base_rgb is not None
        self.clamp_pan()
        image = self.base_rgb.copy()
        record = self.get_record()
        overlay = image.copy()
        for polygon in record.polygons:
            if len(polygon.points) < 3:
                continue
            color = CLASS_COLORS.get(polygon.label, (40, 180, 255))
            pts = np.asarray(polygon.points, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(image, [pts], isClosed=True, color=color, thickness=3)
            cv2.putText(image, polygon.label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        image = cv2.addWeighted(overlay, 0.32, image, 0.68, 0.0)

        if self.current_points:
            color = CLASS_COLORS.get(self.current_label, (40, 180, 255))
            pts = np.asarray(self.current_points, dtype=np.int32)
            for point in pts:
                cv2.circle(image, tuple(point), 5, color, -1)
            if len(pts) >= 2:
                cv2.polylines(image, [pts], isClosed=False, color=color, thickness=2)

        view_w = max(1, int(round(self.viewport_width / self.display_scale)))
        view_h = max(1, int(round((self.viewport_height - HEADER_HEIGHT) / self.display_scale)))
        x1 = int(round(self.pan_x))
        y1 = int(round(self.pan_y))
        x2 = min(image.shape[1], x1 + view_w)
        y2 = min(image.shape[0], y1 + view_h)
        cropped = image[y1:y2, x1:x2]
        target_w = max(1, int(round(cropped.shape[1] * self.display_scale)))
        target_h = max(1, int(round(cropped.shape[0] * self.display_scale)))
        target_w = min(self.viewport_width, target_w)
        target_h = min(self.viewport_height - HEADER_HEIGHT, target_h)
        resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.viewport_height - HEADER_HEIGHT, self.viewport_width, 3), 235, dtype=np.uint8)
        self._render_width = target_w
        self._render_height = target_h
        self.render_offset_x = (self.viewport_width - target_w) // 2
        self.render_offset_y = (self.viewport_height - HEADER_HEIGHT - target_h) // 2
        canvas[
            self.render_offset_y : self.render_offset_y + target_h,
            self.render_offset_x : self.render_offset_x + target_w,
        ] = resized
        image = self.add_header(canvas, record)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    def add_header(self, image: np.ndarray, record: SegAnnotationRecord) -> np.ndarray:
        header = np.full((HEADER_HEIGHT, image.shape[1], 3), 245, dtype=np.uint8)
        status = "SKIPPED" if record.skipped else f"{len(record.polygons)} polygons"
        class_hint = " | ".join(f"{i + 1}:{name}" for i, name in enumerate(self.classes[:9]))
        title = f"{self.index + 1}/{len(self.image_paths)}  {record.pid}  class={self.current_label}  {status}  zoom={self.display_scale:.2f}  y={self.pan_y:.0f}"
        path_text = str(record.image_path)
        cv2.putText(header, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(header, class_hint + " | left-click point | c close | u undo | d delete", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 45, 45), 1, cv2.LINE_AA)
        cv2.putText(header, "+/- zoom | w/s scroll | g full-view | f fit-width | n next | p prev | x skip | a auto | r replace-auto | q quit", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 45, 45), 1, cv2.LINE_AA)
        cv2.putText(header, "Label visible corn body+husk only; exclude plastic bag, label, QR code, and background.", (12, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
        if image.shape[1] > 900:
            cv2.putText(header, path_text[-92:], (image.shape[1] - 880, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
        return np.vstack([header, image])

    def image_coords_from_display(self, x: int, y: int) -> tuple[float, float] | None:
        if y < HEADER_HEIGHT:
            return None
        local_x = x - self.render_offset_x
        local_y = y - HEADER_HEIGHT - self.render_offset_y
        if local_x < 0 or local_y < 0 or local_x >= self._render_width or local_y >= self._render_height:
            return None
        image_x = self.pan_x + (local_x / self.display_scale)
        image_y = self.pan_y + (local_y / self.display_scale)
        if self.base_rgb is None or image_y < 0:
            return None
        height, width = self.base_rgb.shape[:2]
        if image_x < 0 or image_x >= width or image_y < 0 or image_y >= height:
            return None
        return float(round(image_x, 3)), float(round(image_y, 3))

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        point = self.image_coords_from_display(x, y)
        if point is None:
            return
        self.current_points.append(point)

    def close_polygon(self) -> None:
        if len(self.current_points) < 3:
            return
        record = self.get_record()
        polygon = SegPolygon(label=self.current_label, points=list(self.current_points), source="manual")
        self.set_record(
            SegAnnotationRecord(
                image_path=record.image_path,
                width=record.width,
                height=record.height,
                pid=record.pid,
                polygons=record.polygons + [polygon],
                skipped=False,
                note=record.note,
            )
        )
        self.current_points = []
        self.save_current()

    def delete_last_polygon(self) -> None:
        record = self.get_record()
        if not record.polygons:
            return
        self.set_record(
            SegAnnotationRecord(
                image_path=record.image_path,
                width=record.width,
                height=record.height,
                pid=record.pid,
                polygons=record.polygons[:-1],
                skipped=False,
                note=record.note,
            )
        )
        self.save_current()

    def skip_current(self) -> None:
        record = self.get_record()
        self.set_record(
            SegAnnotationRecord(
                image_path=record.image_path,
                width=record.width,
                height=record.height,
                pid=record.pid,
                polygons=record.polygons,
                skipped=True,
                note=record.note,
            )
        )
        self.save_current()

    def auto_prelabel_current(self, replace: bool = False) -> None:
        record = self.get_record()
        with Image.open(record.image_path) as image:
            if self.classes == VISIBLE_CLASS_NAMES:
                auto_polygons = auto_prelabel_corn_visible(image)
            else:
                auto_polygons = auto_prelabel_kernel_husk(image)
        polygons = auto_polygons if replace else record.polygons + auto_polygons
        self.set_record(
            SegAnnotationRecord(
                image_path=record.image_path,
                width=record.width,
                height=record.height,
                pid=record.pid,
                polygons=polygons,
                skipped=False,
                note=record.note,
            )
        )
        self.save_current()

    def move(self, delta: int) -> None:
        self.save_current()
        self.index = max(0, min(len(self.image_paths) - 1, self.index + delta))
        self.current_points = []
        self.base_rgb = None
        self.load_image()

    def zoom(self, factor: float) -> None:
        if self.base_rgb is None:
            return
        center_x = self.pan_x + (self.viewport_width / self.display_scale) / 2.0
        center_y = self.pan_y + ((self.viewport_height - HEADER_HEIGHT) / self.display_scale) / 2.0
        self.display_scale = max(0.25, min(5.0, self.display_scale * factor))
        self.pan_x = center_x - (self.viewport_width / self.display_scale) / 2.0
        self.pan_y = center_y - ((self.viewport_height - HEADER_HEIGHT) / self.display_scale) / 2.0
        self.clamp_pan()

    def scroll(self, dx: float = 0.0, dy: float = 0.0) -> None:
        self.pan_x += dx / self.display_scale
        self.pan_y += dy / self.display_scale
        self.clamp_pan()

    def fit_width(self) -> None:
        self.initial_view = "fit-width"
        if self.base_rgb is None:
            return
        width = self.base_rgb.shape[1]
        self.display_scale = max(0.25, min(5.0, self.viewport_width / float(width)))
        self.pan_x = 0.0
        self.clamp_pan()

    def fit_window(self) -> None:
        self.initial_view = "fit-window"
        self.reset_view()

    def run(self) -> None:
        if not self.image_paths:
            raise ValueError("No images found for annotation.")
        self.load_image()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)
        while True:
            cv2.imshow(self.window_name, self.canvas())
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key in (ord("q"), 27):
                self.save_all()
                break
            if ord("1") <= key <= ord("9"):
                class_index = key - ord("1")
                if class_index < len(self.classes):
                    self.current_label = self.classes[class_index]
            elif key in (ord("c"), 13):
                self.close_polygon()
            elif key == ord("u"):
                if self.current_points:
                    self.current_points.pop()
            elif key == ord("d"):
                self.delete_last_polygon()
            elif key == ord("x"):
                self.skip_current()
                self.move(1)
            elif key == ord("a"):
                self.auto_prelabel_current(replace=False)
            elif key == ord("r"):
                self.auto_prelabel_current(replace=True)
            elif key in (ord("n"), 83):
                self.move(1)
            elif key in (ord("p"), 81, 8):
                self.move(-1)
            elif key in (ord("+"), ord("=")):
                self.zoom(1.2)
            elif key in (ord("-"), ord("_")):
                self.zoom(1 / 1.2)
            elif key == ord("w"):
                self.scroll(dy=-180)
            elif key == ord("s"):
                self.scroll(dy=180)
            elif key == ord("f"):
                self.fit_width()
            elif key == ord("g"):
                self.fit_window()
        cv2.destroyWindow(self.window_name)


def init_prelabels(
    image_paths: list[Path],
    annotation_path: Path,
    replace_existing: bool = False,
    classes: list[str] | None = None,
) -> dict[str, SegAnnotationRecord]:
    classes = list(classes or ["kernel", "husk"])
    records = load_seg_annotations(annotation_path)
    for image_path in image_paths:
        image_path = image_path.resolve()
        key = str(image_path)
        if key in records and records[key].polygons and not replace_existing:
            continue
        record = record_from_image(image_path)
        with Image.open(image_path) as image:
            polygons = auto_prelabel_corn_visible(image) if classes == VISIBLE_CLASS_NAMES else auto_prelabel_kernel_husk(image)
        records[key] = SegAnnotationRecord(
            image_path=record.image_path,
            width=record.width,
            height=record.height,
            pid=record.pid,
            polygons=polygons,
            skipped=False,
            note="auto_prelabel",
        )
    save_seg_annotations(annotation_path, records)
    return records


def copy_annotation_subset_for_manual_and_auto(
    image_paths: list[Path],
    out_dir: Path,
    manual_count: int,
    auto_count: int,
) -> None:
    manual_dir = out_dir / "manual_half"
    auto_dir = out_dir / "auto_half"
    for directory in (manual_dir, auto_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths[:manual_count]:
        target = manual_dir / image_path.parent.name / image_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, target)
    for image_path in image_paths[manual_count : manual_count + auto_count]:
        target = auto_dir / image_path.parent.name / image_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate single-corn polygons for YOLO-seg.")
    parser.add_argument("--input-root", type=Path, default=Path("data/corn_yolo_box_reid_rotated_v1/images_crop"))
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_seg_annotations/corn_visible_seg_annotations.jsonl"))
    parser.add_argument("--preview-dir", type=Path, default=Path("data/corn_yolo_visible_seg_annotations/previews"))
    parser.add_argument("--export-root", type=Path, default=Path("data/corn_yolo_visible_seg_dataset"))
    parser.add_argument("--classes", nargs="+", default=["corn_visible"], help="YOLO-seg classes. Default: corn_visible.")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--shuffle", action="store_true", help="Deterministically shuffle images before taking --limit.")
    parser.add_argument("--auto-prelabel", action="store_true", help="Create rough editable polygons before opening GUI.")
    parser.add_argument("--replace-prelabels", action="store_true", help="Replace existing polygons during --auto-prelabel.")
    parser.add_argument("--init-only", action="store_true", help="Only create/update JSONL annotations, do not open GUI.")
    parser.add_argument("--export-only", action="store_true", help="Only export existing annotations to YOLO-seg dataset.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--make-half-split", action="store_true", help="Copy the chosen images into manual_half/auto_half folders for workflow bookkeeping.")
    parser.add_argument("--half-split-dir", type=Path, default=Path("data/corn_yolo_visible_seg_annotations/splits"))
    parser.add_argument("--viewport-width", type=int, default=1000)
    parser.add_argument("--viewport-height", type=int, default=1100)
    parser.add_argument("--initial-view", choices=["fit-window", "fit-width", "fit-height", "actual"], default="fit-window")
    args = parser.parse_args()

    image_paths = iter_crop_images(args.input_root, limit=args.limit, shuffle=args.shuffle)
    if args.make_half_split:
        half = len(image_paths) // 2
        copy_annotation_subset_for_manual_and_auto(image_paths, args.half_split_dir, manual_count=half, auto_count=len(image_paths) - half)
    if args.auto_prelabel:
        init_prelabels(image_paths, args.annotation_path, replace_existing=args.replace_prelabels, classes=args.classes)
    if args.export_only:
        records = load_seg_annotations(args.annotation_path)
        export_yolo_seg_dataset(records, args.export_root, val_ratio=args.val_ratio, class_names=args.classes)
        return
    if args.init_only:
        return

    annotator = SegAnnotator(
        image_paths=image_paths,
        annotation_path=args.annotation_path,
        preview_dir=args.preview_dir,
        classes=args.classes,
        viewport_width=args.viewport_width,
        viewport_height=args.viewport_height,
        initial_view=args.initial_view,
    )
    annotator.run()
    records = load_seg_annotations(args.annotation_path)
    export_yolo_seg_dataset(records, args.export_root, val_ratio=args.val_ratio, class_names=args.classes)


if __name__ == "__main__":
    main()

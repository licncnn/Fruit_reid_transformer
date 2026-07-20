from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def default_corn_input_root() -> Path:
    return Path.home() / "Desktop" / "\u7ec4\u5408\u7389\u7c73"


@dataclass(frozen=True)
class Detection:
    box_xyxy: tuple[float, float, float, float]
    score: float
    label: str = "corn"

    @property
    def center_x(self) -> float:
        x1, _y1, x2, _y2 = self.box_xyxy
        return (float(x1) + float(x2)) / 2.0


@dataclass(frozen=True)
class AssignedDetection:
    corn_id: str
    detection: Detection


def parse_pair_folder_name(name: str) -> tuple[str, str]:
    match = re.fullmatch(r"corn\s*(\d+)\s*-\s*(\d+)", name.strip(), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Pair folder name must look like corn13-14, got: {name}")
    return f"corn{int(match.group(1))}", f"corn{int(match.group(2))}"


def iter_images(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def assign_detections_to_ids(
    detections: Iterable[Detection],
    corn_ids: tuple[str, str],
) -> list[AssignedDetection]:
    ordered = sorted(detections, key=lambda item: item.center_x)
    if len(ordered) != 2:
        raise ValueError(f"Expected exactly two corn detections, got {len(ordered)}")
    return [
        AssignedDetection(corn_id=corn_ids[0], detection=ordered[0]),
        AssignedDetection(corn_id=corn_ids[1], detection=ordered[1]),
    ]


def clamp_box(box_xyxy: tuple[float, float, float, float], width: int, height: int, pad: int = 0) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box_xyxy
    return (
        max(0, int(round(x1)) - pad),
        max(0, int(round(y1)) - pad),
        min(width, int(round(x2)) + pad),
        min(height, int(round(y2)) + pad),
    )


def make_box_mask(size: tuple[int, int]) -> Image.Image:
    return Image.new("L", size, 255)


def build_sam_predictor(checkpoint: Path, model_type: str, device: str):
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except Exception as exc:
        raise RuntimeError(
            "SAM backend requires `segment_anything`, but it is not installed in this environment. "
            "Install Meta SAM and provide --sam-checkpoint, or run with --mask-backend box for a smoke check."
        ) from exc

    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamPredictor(sam), device


def sam_mask_from_full_image_box(
    image_rgb: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    predictor,
    min_coverage: float = 0.02,
) -> Image.Image:
    predictor.set_image(image_rgb)
    box = np.asarray(box_xyxy, dtype=np.float32)
    x1, y1, x2, y2 = box_xyxy
    point_coords = np.asarray([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]], dtype=np.float32)
    point_labels = np.asarray([1], dtype=np.int32)
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=box,
        multimask_output=True,
    )
    best_index = int(np.argmax(scores))
    mask = masks[best_index].astype(np.uint8)
    box_limited = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    box_limited[y1:y2, x1:x2] = 1
    mask = mask * box_limited
    if float(mask.mean()) < min_coverage:
        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
    return Image.fromarray((mask * 255).astype(np.uint8), mode="L")


def crop_mask_to_box(mask: Image.Image, box_xyxy: tuple[int, int, int, int]) -> Image.Image:
    return mask.crop(box_xyxy).point(lambda value: 255 if value > 127 else 0)


def composite_foreground(image: Image.Image, mask: Image.Image, background: str) -> Image.Image:
    image = image.convert("RGB")
    if background == "white":
        bg = Image.new("RGB", image.size, (255, 255, 255))
    elif background == "gray":
        bg = Image.new("RGB", image.size, (128, 128, 128))
    elif background == "black":
        bg = Image.new("RGB", image.size, (0, 0, 0))
    elif background == "transparent":
        out = Image.new("RGBA", image.size, (0, 0, 0, 0))
        out.paste(image.convert("RGBA"), (0, 0), mask)
        return out
    else:
        raise ValueError(f"Unsupported background: {background}")
    return Image.composite(image, bg, mask)


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"} and image.mode == "RGBA":
        image = image.convert("RGB")
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, quality=95, subsampling=0)
    else:
        image.save(path)


def draw_overlay(
    image: Image.Image,
    assigned: list[AssignedDetection],
    masks: dict[str, Image.Image],
) -> Image.Image:
    overlay = image.convert("RGBA")
    tint_colors = {
        assigned[0].corn_id: (255, 40, 40, 80),
        assigned[1].corn_id: (40, 140, 255, 80),
    }
    for item in assigned:
        tint = Image.new("RGBA", overlay.size, tint_colors[item.corn_id])
        overlay = Image.composite(tint, overlay, masks[item.corn_id])

    draw = ImageDraw.Draw(overlay)
    for item in assigned:
        x1, y1, x2, y2 = item.detection.box_xyxy
        color = (255, 40, 40, 255) if item.corn_id == assigned[0].corn_id else (40, 140, 255, 255)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=5)
        draw.text((x1 + 6, y1 + 6), f"{item.corn_id} {item.detection.score:.2f}", fill=color)
    return overlay.convert("RGB")


def fallback_pair_split_detections(image: Image.Image, min_margin_ratio: float = 0.04) -> list[Detection]:
    width, height = image.size
    margin_x = int(width * min_margin_ratio)
    margin_y = int(height * min_margin_ratio)
    mid = width // 2
    return [
        Detection((margin_x, margin_y, mid, height - margin_y), 1.0, "left_split"),
        Detection((mid, margin_y, width - margin_x, height - margin_y), 1.0, "right_split"),
    ]


def build_yolo_detector(weights: Path, conf: float):
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("YOLO detector requires the `ultralytics` package.") from exc
    model = YOLO(str(weights))

    def detect(image_path: Path) -> list[Detection]:
        results = model.predict(str(image_path), conf=conf, verbose=False)
        detections: list[Detection] = []
        if not results:
            return detections
        names = getattr(results[0], "names", {}) or {}
        for box in results[0].boxes:
            xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
            score = float(box.conf[0])
            cls = int(box.cls[0]) if box.cls is not None else -1
            label = str(names.get(cls, cls))
            detections.append(Detection(xyxy, score, label))
        return detections

    return detect


def select_two_detections(detections: list[Detection], image_size: tuple[int, int]) -> list[Detection]:
    if len(detections) < 2:
        raise ValueError(f"Expected at least two detections from YOLO, got {len(detections)}")
    width, height = image_size
    min_area = width * height * 0.03

    def area(det: Detection) -> float:
        x1, y1, x2, y2 = det.box_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    candidates = [det for det in detections if area(det) >= min_area]
    if len(candidates) < 2:
        candidates = detections
    return sorted(candidates, key=lambda det: det.score, reverse=True)[:2]


def process_one_image(
    image_path: Path,
    pair_dir: Path,
    input_root: Path,
    out_root: Path,
    detections: list[Detection],
    mask_backend: str,
    background: str,
    sam_predictor=None,
    box_pad: int = 8,
) -> list[dict[str, object]]:
    corn_ids = parse_pair_folder_name(pair_dir.name)
    image = Image.open(image_path).convert("RGB")
    image_rgb = np.asarray(image)
    width, height = image.size
    selected = select_two_detections(detections, image.size) if len(detections) != 2 else detections
    assigned = assign_detections_to_ids(selected, corn_ids)

    full_masks: dict[str, Image.Image] = {}
    records: list[dict[str, object]] = []
    for item in assigned:
        box = clamp_box(item.detection.box_xyxy, width, height, pad=box_pad)
        crop = image.crop(box)
        if mask_backend == "sam":
            if sam_predictor is None:
                raise ValueError("sam_predictor is required when mask_backend='sam'")
            full_mask = sam_mask_from_full_image_box(image_rgb, box, sam_predictor)
            mask = crop_mask_to_box(full_mask, box)
        elif mask_backend == "box":
            full_mask = Image.new("L", image.size, 0)
            draw = ImageDraw.Draw(full_mask)
            draw.rectangle(box, fill=255)
            mask = make_box_mask(crop.size)
        else:
            raise ValueError(f"Unsupported mask backend: {mask_backend}")
        full_masks[item.corn_id] = full_mask

        stem = f"{image_path.stem}__{item.corn_id}"
        processed = composite_foreground(crop, mask, background)
        image_suffix = ".png" if processed.mode == "RGBA" else ".jpg"
        reid_path = out_root / f"images_sam_{background}" / item.corn_id / f"{stem}{image_suffix}"
        crop_path = out_root / "images_crop" / item.corn_id / f"{stem}.jpg"
        mask_path = out_root / "masks" / item.corn_id / f"{stem}.png"
        save_image(processed, reid_path)
        save_image(crop, crop_path)
        save_image(mask, mask_path)

        coverage = float((np.asarray(mask) > 127).mean())
        records.append(
            {
                "path": str(reid_path),
                "pid": item.corn_id,
                "domain": "corn",
                "source_path": str(image_path),
                "pair_folder": pair_dir.name,
                "crop_path": str(crop_path),
                "mask_path": str(mask_path),
                "box_xyxy": [int(v) for v in box],
                "detector_score": float(item.detection.score),
                "detector_label": item.detection.label,
                "mask_backend": mask_backend,
                "mask_coverage": coverage,
            }
        )

    overlay = draw_overlay(image, assigned, full_masks)
    rel_pair = pair_dir.relative_to(input_root)
    overlay_path = out_root / "overlays" / rel_pair / f"{image_path.stem}_overlay.jpg"
    save_image(overlay, overlay_path)
    for record in records:
        record["overlay_path"] = str(overlay_path)
    return records


def process_pair_folder_with_detections(
    pair_dir: Path,
    input_root: Path,
    out_root: Path,
    detections_by_image: dict[Path, list[Detection]],
    mask_backend: str,
    background: str = "white",
    sam_predictor=None,
    box_pad: int = 8,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for image_path in iter_images(pair_dir):
        detections = detections_by_image.get(image_path)
        if detections is None:
            raise KeyError(f"Missing detections for image: {image_path}")
        records.extend(
            process_one_image(
                image_path=image_path,
                pair_dir=pair_dir,
                input_root=input_root,
                out_root=out_root,
                detections=detections,
                mask_backend=mask_backend,
                background=background,
                sam_predictor=sam_predictor,
                box_pad=box_pad,
            )
        )
    return records


def build_reid_manifest(records: list[dict[str, object]], out_root: Path) -> dict[str, object]:
    return {
        "dataset": "corn_yolo_sam_reid",
        "image_root": str(out_root),
        "protocol": {
            "name": "corn_pair_yolo_sam_preprocessing",
            "description": "Two-corn package images split into one folder per corn ID.",
        },
        "records": records,
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def metadata_image_path(row: dict[str, object]) -> Path:
    yolo_image = str(row.get("yolo_image") or "")
    if yolo_image:
        return Path(yolo_image)
    return Path(str(row["image_path"]))


def process_metadata_rows(
    metadata_jsonl: Path,
    input_root: Path,
    out_root: Path,
    detect,
    detector_name: str,
    mask_backend: str,
    background: str,
    sam_predictor=None,
    box_pad: int = 8,
    limit: int = 0,
) -> tuple[list[dict[str, object]], list[dict[str, str]], int]:
    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    processed_images = 0
    base_dir = metadata_jsonl.parent

    for row in read_jsonl(metadata_jsonl):
        if limit and processed_images >= limit:
            break
        try:
            image_path = metadata_image_path(row)
            if not image_path.is_absolute():
                candidate = image_path
                if not candidate.exists():
                    candidate = base_dir / image_path
                image_path = candidate
            image_path = image_path.resolve()
            pair_folder = str(row["pair_folder"])
            pair_dir = input_root / pair_folder
            image = Image.open(image_path).convert("RGB")
            if detector_name == "yolo":
                detections = detect(image_path)
                detections = select_two_detections(detections, image.size)
            else:
                detections = fallback_pair_split_detections(image)
            row_records = process_one_image(
                image_path=image_path,
                pair_dir=pair_dir,
                input_root=input_root,
                out_root=out_root,
                detections=detections,
                mask_backend=mask_backend,
                background=background,
                sam_predictor=sam_predictor,
                box_pad=box_pad,
            )
            for record in row_records:
                record["original_source_path"] = str(row.get("image_path", ""))
                record["rotation_degrees"] = float(row.get("rotation_degrees", 0.0))
                record["split"] = str(row.get("split", ""))
                record["yolo_export_mode"] = str(row.get("yolo_export_mode", ""))
            records.extend(row_records)
            processed_images += 1
        except Exception as exc:
            failures.append({"image_path": str(row.get("image_path", "")), "error": str(exc)})
    return records, failures, processed_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split paired corn package photos into per-corn ReID folders.")
    parser.add_argument("--input-root", type=Path, default=default_corn_input_root())
    parser.add_argument("--out-root", type=Path, default=Path("data/corn_yolo_sam_reid"))
    parser.add_argument(
        "--metadata-jsonl",
        type=Path,
        default=None,
        help="Optional annotation/export metadata. When provided, process its yolo_image rows, usually the rotated YOLO export.",
    )
    parser.add_argument("--detector", choices=("yolo", "pair_split_fallback"), default="pair_split_fallback")
    parser.add_argument("--yolo-weights", type=Path, default=None)
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--mask-backend", choices=("sam", "box"), default="box")
    parser.add_argument("--sam-checkpoint", type=Path, default=None)
    parser.add_argument("--sam-model-type", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--background", choices=("white", "gray", "black", "transparent"), default="white")
    parser.add_argument("--box-pad", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Accepted for workflow compatibility; outputs are overwritten.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    out_root = args.out_root.resolve()
    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    if args.detector == "yolo":
        if args.yolo_weights is None:
            raise ValueError("--yolo-weights is required when --detector yolo")
        detect = build_yolo_detector(args.yolo_weights, args.yolo_conf)
    else:
        detect = None

    sam_predictor = None
    sam_device = ""
    if args.mask_backend == "sam":
        if args.sam_checkpoint is None:
            raise ValueError("--sam-checkpoint is required when --mask-backend sam")
        sam_predictor, sam_device = build_sam_predictor(args.sam_checkpoint, args.sam_model_type, args.device)

    if args.metadata_jsonl is not None:
        records, failures, processed_images = process_metadata_rows(
            metadata_jsonl=args.metadata_jsonl.resolve(),
            input_root=input_root,
            out_root=out_root,
            detect=detect,
            detector_name=args.detector,
            mask_backend=args.mask_backend,
            background=args.background,
            sam_predictor=sam_predictor,
            box_pad=args.box_pad,
            limit=args.limit,
        )
    else:
        pair_dirs = sorted(path for path in input_root.iterdir() if path.is_dir())
        records = []
        failures = []
        processed_images = 0

        for pair_dir in pair_dirs:
            try:
                parse_pair_folder_name(pair_dir.name)
            except ValueError:
                continue
            for image_path in iter_images(pair_dir):
                if args.limit and processed_images >= args.limit:
                    break
                try:
                    image = Image.open(image_path).convert("RGB")
                    if args.detector == "yolo":
                        detections = detect(image_path)  # type: ignore[misc]
                        detections = select_two_detections(detections, image.size)
                    else:
                        detections = fallback_pair_split_detections(image)
                    records.extend(
                        process_one_image(
                            image_path=image_path,
                            pair_dir=pair_dir,
                            input_root=input_root,
                            out_root=out_root,
                            detections=detections,
                            mask_backend=args.mask_backend,
                            background=args.background,
                            sam_predictor=sam_predictor,
                            box_pad=args.box_pad,
                        )
                    )
                    processed_images += 1
                except Exception as exc:
                    failures.append({"image_path": str(image_path), "error": str(exc)})
            if args.limit and processed_images >= args.limit:
                break

    write_jsonl(out_root / "metadata.jsonl", records)
    manifest = build_reid_manifest(records, out_root)
    manifest["preprocessing"] = {
        "input_root": str(input_root),
        "metadata_jsonl": str(args.metadata_jsonl.resolve()) if args.metadata_jsonl else "",
        "detector": args.detector,
        "yolo_weights": str(args.yolo_weights.resolve()) if args.yolo_weights else "",
        "mask_backend": args.mask_backend,
        "sam_checkpoint": str(args.sam_checkpoint.resolve()) if args.sam_checkpoint else "",
        "sam_model_type": args.sam_model_type if args.mask_backend == "sam" else "",
        "sam_device": sam_device,
        "background": args.background,
        "box_pad": args.box_pad,
        "processed_pair_images": processed_images,
        "failure_count": len(failures),
        "failures": failures,
    }
    manifest_path = out_root / "manifest_reid.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    by_pid: dict[str, int] = {}
    for row in records:
        by_pid[str(row["pid"])] = by_pid.get(str(row["pid"]), 0) + 1
    summary = {
        "processed_pair_images": processed_images,
        "reid_images": len(records),
        "ids": by_pid,
        "failure_count": len(failures),
        "out_root": str(out_root),
        "manifest": str(manifest_path),
        "metadata": str(out_root / "metadata.jsonl"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

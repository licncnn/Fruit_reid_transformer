from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Wogan stem-centered crop dataset for route-2 diagnostics.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=160)
    parser.add_argument("--search-top-frac", type=float, default=0.58)
    parser.add_argument("--min-mask-area", type=int, default=100)
    parser.add_argument("--visual-cases", type=int, default=48)
    return parser.parse_args()


def list_images(image_root: Path) -> list[Path]:
    return [
        path
        for path in sorted(image_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    try:
        rel = image_path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{image_path.stem}.png"
    except ValueError:
        return mask_root / image_path.parent.name / f"{image_path.stem}.png"


def load_mask(image_path: Path, image_root: Path, mask_root: Path, size: tuple[int, int]) -> np.ndarray:
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if not mask_path.exists():
        return np.ones((size[1], size[0]), dtype=bool)
    mask = Image.open(mask_path).convert("L").resize(size, Image.Resampling.NEAREST)
    return np.asarray(mask) > 127


def detect_stem_center(rgb: np.ndarray, mask: np.ndarray, search_top_frac: float, min_mask_area: int) -> tuple[int, int, float]:
    height, width = mask.shape
    valid = mask.copy()
    ys, xs = np.where(mask)
    if len(xs) < min_mask_area:
        return width // 2, height // 3, 0.0

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    y_cut = y_min + int((y_max - y_min + 1) * max(0.20, min(0.95, float(search_top_frac))))
    valid &= np.arange(height)[:, None] <= y_cut

    arr = rgb.astype(np.float32) / 255.0
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    max_rgb = arr.max(axis=2)
    min_rgb = arr.min(axis=2)
    saturation = (max_rgb - min_rgb) / np.maximum(max_rgb, 1e-6)
    green_brown = np.maximum(green - 0.5 * (red + blue), 0.0)
    darkness = np.maximum(0.72 - gray, 0.0)
    center_prior = 1.0 - np.abs(np.arange(width, dtype=np.float32)[None, :] - (x_min + x_max) / 2.0) / max(width, 1)
    top_prior = 1.0 - (np.arange(height, dtype=np.float32)[:, None] - y_min).clip(min=0) / max(y_max - y_min + 1, 1)
    score = (0.55 * darkness + 0.35 * green_brown + 0.10 * saturation) * (0.65 + 0.35 * center_prior) * (
        0.55 + 0.45 * top_prior
    )
    score[~valid] = 0.0
    score = cv2.GaussianBlur(score.astype(np.float32), (11, 11), 0)
    _, max_value, _, max_loc = cv2.minMaxLoc(score)
    x, y = int(max_loc[0]), int(max_loc[1])
    if max_value <= 1e-8:
        x, y = int(np.median(xs)), y_min + (y_max - y_min) // 5
    return x, y, float(max_value)


def crop_square(image: Image.Image, center: tuple[int, int], crop_size: int) -> Image.Image:
    width, height = image.size
    size = max(16, int(crop_size))
    half = size // 2
    cx, cy = center
    left = max(0, min(width - size, cx - half))
    top = max(0, min(height - size, cy - half))
    right = min(width, left + size)
    bottom = min(height, top + size)
    crop = image.crop((left, top, right, bottom))
    if crop.size != (size, size):
        canvas = Image.new("RGB", (size, size), tuple(int(v) for v in np.asarray(image).reshape(-1, 3).mean(axis=0)))
        canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
        crop = canvas
    return crop


def draw_case(image: Image.Image, center: tuple[int, int], crop_size: int, label: str, cell: int = 180) -> Image.Image:
    base = image.copy().convert("RGB")
    draw = ImageDraw.Draw(base)
    cx, cy = center
    half = crop_size // 2
    draw.rectangle((cx - half, cy - half, cx + half, cy + half), outline=(255, 0, 0), width=4)
    draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(0, 255, 0))
    base.thumbnail((cell, cell), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (cell, cell + 24), (255, 255, 255))
    canvas.paste(base, ((cell - base.width) // 2, 24 + (cell - base.height) // 2))
    ImageDraw.Draw(canvas).text((4, 4), label[:28], fill=(0, 0, 0))
    return canvas


def write_visual_board(cases: list[Image.Image], out_path: Path, cols: int = 6) -> None:
    if not cases:
        return
    width, height = cases[0].size
    rows = int(math.ceil(len(cases) / float(cols)))
    board = Image.new("RGB", (cols * width, rows * height), (255, 255, 255))
    for idx, case in enumerate(cases):
        board.paste(case, ((idx % cols) * width, (idx // cols) * height))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    image_root = args.image_root.resolve()
    mask_root = args.mask_root.resolve()
    out_images = args.out_root / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    visual_cases: list[Image.Image] = []

    for image_path in list_images(image_root):
        rel = image_path.resolve().relative_to(image_root)
        out_path = out_images / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        rgb = np.asarray(image)
        mask = load_mask(image_path, image_root, mask_root, image.size)
        x, y, score = detect_stem_center(rgb, mask, args.search_top_frac, args.min_mask_area)
        crop = crop_square(image, (x, y), args.crop_size)
        crop.save(out_path, quality=95)
        rows.append(
            {
                "source": str(image_path),
                "crop": str(out_path),
                "pid": rel.parent.name,
                "stem_x": x,
                "stem_y": y,
                "score": f"{score:.6f}",
            }
        )
        if len(visual_cases) < args.visual_cases:
            visual_cases.append(draw_case(image, (x, y), args.crop_size, rel.as_posix()))

    summary = {
        "image_root": str(image_root),
        "mask_root": str(mask_root),
        "out_images": str(out_images),
        "num_images": len(rows),
        "crop_size": args.crop_size,
        "search_top_frac": args.search_top_frac,
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "stem_crop_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out_root / "stem_crop_rows.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["source", "crop"])
        writer.writeheader()
        writer.writerows(rows)
    write_visual_board(visual_cases, args.out_root / "stem_crop_visual_board.jpg")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

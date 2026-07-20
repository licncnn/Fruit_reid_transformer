from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def normalize_map(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    out = values.astype(np.float32)
    if valid is None:
        selected = np.isfinite(out)
    else:
        selected = valid.astype(bool) & np.isfinite(out)
    if not selected.any():
        return np.zeros_like(out, dtype=np.float32)
    lo = float(out[selected].min())
    hi = float(out[selected].max())
    norm = (out - lo) / (hi - lo + 1e-6)
    norm[~np.isfinite(norm)] = 0.0
    if valid is not None:
        norm = norm * valid.astype(np.float32)
    return norm.clip(0.0, 1.0)


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    rel = image_path.relative_to(image_root)
    return mask_root / rel.parent / f"{image_path.stem}.png"


def read_mask(image_path: Path, image_root: Path, mask_root: Path, size: tuple[int, int]) -> np.ndarray:
    path = mask_path_for(image_path, image_root, mask_root)
    if not path.exists():
        return np.ones((size[1], size[0]), dtype=np.uint8)
    mask = Image.open(path).convert("L").resize(size, Image.Resampling.NEAREST)
    return (np.asarray(mask) > 127).astype(np.uint8)


def fft_high(gray: np.ndarray, filter_d: float = 70.0) -> np.ndarray:
    height, width = gray.shape
    yy, xx = np.mgrid[:height, :width]
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    distance_square = (yy - center_y) ** 2 + (xx - center_x) ** 2
    high_pass = 1.0 - np.exp(-distance_square / (2.0 * filter_d**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = spectrum * high_pass
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered)))
    return normalize_map(high)


def non_hf_weight(high: np.ndarray) -> np.ndarray:
    lo = np.percentile(high, 85)
    hi = np.percentile(high, 98)
    ramp = np.clip((high - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return 0.25 + 0.75 * (1.0 - ramp)


def rgb_to_lab_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = hsv[..., 0] / 179.0
    hsv[..., 1:] = hsv[..., 1:] / 255.0
    return lab, hsv


def box_blur(values: np.ndarray, kernel: int) -> np.ndarray:
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return cv2.GaussianBlur(values, (kernel, kernel), 0)


def build_maps(rgb: np.ndarray, mask: np.ndarray, kernel: int) -> dict[str, np.ndarray]:
    lab, hsv = rgb_to_lab_hsv(rgb)
    base_lab = box_blur(lab, kernel)
    base_hsv = box_blur(hsv, kernel)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0
    high = fft_high(gray)
    nonhf = non_hf_weight(high)
    valid = mask.astype(np.float32)

    dark = np.maximum(base_lab[..., 0] - lab[..., 0], 0.0)
    ab = np.sqrt((lab[..., 1] - base_lab[..., 1]) ** 2 + (lab[..., 2] - base_lab[..., 2]) ** 2)
    sat = np.abs(hsv[..., 1] - base_hsv[..., 1])
    deltae = np.sqrt(
        0.30 * (lab[..., 0] - base_lab[..., 0]) ** 2
        + (lab[..., 1] - base_lab[..., 1]) ** 2
        + (lab[..., 2] - base_lab[..., 2]) ** 2
    )

    maps = {
        "HF": normalize_map(high, valid > 0),
        "C_dark": normalize_map(dark * nonhf, valid > 0),
        "C_ab": normalize_map(ab * nonhf, valid > 0),
        "C_s": normalize_map(sat * nonhf, valid > 0),
        "C_deltaE": normalize_map(deltae * nonhf, valid > 0),
    }
    maps["C_CCR"] = normalize_map(0.4 * maps["C_dark"] + 0.4 * maps["C_ab"] + 0.2 * maps["C_s"], valid > 0)
    for key in list(maps):
        maps[key] = maps[key] * valid
    return maps


def edge_band(mask: np.ndarray, radius: int = 6) -> np.ndarray:
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return ((dilated - eroded) > 0).astype(np.uint8)


def heatmap(values: np.ndarray) -> Image.Image:
    arr = (normalize_map(values) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(arr, cv2.COLORMAP_JET)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def overlay(rgb: Image.Image, values: np.ndarray, alpha: float = 0.45) -> Image.Image:
    hm = heatmap(values).resize(rgb.size)
    return Image.blend(rgb.convert("RGB"), hm, alpha)


def mask_overlay(rgb: Image.Image, mask: np.ndarray) -> Image.Image:
    base = rgb.convert("RGB")
    color = Image.new("RGB", base.size, (0, 180, 90))
    mask_img = Image.fromarray((mask * 120).astype(np.uint8)).resize(base.size, Image.Resampling.NEAREST)
    return Image.composite(color, base, mask_img)


def make_board(image_path: Path, image_root: Path, mask_root: Path, out_path: Path, kernel: int) -> None:
    rgb_img = Image.open(image_path).convert("RGB")
    rgb = np.asarray(rgb_img)
    mask = read_mask(image_path, image_root, mask_root, rgb_img.size)
    maps = build_maps(rgb, mask, kernel)
    panels: list[tuple[str, Image.Image]] = [
        ("Original", rgb_img),
        ("SAM", mask_overlay(rgb_img, mask)),
    ]
    for key in ("HF", "C_dark", "C_ab", "C_s", "C_deltaE", "C_CCR"):
        panels.append((key, overlay(rgb_img, maps[key])))
    thumb_w, thumb_h = 220, 220
    title_h = 34
    board = Image.new("RGB", (thumb_w * len(panels), thumb_h + title_h), (255, 255, 255))
    draw = ImageDraw.Draw(board)
    for idx, (title, panel) in enumerate(panels):
        x = idx * thumb_w
        draw.text((x + 8, 8), title, fill=(0, 0, 0))
        board.paste(panel.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR), (x, title_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def stats_for_image(image_path: Path, image_root: Path, mask_root: Path, kernel: int) -> list[dict[str, object]]:
    rgb_img = Image.open(image_path).convert("RGB")
    rgb = np.asarray(rgb_img)
    mask = read_mask(image_path, image_root, mask_root, rgb_img.size)
    maps = build_maps(rgb, mask, kernel)
    edge = edge_band(mask)
    outside = 1 - mask
    high_pixels = maps["HF"] >= np.percentile(maps["HF"][mask > 0], 80) if (mask > 0).any() else maps["HF"] > 1
    rows = []
    rel = image_path.relative_to(image_root).as_posix()
    for name, values in maps.items():
        total = float(values.sum() + 1e-8)
        active = values >= np.percentile(values[mask > 0], 90) if (mask > 0).any() else values > 1
        rows.append(
            {
                "image": rel,
                "pid": image_path.parent.name,
                "map": name,
                "energy": total,
                "active_area_ratio": float((active & (mask > 0)).sum() / max(1, int((mask > 0).sum()))),
                "outside_ratio": float((values * outside).sum() / total),
                "edge_ratio": float((values * edge).sum() / total),
                "hf_overlap_ratio": float(values[high_pixels].sum() / total),
            }
        )
    return rows


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "pid", "map", "energy", "active_area_ratio", "outside_ratio", "edge_ratio", "hf_overlap_ratio"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose corn SAM-constrained CCR color maps.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--kernel", type=int, default=33)
    parser.add_argument("--max-visuals", type=int, default=80)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    images = iter_images(args.image_root)
    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(images):
        rows.extend(stats_for_image(image_path, args.image_root, args.mask_root, args.kernel))
        if index % max(1, args.stride) == 0 and index // max(1, args.stride) < args.max_visuals:
            rel = image_path.relative_to(args.image_root)
            out_path = args.out_dir / "visuals" / rel.parent / f"{image_path.stem}_ccr_board.jpg"
            make_board(image_path, args.image_root, args.mask_root, out_path, args.kernel)
    write_tsv(args.out_dir / "corn_ccr_map_stats.tsv", rows)

    summary: dict[str, dict[str, float]] = {}
    for name in sorted({str(row["map"]) for row in rows}):
        items = [row for row in rows if row["map"] == name]
        summary[name] = {
            "n": float(len(items)),
            "active_area_ratio_mean": float(np.mean([float(row["active_area_ratio"]) for row in items])),
            "outside_ratio_mean": float(np.mean([float(row["outside_ratio"]) for row in items])),
            "edge_ratio_mean": float(np.mean([float(row["edge_ratio"]) for row in items])),
            "hf_overlap_ratio_mean": float(np.mean([float(row["hf_overlap_ratio"]) for row in items])),
        }
    (args.out_dir / "corn_ccr_map_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(images), "rows": len(rows), "out_dir": str(args.out_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

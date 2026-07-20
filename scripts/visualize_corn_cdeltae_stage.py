from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    rel: Path
    pid: str


def iter_images(root: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            rel = path.relative_to(root)
            records.append(ImageRecord(path=path, rel=rel, pid=rel.parts[0] if rel.parts else "unknown"))
    return records


def normalize_map(values: np.ndarray, valid: np.ndarray | None = None, robust: bool = True) -> np.ndarray:
    out = values.astype(np.float32)
    if valid is None:
        selected = np.isfinite(out)
    else:
        selected = valid.astype(bool) & np.isfinite(out)
    if not selected.any():
        return np.zeros_like(out, dtype=np.float32)
    if robust:
        lo = float(np.percentile(out[selected], 1))
        hi = float(np.percentile(out[selected], 99))
    else:
        lo = float(out[selected].min())
        hi = float(out[selected].max())
    norm = (out - lo) / (hi - lo + 1e-6)
    norm[~np.isfinite(norm)] = 0.0
    if valid is not None:
        norm *= valid.astype(np.float32)
    return norm.clip(0.0, 1.0)


def read_mask(mask_path: Path, size: tuple[int, int]) -> np.ndarray:
    if not mask_path.exists():
        return np.ones((size[1], size[0]), dtype=np.uint8)
    mask = Image.open(mask_path).convert("L").resize(size, Image.Resampling.NEAREST)
    return (np.asarray(mask) > 127).astype(np.uint8)


def mask_path_for(record: ImageRecord, mask_root: Path) -> Path:
    return mask_root / record.rel.parent / f"{record.path.stem}.png"


def sibling_path_for(record: ImageRecord, root: Path) -> Path:
    return root / record.rel


def rgb_to_lab_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179.0
    hsv[..., 1:] /= 255.0
    return lab, hsv


def gaussian_blur(values: np.ndarray, kernel: int) -> np.ndarray:
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return cv2.GaussianBlur(values, (kernel, kernel), 0)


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


def non_hf_weight(high: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    valid = mask > 0
    if not valid.any():
        return np.ones_like(high, dtype=np.float32)
    if mode == "none":
        return np.ones_like(high, dtype=np.float32)
    if mode == "weak":
        lo_q, hi_q, floor = 88, 99, 0.35
    elif mode == "mid":
        lo_q, hi_q, floor = 80, 97, 0.20
    elif mode == "strong":
        lo_q, hi_q, floor = 70, 95, 0.05
    else:
        raise ValueError(f"Unsupported non-HF mode: {mode}")
    lo = float(np.percentile(high[valid], lo_q))
    hi = float(np.percentile(high[valid], hi_q))
    ramp = np.clip((high - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return floor + (1.0 - floor) * (1.0 - ramp)


def soft_inner_weight(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(np.float32)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip(dist / float(radius), 0.25, 1.0)
    return weight * mask.astype(np.float32)


def edge_band(mask: np.ndarray, radius: int = 6) -> np.ndarray:
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return ((dilated - eroded) > 0).astype(np.uint8)


def build_label_risk_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab, hsv = rgb_to_lab_hsv(rgb)
    l = lab[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]
    valid = mask > 0
    if not valid.any():
        return np.zeros(mask.shape, dtype=np.uint8)
    low_sat_bright = (s < 0.20) & (v > np.percentile(v[valid], 72))
    very_bright = l > np.percentile(l[valid], 92)
    gray_or_white = low_sat_bright & very_bright
    # Labels / QR stickers tend to be compact high-contrast white or gray patches.
    kernel = np.ones((9, 9), np.uint8)
    risk = cv2.morphologyEx(gray_or_white.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return (risk * mask).astype(np.uint8)


def build_highlight_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab, hsv = rgb_to_lab_hsv(rgb)
    s = hsv[..., 1]
    v = hsv[..., 2]
    l = lab[..., 0]
    valid = mask > 0
    if not valid.any():
        return np.zeros(mask.shape, dtype=np.uint8)
    bright_v = v > np.percentile(v[valid], 90)
    bright_l = l > np.percentile(l[valid], 90)
    low_sat = s < 0.35
    highlight = (bright_v | bright_l) & low_sat
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx((highlight & valid).astype(np.uint8), cv2.MORPH_OPEN, kernel)


def build_maps(rgb: np.ndarray, mask: np.ndarray, kernel: int, nonhf_mode: str, inner_radius: int) -> dict[str, np.ndarray]:
    lab, hsv = rgb_to_lab_hsv(rgb)
    base_lab = gaussian_blur(lab, kernel)
    base_hsv = gaussian_blur(hsv, kernel)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0
    high = fft_high(gray)
    valid_weight = soft_inner_weight(mask, inner_radius)
    nonhf = non_hf_weight(high, mask, nonhf_mode)
    highlight = build_highlight_mask(rgb, mask)
    valid_no_highlight = valid_weight * (1.0 - highlight.astype(np.float32))

    dark = np.maximum(base_lab[..., 0] - lab[..., 0], 0.0)
    ab = np.sqrt((lab[..., 1] - base_lab[..., 1]) ** 2 + (lab[..., 2] - base_lab[..., 2]) ** 2)
    sat = np.abs(hsv[..., 1] - base_hsv[..., 1])
    deltae = np.sqrt(
        0.30 * (lab[..., 0] - base_lab[..., 0]) ** 2
        + (lab[..., 1] - base_lab[..., 1]) ** 2
        + (lab[..., 2] - base_lab[..., 2]) ** 2
    )

    maps = {
        "HF": normalize_map(high, mask > 0),
        "C_dark": normalize_map(dark * nonhf * valid_no_highlight, mask > 0),
        "C_ab": normalize_map(ab * nonhf * valid_no_highlight, mask > 0),
        "C_s": normalize_map(sat * nonhf * valid_no_highlight, mask > 0),
        "C_deltaE": normalize_map(deltae * nonhf * valid_no_highlight, mask > 0),
    }
    maps["C_CCR"] = normalize_map(0.35 * maps["C_dark"] + 0.45 * maps["C_ab"] + 0.20 * maps["C_s"], mask > 0)
    for key in list(maps):
        maps[key] = maps[key] * mask.astype(np.float32)
    maps["highlight"] = highlight.astype(np.float32)
    maps["label_risk"] = build_label_risk_mask(rgb, mask).astype(np.float32)
    maps["mask_only"] = mask.astype(np.float32)
    maps["C_deltaE_shuffled"] = spatial_shuffle_map(maps["C_deltaE"], mask, seed=stable_seed(rgb.shape, maps["C_deltaE"].sum()))
    return maps


def stable_seed(shape: tuple[int, ...], value: float) -> int:
    return int((shape[0] * 73856093 + shape[1] * 19349663 + int(value * 1_000_000)) % (2**31 - 1))


def spatial_shuffle_map(values: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    height, width = values.shape
    shift_y = rng.randint(max(1, height // 8), max(2, height // 2))
    shift_x = rng.randint(max(1, width // 8), max(2, width // 2))
    if rng.random() < 0.5:
        shift_y = -shift_y
    if rng.random() < 0.5:
        shift_x = -shift_x
    shuffled = np.roll(values, shift=(shift_y, shift_x), axis=(0, 1))
    if rng.random() < 0.5:
        shuffled = np.flip(shuffled, axis=1)
    return normalize_map(shuffled * mask.astype(np.float32), mask > 0)


def heatmap(values: np.ndarray) -> Image.Image:
    arr = (normalize_map(values) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(arr, cv2.COLORMAP_JET)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def overlay(rgb: Image.Image, values: np.ndarray, alpha: float = 0.45) -> Image.Image:
    hm = heatmap(values).resize(rgb.size, Image.Resampling.BILINEAR)
    return Image.blend(rgb.convert("RGB"), hm, alpha)


def binary_overlay(rgb: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha: int = 110) -> Image.Image:
    base = rgb.convert("RGBA")
    tint = Image.new("RGBA", base.size, (*color, alpha))
    mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(base.size, Image.Resampling.NEAREST)
    out = Image.composite(tint, base, mask_img)
    return out.convert("RGB")


def combined_risk_overlay(rgb: Image.Image, highlight: np.ndarray, label_risk: np.ndarray) -> Image.Image:
    out = binary_overlay(rgb, highlight, (255, 225, 0), 115).convert("RGBA")
    red = Image.new("RGBA", out.size, (255, 0, 0, 125))
    label_img = Image.fromarray((label_risk > 0).astype(np.uint8) * 255).resize(out.size, Image.Resampling.NEAREST)
    out = Image.composite(red, out, label_img)
    return out.convert("RGB")


def crop_or_pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image.convert("RGB"), ((side - width) // 2, (side - height) // 2))
    return canvas


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def fit_text(text: str, max_width: int, font: ImageFont.ImageFont) -> str:
    if len(text) <= 8:
        return text
    # Keep filenames readable without overflowing the title cell.
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)
    if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
        return text
    suffix = "..."
    for length in range(len(text), 3, -1):
        candidate = text[:length] + suffix
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            return candidate
    return text[:3] + suffix


def make_grid_board(
    rows: list[tuple[str, list[tuple[str, Image.Image]]]],
    out_path: Path,
    thumb: int = 180,
    title_h: int = 36,
    row_label_w: int = 210,
) -> None:
    if not rows:
        return
    columns = max(len(panels) for _label, panels in rows)
    font = load_font(16)
    small_font = load_font(13)
    width = row_label_w + columns * thumb
    height = title_h + len(rows) * (thumb + title_h)
    board = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(board)

    first_panels = rows[0][1]
    for col, (title, _image) in enumerate(first_panels):
        x = row_label_w + col * thumb
        draw.rectangle((x, 0, x + thumb, title_h), fill=(242, 242, 242), outline=(220, 220, 220))
        draw.text((x + 8, 9), fit_text(title, thumb - 16, font), fill=(0, 0, 0), font=font)

    for row_idx, (row_label, panels) in enumerate(rows):
        y = title_h + row_idx * (thumb + title_h)
        draw.rectangle((0, y, row_label_w, y + thumb + title_h), fill=(248, 248, 248), outline=(225, 225, 225))
        label_lines = wrap_text(row_label, 22)
        for line_idx, line in enumerate(label_lines[:4]):
            draw.text((8, y + 10 + line_idx * 18), line, fill=(0, 0, 0), font=small_font)
        for col, (title, image) in enumerate(panels):
            x = row_label_w + col * thumb
            draw.rectangle((x, y, x + thumb, y + title_h), fill=(250, 250, 250), outline=(230, 230, 230))
            if row_idx > 0:
                draw.text((x + 8, y + 9), fit_text(title, thumb - 16, small_font), fill=(60, 60, 60), font=small_font)
            panel = crop_or_pad_to_square(image).resize((thumb, thumb), Image.Resampling.BILINEAR)
            board.paste(panel, (x, y + title_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def wrap_text(text: str, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        current += char
        if len(current) >= width:
            lines.append(current)
            current = ""
    if current:
        lines.append(current)
    return lines


def active_mask(values: np.ndarray, mask: np.ndarray, percentile: float = 90) -> np.ndarray:
    valid = mask > 0
    if not valid.any():
        return np.zeros(mask.shape, dtype=np.uint8)
    threshold = float(np.percentile(values[valid], percentile))
    return ((values >= threshold) & valid).astype(np.uint8)


def stats_for_record(record: ImageRecord, image_root: Path, mask_root: Path, sam_white_root: Path | None, kernel: int, nonhf_mode: str, inner_radius: int) -> dict[str, object]:
    rgb_img = Image.open(record.path).convert("RGB")
    rgb = np.asarray(rgb_img)
    mask = read_mask(mask_path_for(record, mask_root), rgb_img.size)
    maps = build_maps(rgb, mask, kernel, nonhf_mode, inner_radius)
    valid = mask > 0
    edge = edge_band(mask)
    high_hf = maps["HF"] >= np.percentile(maps["HF"][valid], 80) if valid.any() else maps["HF"] > 1
    c_active = active_mask(maps["C_deltaE"], mask, 90)
    total_c = float(maps["C_deltaE"].sum() + 1e-8)
    total_hf = float(maps["HF"].sum() + 1e-8)
    highlight = maps["highlight"] > 0
    label_risk = maps["label_risk"] > 0
    sam_white_exists = bool(sam_white_root and sibling_path_for(record, sam_white_root).exists())
    return {
        "image": record.rel.as_posix(),
        "pid": record.pid,
        "sam_white_exists": sam_white_exists,
        "sam_area_ratio": float(mask.mean()),
        "hf_energy": total_hf,
        "cdeltae_energy": total_c,
        "cdeltae_active_area_ratio": float(c_active.sum() / max(1, int(valid.sum()))),
        "cdeltae_hf_overlap_ratio": float(maps["C_deltaE"][high_hf].sum() / total_c),
        "cdeltae_lowhf_ratio": float(maps["C_deltaE"][~high_hf & valid].sum() / total_c),
        "cdeltae_edge_ratio": float((maps["C_deltaE"] * edge).sum() / total_c),
        "cdeltae_highlight_ratio": float((maps["C_deltaE"] * highlight).sum() / total_c),
        "cdeltae_label_risk_ratio": float((maps["C_deltaE"] * label_risk).sum() / total_c),
        "highlight_area_ratio": float((highlight & valid).sum() / max(1, int(valid.sum()))),
        "label_risk_area_ratio": float((label_risk & valid).sum() / max(1, int(valid.sum()))),
        "outside_ratio": float((maps["C_deltaE"] * (1 - mask)).sum() / total_c),
    }


def make_panels(record: ImageRecord, mask_root: Path, sam_white_root: Path | None, kernel: int, nonhf_mode: str, inner_radius: int) -> list[tuple[str, Image.Image]]:
    rgb_img = Image.open(record.path).convert("RGB")
    rgb = np.asarray(rgb_img)
    mask = read_mask(mask_path_for(record, mask_root), rgb_img.size)
    maps = build_maps(rgb, mask, kernel, nonhf_mode, inner_radius)
    sam_white_path = sibling_path_for(record, sam_white_root) if sam_white_root else None
    sam_white = Image.open(sam_white_path).convert("RGB") if sam_white_path and sam_white_path.exists() else binary_overlay(rgb_img, mask, (255, 255, 255), 255)
    high_hf_mask = active_mask(maps["HF"], mask, 80)
    c_active = active_mask(maps["C_deltaE"], mask, 90)
    c_minus_hf = (c_active & (high_hf_mask == 0)).astype(np.uint8)
    return [
        ("Crop", rgb_img),
        ("SAM", binary_overlay(rgb_img, mask, (0, 180, 90), 100)),
        ("SAM-white", sam_white),
        ("HF", overlay(rgb_img, maps["HF"])),
        ("C_dark", overlay(rgb_img, maps["C_dark"])),
        ("C_ab", overlay(rgb_img, maps["C_ab"])),
        ("C_s", overlay(rgb_img, maps["C_s"])),
        ("C_deltaE", overlay(rgb_img, maps["C_deltaE"])),
        ("C_CCR", overlay(rgb_img, maps["C_CCR"])),
        ("C_deltaE-HF", binary_overlay(rgb_img, c_minus_hf, (255, 70, 0), 130)),
        ("Shuffled", overlay(rgb_img, maps["C_deltaE_shuffled"])),
        ("HL/label", combined_risk_overlay(rgb_img, maps["highlight"], maps["label_risk"])),
    ]


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def select_top(rows: list[dict[str, object]], key: str, n: int, reverse: bool = True) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: float(row[key]), reverse=reverse)[:n]


def select_random(rows: list[dict[str, object]], n: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    sample = list(rows)
    rng.shuffle(sample)
    return sample[:n]


def records_by_image(records: list[ImageRecord]) -> dict[str, ImageRecord]:
    return {record.rel.as_posix(): record for record in records}


def make_named_board(
    name: str,
    selected_rows: list[dict[str, object]],
    record_lookup: dict[str, ImageRecord],
    mask_root: Path,
    sam_white_root: Path | None,
    out_dir: Path,
    kernel: int,
    nonhf_mode: str,
    inner_radius: int,
    max_rows: int,
    columns: list[str] | None = None,
) -> None:
    board_rows: list[tuple[str, list[tuple[str, Image.Image]]]] = []
    for row in selected_rows[:max_rows]:
        record = record_lookup[str(row["image"])]
        panels = make_panels(record, mask_root, sam_white_root, kernel, nonhf_mode, inner_radius)
        if columns is not None:
            panels = [panel for panel in panels if panel[0] in columns]
        label = (
            f"{row['image']}\n"
            f"C={float(row['cdeltae_energy']):.2f} "
            f"lowHF={float(row['cdeltae_lowhf_ratio']):.2f}\n"
            f"HL={float(row['cdeltae_highlight_ratio']):.2f} "
            f"label={float(row['cdeltae_label_risk_ratio']):.2f}"
        )
        board_rows.append((label, panels))
    make_grid_board(board_rows, out_dir / name, thumb=170 if max_rows >= 10 else 190)


def write_group_stats(out_dir: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    c_values = np.asarray([float(row["cdeltae_energy"]) for row in rows], dtype=np.float32)
    hf_values = np.asarray([float(row["hf_energy"]) for row in rows], dtype=np.float32)
    hl_values = np.asarray([float(row["highlight_area_ratio"]) for row in rows], dtype=np.float32)
    c_hi = float(np.percentile(c_values, 70))
    c_lo = float(np.percentile(c_values, 30))
    hf_hi = float(np.percentile(hf_values, 70))
    hf_lo = float(np.percentile(hf_values, 30))
    hl_hi = float(np.percentile(hl_values, 70))
    groups = {
        "all": rows,
        "high_color": [row for row in rows if float(row["cdeltae_energy"]) >= c_hi],
        "low_color": [row for row in rows if float(row["cdeltae_energy"]) <= c_lo],
        "high_hf": [row for row in rows if float(row["hf_energy"]) >= hf_hi],
        "low_hf": [row for row in rows if float(row["hf_energy"]) <= hf_lo],
        "low_hf_high_color": [
            row for row in rows if float(row["hf_energy"]) <= hf_lo and float(row["cdeltae_energy"]) >= c_hi
        ],
        "high_highlight": [row for row in rows if float(row["highlight_area_ratio"]) >= hl_hi],
    }
    out_rows: list[dict[str, object]] = []
    for name, items in groups.items():
        if not items:
            out_rows.append({"group": name, "n": 0})
            continue
        out_rows.append(
            {
                "group": name,
                "n": len(items),
                "cdeltae_energy_mean": float(np.mean([float(row["cdeltae_energy"]) for row in items])),
                "cdeltae_lowhf_ratio_mean": float(np.mean([float(row["cdeltae_lowhf_ratio"]) for row in items])),
                "cdeltae_hf_overlap_ratio_mean": float(np.mean([float(row["cdeltae_hf_overlap_ratio"]) for row in items])),
                "cdeltae_edge_ratio_mean": float(np.mean([float(row["cdeltae_edge_ratio"]) for row in items])),
                "cdeltae_highlight_ratio_mean": float(np.mean([float(row["cdeltae_highlight_ratio"]) for row in items])),
                "cdeltae_label_risk_ratio_mean": float(np.mean([float(row["cdeltae_label_risk_ratio"]) for row in items])),
                "outside_ratio_mean": float(np.mean([float(row["outside_ratio"]) for row in items])),
            }
        )
    write_tsv(out_dir / "corn_query_group_stats.tsv", out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Corn SAM-constrained C_deltaE visualization boards.")
    parser.add_argument("--image-root", type=Path, default=Path("data/corn_yolo_sam_reid_rotated_v1/images_crop"))
    parser.add_argument("--mask-root", type=Path, default=Path("data/corn_yolo_sam_reid_rotated_v1/masks"))
    parser.add_argument("--sam-white-root", type=Path, default=Path("data/corn_yolo_sam_reid_rotated_v1/images_sam_white"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_stage_visual_cdeltae"))
    parser.add_argument("--kernel", type=int, default=33)
    parser.add_argument("--nonhf-mode", choices=["none", "weak", "mid", "strong"], default="weak")
    parser.add_argument("--inner-radius", type=int, default=6)
    parser.add_argument("--max-board-rows", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    records = iter_images(args.image_root)
    if not records:
        raise FileNotFoundError(f"No corn images found under {args.image_root}")
    rows = [
        stats_for_record(record, args.image_root, args.mask_root, args.sam_white_root, args.kernel, args.nonhf_mode, args.inner_radius)
        for record in records
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "corn_query_delta_real_vs_shuffled.tsv", rows)
    write_group_stats(args.out_dir, rows)

    record_lookup = records_by_image(records)
    visual_rows: list[dict[str, object]] = []

    preprocess_cols = ["Crop", "SAM", "SAM-white", "HL/label"]
    color_cols = ["Crop", "SAM-white", "HF", "C_dark", "C_ab", "C_s", "C_deltaE", "C_CCR", "C_deltaE-HF"]
    shuffled_cols = ["Crop", "HF", "C_deltaE", "Shuffled", "SAM", "HL/label"]

    selections = {
        "corn_preprocess_quality_board.jpg": (select_random(rows, args.max_board_rows, args.seed), preprocess_cols),
        "corn_color_cue_board_random.jpg": (select_random(rows, args.max_board_rows, args.seed + 1), color_cols),
        "corn_color_cue_board_high_color.jpg": (select_top(rows, "cdeltae_energy", args.max_board_rows), color_cols),
        "corn_real_vs_shuffled_board.jpg": (select_top(rows, "cdeltae_lowhf_ratio", args.max_board_rows), shuffled_cols),
        "corn_lowHF_highColor_board.jpg": (
            sorted(rows, key=lambda row: (float(row["cdeltae_energy"]), -float(row["hf_energy"])), reverse=True)[: args.max_board_rows],
            color_cols,
        ),
        "corn_highlight_label_risk_board.jpg": (
            sorted(
                rows,
                key=lambda row: float(row["cdeltae_highlight_ratio"]) + float(row["cdeltae_label_risk_ratio"]),
                reverse=True,
            )[: args.max_board_rows],
            shuffled_cols,
        ),
        # Until per-query improved/degraded files are synchronized locally, use map-quality proxies:
        # improved = high C_deltaE with low HF overlap; degraded = high highlight/label/edge risk.
        "corn_improved_queries_board.jpg": (
            sorted(rows, key=lambda row: (float(row["cdeltae_lowhf_ratio"]), float(row["cdeltae_energy"])), reverse=True)[
                : args.max_board_rows
            ],
            color_cols,
        ),
        "corn_degraded_queries_board.jpg": (
            sorted(
                rows,
                key=lambda row: (
                    float(row["cdeltae_highlight_ratio"])
                    + float(row["cdeltae_label_risk_ratio"])
                    + float(row["cdeltae_edge_ratio"])
                ),
                reverse=True,
            )[: args.max_board_rows],
            color_cols,
        ),
    }

    for board_name, (selected, columns) in selections.items():
        make_named_board(
            board_name,
            selected,
            record_lookup,
            args.mask_root,
            args.sam_white_root,
            args.out_dir,
            args.kernel,
            args.nonhf_mode,
            args.inner_radius,
            args.max_board_rows,
            columns,
        )
        for row in selected:
            marked = dict(row)
            marked["board"] = board_name
            visual_rows.append(marked)

    write_tsv(args.out_dir / "corn_visual_sample_list.tsv", visual_rows)

    summary = {
        "images": len(records),
        "out_dir": str(args.out_dir),
        "kernel": args.kernel,
        "nonhf_mode": args.nonhf_mode,
        "inner_radius": args.inner_radius,
        "mean": {
            "cdeltae_lowhf_ratio": float(np.mean([float(row["cdeltae_lowhf_ratio"]) for row in rows])),
            "cdeltae_hf_overlap_ratio": float(np.mean([float(row["cdeltae_hf_overlap_ratio"]) for row in rows])),
            "cdeltae_edge_ratio": float(np.mean([float(row["cdeltae_edge_ratio"]) for row in rows])),
            "cdeltae_highlight_ratio": float(np.mean([float(row["cdeltae_highlight_ratio"]) for row in rows])),
            "cdeltae_label_risk_ratio": float(np.mean([float(row["cdeltae_label_risk_ratio"]) for row in rows])),
            "outside_ratio": float(np.mean([float(row["outside_ratio"]) for row in rows])),
        },
    }
    (args.out_dir / "corn_visual_cdeltae_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

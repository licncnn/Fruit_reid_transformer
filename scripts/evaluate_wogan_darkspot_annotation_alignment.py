from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Wogan color/darkspot maps against manual annotations.")
    parser.add_argument(
        "--annotation-summary",
        type=Path,
        default=Path("outputs/annotations/wogan_darkspot_stage50/annotation_summary.tsv"),
    )
    parser.add_argument("--image-root", type=Path, default=Path("data/wogan_merged_yolo_bbox_v1/images"))
    parser.add_argument("--mask-root", type=Path, default=Path("data/wogan_merged_yolo_bbox_v1/object_masks"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/wogan_stage51_annotation_alignment"))
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--max-visual-cases", type=int, default=62)
    parser.add_argument("--preset", choices=("fine", "fast", "full"), default="fast")
    return parser.parse_args()


@dataclass(frozen=True)
class Config:
    name: str
    variant: str
    kernel: int
    l_weight: float
    hf_mode: str
    edge_mode: str
    top_ratio: float
    min_area_ratio: float
    max_area_ratio: float
    closing_kernel: int

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "variant": self.variant,
            "kernel": self.kernel,
            "l_weight": self.l_weight,
            "hf_mode": self.hf_mode,
            "edge_mode": self.edge_mode,
            "top_ratio": self.top_ratio,
            "min_area_ratio": self.min_area_ratio,
            "max_area_ratio": self.max_area_ratio,
            "closing_kernel": self.closing_kernel,
        }


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def odd_kernel(kernel: int, height: int, width: int) -> int:
    limit = max(3, min(height, width) - 1)
    if limit % 2 == 0:
        limit -= 1
    kernel = max(3, min(int(kernel), limit))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def normalize_map(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    values = values.astype(np.float32)
    if valid is None:
        valid = np.ones(values.shape, dtype=bool)
    subset = values[valid]
    out = np.zeros(values.shape, dtype=np.float32)
    if subset.size <= 0:
        return out
    lo = float(subset.min())
    hi = float(subset.max())
    out[valid] = (values[valid] - lo) / max(hi - lo, 1e-6)
    return out


def percentile_inside(values: np.ndarray, inside: np.ndarray, percentile: float) -> float:
    subset = values[inside]
    if subset.size <= 0:
        subset = values.reshape(-1)
    return float(np.percentile(subset, percentile))


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    try:
        rel = image_path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{image_path.stem}.png"
    except ValueError:
        return mask_root / image_path.parent.name / f"{image_path.stem}.png"


def read_sam_mask(image_path: Path, size: tuple[int, int], image_root: Path, mask_root: Path) -> np.ndarray:
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if mask_path.exists():
        mask = Image.open(mask_path).convert("L").resize(size, Image.Resampling.NEAREST)
        return np.asarray(mask) > 127
    return np.ones((size[1], size[0]), dtype=bool)


def high_frequency_map(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[:, :, 0] / 255.0
    blur = cv2.GaussianBlur(lightness, (0, 0), sigmaX=1.4, sigmaY=1.4)
    lap = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
    return normalize_map(lap, mask) * mask.astype(np.float32)


def p4_blackhat_dark(rgb: np.ndarray, kernel_size: int, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.uint8)
    lightness = lab[:, :, 0]
    kernel = odd_kernel(kernel_size, lightness.shape[0], lightness.shape[1])
    closed = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8))
    blackhat = closed.astype(np.float32) - lightness.astype(np.float32)
    return normalize_map(blackhat, mask) * mask.astype(np.float32)


def non_hf_weight(hf: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return mask.astype(np.float32)
    low_p, high_p = {
        "weak": (85.0, 98.0),
        "mid": (70.0, 95.0),
        "strong": (50.0, 90.0),
    }[mode]
    low = percentile_inside(hf, mask, low_p)
    high = percentile_inside(hf, mask, high_p)
    ramp = np.clip((hf - low) / max(high - low, 1e-6), 0.0, 1.0)
    return (1.0 - ramp).astype(np.float32) * mask.astype(np.float32)


def edge_weight(mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return mask.astype(np.float32)
    start_px, full_px = {
        "soft8": (1.0, 8.0),
        "soft10": (2.0, 10.0),
        "soft14": (3.0, 14.0),
        "soft18": (4.0, 18.0),
        "soft24": (6.0, 24.0),
    }[mode]
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    span = max(full_px - start_px, 1e-6)
    out = np.clip((dist - start_px) / span, 0.0, 1.0).astype(np.float32)
    out[~mask] = 0.0
    return out


def highlight_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    thresh = percentile_inside(val, mask, 90.0)
    high = (val >= thresh) & (sat <= 0.35) & mask
    high = cv2.dilate(high.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return high & mask


def mask_aware_lab_base(lab: np.ndarray, mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = odd_kernel(kernel_size, lab.shape[0], lab.shape[1])
    mask_f = mask.astype(np.float32)
    denom = cv2.GaussianBlur(mask_f, (kernel, kernel), 0)
    base = np.zeros_like(lab, dtype=np.float32)
    for channel in range(3):
        numer = cv2.GaussianBlur(lab[:, :, channel] * mask_f, (kernel, kernel), 0)
        base[:, :, channel] = numer / np.maximum(denom, 1e-6)
        base[:, :, channel][denom <= 1e-6] = lab[:, :, channel][denom <= 1e-6]
    return base


def component_filtered_binary(
    values: np.ndarray,
    valid: np.ndarray,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    valid_count = int(valid.sum())
    if valid_count <= 0:
        return np.zeros(values.shape, dtype=bool), {
            "component_count": 0,
            "kept_component_count": 0,
            "active_area_ratio": 0.0,
        }
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    binary = (values >= threshold) & valid
    if closing_kernel > 1:
        kernel = odd_kernel(closing_kernel, values.shape[0], values.shape[1])
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8)) > 0
        binary &= valid
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    min_area = max(1, int(round(valid_count * min_area_ratio)))
    max_area = max(min_area, int(round(valid_count * max_area_ratio)))
    keep = np.zeros(values.shape, dtype=bool)
    kept = 0
    for label in range(1, label_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            keep |= labels == label
            kept += 1
    return keep, {
        "component_count": int(max(label_count - 1, 0)),
        "kept_component_count": int(kept),
        "active_area_ratio": float(keep.sum() / max(valid_count, 1)),
    }


def centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def evaluate_binary(pred: np.ndarray, human: np.ndarray, sam: np.ndarray, hf_high: np.ndarray, edge: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool)
    human = human.astype(bool)
    tp = int((pred & human).sum())
    pred_area = int(pred.sum())
    human_area = int(human.sum())
    union = int((pred | human).sum())
    recall = tp / max(human_area, 1)
    precision = tp / max(pred_area, 1)
    iou = tp / max(union, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    c_pred = centroid(pred)
    c_human = centroid(human)
    if c_pred is None or c_human is None:
        centroid_dist = 1.0
    else:
        diag = float(np.hypot(pred.shape[1], pred.shape[0]))
        centroid_dist = float(np.hypot(c_pred[0] - c_human[0], c_pred[1] - c_human[1]) / max(diag, 1e-6))
    active_area = pred_area / max(int(sam.sum()), 1)
    hf_overlap = float((pred & hf_high).sum() / max(pred_area, 1))
    edge_ratio = float((pred & edge).sum() / max(pred_area, 1))
    outside_ratio = float((pred & (~sam)).sum() / max(pred_area, 1))
    return {
        "recall": recall,
        "precision": precision,
        "iou": iou,
        "f1": f1,
        "centroid_dist": centroid_dist,
        "active_area_ratio": active_area,
        "hf_overlap_ratio": hf_overlap,
        "edge_ratio": edge_ratio,
        "outside_ratio": outside_ratio,
    }


def score_summary(row: dict[str, float]) -> float:
    area = row["active_area_ratio_mean"]
    if area < 0.001:
        area_penalty = min(0.20, (0.001 - area) * 100.0)
    elif area > 0.08:
        area_penalty = min(0.20, (area - 0.08) * 3.0)
    else:
        area_penalty = 0.0
    edge_penalty = max(0.0, row["edge_ratio_mean"] - 0.50) * 0.08
    hf_penalty = max(0.0, row["hf_overlap_ratio_mean"] - 0.45) * 0.08
    return (
        0.30 * row["f1_mean"]
        + 0.25 * row["iou_mean"]
        + 0.25 * row["recall_mean"]
        + 0.15 * row["precision_mean"]
        + 0.05 * (1.0 - row["centroid_dist_mean"])
        - area_penalty
        - edge_penalty
        - hf_penalty
    )


def heat_image(values: np.ndarray, size: int) -> Image.Image:
    norm = normalize_map(values)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)


def overlay_mask(
    image: Image.Image,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 40, 40),
    alpha: float = 0.46,
) -> Image.Image:
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    mask = cv2.resize(mask.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST) > 0
    color_arr = np.asarray(color, dtype=np.float32)
    base[mask] = base[mask] * (1.0 - alpha) + color_arr * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def overlay_two_masks(image: Image.Image, human: np.ndarray, pred: np.ndarray) -> Image.Image:
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    human = cv2.resize(human.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST) > 0
    pred = cv2.resize(pred.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST) > 0
    only_human = human & (~pred)
    only_pred = pred & (~human)
    both = human & pred
    base[only_human] = base[only_human] * 0.50 + np.asarray((40, 180, 255), dtype=np.float32) * 0.50
    base[only_pred] = base[only_pred] * 0.50 + np.asarray((255, 40, 40), dtype=np.float32) * 0.50
    base[both] = base[both] * 0.35 + np.asarray((70, 230, 80), dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def fit_cell(image: Image.Image, size: int) -> Image.Image:
    out = Image.new("RGB", (size, size), (245, 245, 245))
    tmp = image.convert("RGB")
    tmp.thumbnail((size, size), Image.Resampling.LANCZOS)
    out.paste(tmp, ((size - tmp.width) // 2, (size - tmp.height) // 2))
    return out


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: tuple[int, int, int]) -> None:
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, text, fill=fill, font=font)


def draw_board(path: Path, cases: list[dict[str, object]], configs: list[Config], cell: int = 144) -> None:
    display_labels = {
        "HF_top10": "HF top10",
        "P4_blackhat_k31_top10": "P4 blackhat",
    }
    columns = ["Original", "Human", "HF"] + [display_labels.get(cfg.name, cfg.name) for cfg in configs] + ["Human vs best"]
    header_h = 58
    row_h = cell + 28
    width = cell * len(columns)
    height = header_h + row_h * len(cases)
    board = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(board)
    for col, label in enumerate(columns):
        label = label.replace("_", " ")
        chunks = []
        current = ""
        for part in label.split():
            candidate = part if not current else f"{current} {part}"
            if len(candidate) > 16:
                chunks.append(current)
                current = part
            else:
                current = candidate
        if current:
            chunks.append(current)
        for line_idx, chunk in enumerate(chunks[:3]):
            draw_text(draw, (col * cell + 6, 8 + line_idx * 15), chunk, (20, 20, 20))
    for row_idx, case in enumerate(cases):
        y = header_h + row_idx * row_h
        image = case["image"]
        human = case["human"]
        hf = case["hf"]
        pred_by_name = case["pred_by_name"]
        cells: list[Image.Image] = [
            fit_cell(image, cell),
            fit_cell(overlay_mask(image, human, color=(40, 180, 255), alpha=0.55), cell),
            fit_cell(heat_image(hf, cell), cell),
        ]
        for cfg in configs:
            cells.append(fit_cell(overlay_mask(image, pred_by_name[cfg.name], color=(255, 40, 40), alpha=0.48), cell))
        cells.append(fit_cell(overlay_two_masks(image, human, pred_by_name[configs[0].name]), cell))
        for col, im in enumerate(cells):
            board.paste(im, (col * cell, y))
        caption = f"{case['pid']}  recall={case['best_metrics']['recall']:.3f}  precision={case['best_metrics']['precision']:.3f}  IoU={case['best_metrics']['iou']:.3f}"
        draw_text(draw, (6, y + cell + 6), caption, (60, 60, 60))
    path.parent.mkdir(parents=True, exist_ok=True)
    board.save(path, quality=92)


def localize_annotation_image_path(raw_path: str, image_root: Path) -> Path:
    raw = raw_path.replace("\\", "/")
    marker = "data/wogan_merged_yolo_bbox_v1/images/"
    if marker in raw:
        return image_root / raw.split(marker, 1)[1]
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    return candidate


def localize_annotation_mask_path(raw_path: str, summary_path: Path) -> Path:
    if raw_path in ("", "."):
        return Path(raw_path)
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    raw = raw_path.replace("\\", "/")
    if "/masks/" in raw:
        rel = raw.rsplit("/masks/", 1)[1]
        return summary_path.parent / "masks" / rel
    return summary_path.parent / "masks" / raw.rsplit("/", 1)[-1]


def load_annotation_records(summary_path: Path, image_root: Path) -> list[dict[str, str]]:
    rows = read_tsv(summary_path)
    out = []
    for row in rows:
        if row.get("effective_status") != "annotated":
            continue
        image_path = localize_annotation_image_path(row["image_path"], image_root)
        mask_path = localize_annotation_mask_path(row["mask_path"], summary_path)
        if image_path.exists() and mask_path.exists():
            row = dict(row)
            row["image_path"] = str(image_path)
            row["mask_path"] = str(mask_path)
            out.append(row)
    return out


def build_configs(preset: str) -> list[Config]:
    configs: list[Config] = []
    if preset == "full":
        kernels = [21, 23, 25, 27, 29, 31, 33, 35]
        top_ratios = [0.03, 0.05, 0.08, 0.10, 0.15]
        min_areas = [0.0005, 0.001, 0.002, 0.005]
        edge_modes = ["none", "soft10", "soft14", "soft18", "soft24"]
        hf_modes = ["none", "weak", "mid", "strong"]
        l_weight_by_variant = {
            "color": [0.15, 0.30, 0.50],
            "color_dark_gate": [0.15, 0.30, 0.50],
            "darkL_nonHF": [0.0],
            "darkL": [0.0],
            "ab_nonHF": [0.0],
        }
        variants = ("color", "color_dark_gate", "darkL_nonHF", "darkL", "ab_nonHF")
    elif preset == "fine":
        kernels = [23, 25, 29, 33]
        top_ratios = [0.005, 0.01, 0.02, 0.03, 0.05]
        min_areas = [0.0001, 0.00025, 0.0005]
        edge_modes = ["none", "soft8", "soft10", "soft14"]
        hf_modes = ["weak", "mid"]
        l_weight_by_variant = {
            "color_dark_gate": [0.20, 0.30, 0.50],
            "darkL_nonHF": [0.0],
            "darkL": [0.0],
        }
        variants = ("color_dark_gate", "darkL_nonHF", "darkL")
    else:
        kernels = [25, 29, 31, 33]
        top_ratios = [0.05, 0.08, 0.10, 0.15]
        min_areas = [0.0005, 0.001, 0.002]
        edge_modes = ["none", "soft10", "soft14"]
        hf_modes = ["weak", "mid"]
        l_weight_by_variant = {
            "color": [0.30, 0.50],
            "color_dark_gate": [0.30, 0.50],
            "darkL_nonHF": [0.0],
            "darkL": [0.0],
            "ab_nonHF": [0.0],
        }
        variants = ("color", "color_dark_gate", "darkL_nonHF", "darkL", "ab_nonHF")
    max_area = 0.20
    closing_kernel = 7
    for variant in variants:
        l_weights = l_weight_by_variant[variant]
        for kernel in kernels:
            for l_weight in l_weights:
                for hf_mode in hf_modes:
                    if variant == "darkL":
                        hf_candidates = ["none"]
                    elif variant == "ab_nonHF" and hf_mode == "none":
                        continue
                    else:
                        hf_candidates = [hf_mode]
                    for use_hf in hf_candidates:
                        for edge_mode in edge_modes:
                            for top_ratio in top_ratios:
                                for min_area in min_areas:
                                    name = (
                                        f"{variant}_k{kernel}_lw{l_weight:g}_{use_hf}_"
                                        f"{edge_mode}_top{top_ratio:g}_min{min_area:g}"
                                    )
                                    configs.append(
                                        Config(
                                            name=name,
                                            variant=variant,
                                            kernel=kernel,
                                            l_weight=l_weight,
                                            hf_mode=use_hf,
                                            edge_mode=edge_mode,
                                            top_ratio=top_ratio,
                                            min_area_ratio=min_area,
                                            max_area_ratio=max_area,
                                            closing_kernel=closing_kernel,
                                        )
                                    )
    configs.append(Config("HF_top10", "HF", 0, 0.0, "none", "none", 0.10, 0.0005, 0.50, 3))
    configs.append(Config("P4_blackhat_k31_top10", "P4", 31, 0.0, "none", "none", 0.10, 0.0005, 0.50, 5))
    unique: dict[str, Config] = {}
    for config in configs:
        unique.setdefault(config.name, config)
    return list(unique.values())


def compute_base_maps(rgb: np.ndarray, sam: np.ndarray, kernels: list[int]) -> dict[str, object]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l = lab[:, :, 0] / 255.0
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0
    hf = high_frequency_map(rgb, sam)
    highlight = highlight_mask(rgb, sam)
    valid = sam & (~highlight)
    hf_high = hf >= percentile_inside(hf, sam, 90.0)
    dist = cv2.distanceTransform(sam.astype(np.uint8), cv2.DIST_L2, 5)
    edge = sam & (dist <= 18.0)
    out: dict[str, object] = {
        "hf": hf,
        "highlight": highlight,
        "valid": valid,
        "hf_high": hf_high,
        "edge": edge,
        "nonhf": {mode: non_hf_weight(hf, sam, mode) for mode in ("none", "weak", "mid", "strong")},
        "edge_weight": {mode: edge_weight(sam, mode) for mode in ("none", "soft8", "soft10", "soft14", "soft18", "soft24")},
        "kernels": {},
        "p4_k31": p4_blackhat_dark(rgb, 31, sam),
    }
    kernel_payload: dict[int, dict[str, np.ndarray]] = {}
    for kernel in kernels:
        base = mask_aware_lab_base(lab, sam, kernel)
        l_base = base[:, :, 0] / 255.0
        a_base = base[:, :, 1] / 255.0
        b_base = base[:, :, 2] / 255.0
        ab = normalize_map(np.sqrt(np.square(a - a_base) + np.square(b - b_base)), sam) * sam.astype(np.float32)
        light_abs = normalize_map(np.abs(l - l_base), sam) * sam.astype(np.float32)
        dark = normalize_map(np.maximum(l_base - l, 0.0), sam) * sam.astype(np.float32)
        kernel_payload[kernel] = {"ab": ab, "light_abs": light_abs, "dark": dark}
    out["kernels"] = kernel_payload
    return out


def raw_values_for_config(cfg: Config, base: dict[str, object], sam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if cfg.variant == "HF":
        return base["hf"], sam
    if cfg.variant == "P4":
        return base["p4_k31"], sam
    valid = base["valid"]
    payload = base["kernels"][cfg.kernel]
    ab = payload["ab"]
    light_abs = payload["light_abs"]
    dark = payload["dark"]
    nonhf = base["nonhf"][cfg.hf_mode]
    edge_w = base["edge_weight"][cfg.edge_mode]
    if cfg.variant == "color":
        color = normalize_map(ab + cfg.l_weight * light_abs, sam) * sam.astype(np.float32)
        values = color * nonhf * edge_w
    elif cfg.variant == "color_dark_gate":
        color = normalize_map(ab + cfg.l_weight * light_abs, sam) * sam.astype(np.float32)
        gate = np.sqrt(np.maximum(color, 0.0) * np.maximum(dark, 0.0))
        values = gate * nonhf * edge_w
    elif cfg.variant == "darkL_nonHF":
        values = dark * nonhf * edge_w
    elif cfg.variant == "darkL":
        values = dark * edge_w
    elif cfg.variant == "ab_nonHF":
        values = ab * nonhf * edge_w
    else:
        raise ValueError(f"Unknown variant: {cfg.variant}")
    values = normalize_map(values * valid.astype(np.float32), valid) * valid.astype(np.float32)
    return values, valid


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    metrics = [
        "recall",
        "precision",
        "iou",
        "f1",
        "centroid_dist",
        "active_area_ratio",
        "hf_overlap_ratio",
        "edge_ratio",
        "outside_ratio",
    ]
    out: dict[str, float] = {}
    for metric in metrics:
        values = np.asarray([row[metric] for row in rows], dtype=np.float32)
        out[f"{metric}_mean"] = float(values.mean()) if values.size else 0.0
        out[f"{metric}_median"] = float(np.median(values)) if values.size else 0.0
    out["n"] = float(len(rows))
    return out


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_annotation_records(args.annotation_summary, args.image_root)
    configs = build_configs(args.preset)
    kernels = sorted({cfg.kernel for cfg in configs if cfg.kernel > 0})

    per_config_metrics: dict[str, list[dict[str, float]]] = {cfg.name: [] for cfg in configs}
    per_image_rows: list[dict[str, object]] = []
    visual_cache: list[dict[str, object]] = []

    for index, row in enumerate(records, start=1):
        image_path = Path(row["image_path"])
        human_path = Path(row["mask_path"])
        image = Image.open(image_path).convert("RGB").resize((args.resize, args.resize), Image.Resampling.BILINEAR)
        human = Image.open(human_path).convert("L").resize((args.resize, args.resize), Image.Resampling.NEAREST)
        human_mask = np.asarray(human) > 127
        rgb = np.asarray(image)
        sam = read_sam_mask(image_path, image.size, args.image_root, args.mask_root)
        base = compute_base_maps(rgb, sam, kernels)

        image_best = {"score": -1e9, "config": "", "metrics": None}
        pred_by_name_for_visual: dict[str, np.ndarray] = {}
        metrics_by_name: dict[str, dict[str, float]] = {}

        for cfg in configs:
            values, valid = raw_values_for_config(cfg, base, sam)
            pred, component_stats = component_filtered_binary(
                values,
                valid,
                cfg.top_ratio,
                cfg.min_area_ratio,
                cfg.max_area_ratio,
                cfg.closing_kernel,
            )
            metrics = evaluate_binary(pred, human_mask, sam, base["hf_high"], base["edge"])
            metrics["component_count"] = float(component_stats["component_count"])
            metrics["kept_component_count"] = float(component_stats["kept_component_count"])
            metrics["component_active_area_ratio"] = float(component_stats["active_area_ratio"])
            per_config_metrics[cfg.name].append(metrics)
            metrics_by_name[cfg.name] = metrics
            if cfg.variant in {"HF", "P4"}:
                pred_by_name_for_visual[cfg.name] = pred

        # Pick image-local best using F1, then IoU. This is only for visual sorting.
        for cfg in configs:
            m = metrics_by_name[cfg.name]
            image_score = 0.55 * m["f1"] + 0.30 * m["iou"] + 0.15 * m["recall"]
            if image_score > float(image_best["score"]):
                image_best = {"score": image_score, "config": cfg.name, "metrics": m}
        per_image_rows.append(
            {
                "pid": row["pid"],
                "image_path": str(image_path),
                "human_mask_area_ratio": row["mask_area_ratio"],
                "best_image_config": image_best["config"],
                "best_image_score": f"{float(image_best['score']):.6f}",
                **{f"best_{k}": f"{v:.6f}" for k, v in image_best["metrics"].items()},
            }
        )

        visual_cache.append(
            {
                "pid": row["pid"],
                "image_path": str(image_path),
                "image": image,
                "human": human_mask,
                "hf": base["hf"],
                "sam": sam,
                "base": base,
                "metrics_by_name": metrics_by_name,
                "best_image_score": float(image_best["score"]),
            }
        )
        print(f"[{index}/{len(records)}] {row['pid']} {image_path.name}")

    summary_rows: list[dict[str, object]] = []
    cfg_by_name = {cfg.name: cfg for cfg in configs}
    for cfg in configs:
        agg = aggregate(per_config_metrics[cfg.name])
        summary_float = {key: float(value) for key, value in agg.items()}
        score = score_summary(summary_float)
        summary_rows.append(
            {
                **cfg.as_dict(),
                "score": f"{score:.6f}",
                **{key: f"{value:.6f}" for key, value in summary_float.items()},
            }
        )
    summary_rows.sort(key=lambda r: float(r["score"]), reverse=True)

    # Select a balanced best and a high-recall proposal-style candidate.
    balanced_best = summary_rows[0]
    proposal_candidates = [
        row
        for row in summary_rows
        if float(row["precision_mean"]) >= 0.05 and 0.002 <= float(row["active_area_ratio_mean"]) <= 0.08
    ]
    proposal_best = max(proposal_candidates or summary_rows, key=lambda r: (float(r["recall_mean"]), float(r["f1_mean"])))
    top_rows = summary_rows[:80]

    selected_names: list[str] = []
    for name in (
        str(balanced_best["name"]),
        str(proposal_best["name"]),
        "HF_top10",
        "P4_blackhat_k31_top10",
    ):
        if name not in selected_names:
            selected_names.append(name)
    selected_configs = [cfg_by_name[name] for name in selected_names]

    visual_cases: list[dict[str, object]] = []
    for case in visual_cache:
        pred_by_name = {}
        best_metrics = None
        for cfg in selected_configs:
            values, valid = raw_values_for_config(cfg, case["base"], case["sam"])
            pred, _ = component_filtered_binary(
                values,
                valid,
                cfg.top_ratio,
                cfg.min_area_ratio,
                cfg.max_area_ratio,
                cfg.closing_kernel,
            )
            pred_by_name[cfg.name] = pred
            if cfg.name == selected_configs[0].name:
                best_metrics = evaluate_binary(pred, case["human"], case["sam"], case["base"]["hf_high"], case["base"]["edge"])
        visual_cases.append({**case, "pred_by_name": pred_by_name, "best_metrics": best_metrics})

    visual_cases.sort(key=lambda c: c["best_metrics"]["f1"], reverse=True)
    draw_board(out_dir / "wogan_stage51_best_alignment_board.jpg", visual_cases[: args.max_visual_cases], selected_configs)
    wogan31_cases = [case for case in visual_cases if str(case["pid"]) == "wogan_31"]
    if wogan31_cases:
        draw_board(out_dir / "wogan31_stage51_best_alignment_board.jpg", wogan31_cases, selected_configs)

    # Save per-image metrics for selected configs.
    selected_metric_rows: list[dict[str, object]] = []
    for case in visual_cases:
        for cfg in selected_configs:
            m = case["metrics_by_name"][cfg.name]
            selected_metric_rows.append(
                {
                    "pid": case["pid"],
                    "image_path": case["image_path"],
                    "config": cfg.name,
                    **{key: f"{value:.6f}" for key, value in m.items()},
                }
            )

    write_tsv(out_dir / "wogan_stage51_grid_summary.tsv", summary_rows)
    write_tsv(out_dir / "wogan_stage51_top80_grid_summary.tsv", top_rows)
    write_tsv(out_dir / "wogan_stage51_per_image_best.tsv", per_image_rows)
    write_tsv(out_dir / "wogan_stage51_selected_config_per_image_metrics.tsv", selected_metric_rows)
    report = {
        "annotation_summary": str(args.annotation_summary),
        "image_root": str(args.image_root),
        "mask_root": str(args.mask_root),
        "annotated_images": len(records),
        "searched_configs": len(configs),
        "balanced_best": balanced_best,
        "proposal_best": proposal_best,
        "selected_configs": selected_names,
        "outputs": {
            "grid_summary": str(out_dir / "wogan_stage51_grid_summary.tsv"),
            "top80_grid_summary": str(out_dir / "wogan_stage51_top80_grid_summary.tsv"),
            "per_image_best": str(out_dir / "wogan_stage51_per_image_best.tsv"),
            "selected_per_image": str(out_dir / "wogan_stage51_selected_config_per_image_metrics.tsv"),
            "alignment_board": str(out_dir / "wogan_stage51_best_alignment_board.jpg"),
            "wogan31_board": str(out_dir / "wogan31_stage51_best_alignment_board.jpg"),
        },
    }
    (out_dir / "wogan_stage51_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage49 diagnostics for Wogan C4-k25/k31 color-anomaly candidates.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--remote-root", default="/root/Fruit_reid_transformer")
    parser.add_argument("--force-pids", default="wogan_31")
    parser.add_argument("--max-force-cases", type=int, default=12)
    parser.add_argument("--sample-per-group", type=int, default=30)
    parser.add_argument("--random-cases", type=int, default=50)
    parser.add_argument("--pairs-per-id", type=int, default=3)
    parser.add_argument("--negatives-per-id", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=144)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--scale-kernels", default="23,25,27,29,31,33,35")
    parser.add_argument("--candidate-kernels", default="25,31")
    parser.add_argument("--blackhat-kernel", type=int, default=31)
    parser.add_argument("--l-weight", type=float, default=0.30)
    parser.add_argument("--edge-start-px", type=float, default=4.0)
    parser.add_argument("--edge-full-px", type=float, default=18.0)
    parser.add_argument("--top-ratio", type=float, default=0.10)
    parser.add_argument("--min-component-area-ratio", type=float, default=0.002)
    parser.add_argument("--max-component-area-ratio", type=float, default=0.20)
    parser.add_argument("--closing-kernel", type=int, default=7)
    parser.add_argument("--highlight-percentile", type=float, default=90.0)
    parser.add_argument("--highlight-s-threshold", type=float, default=0.35)
    parser.add_argument("--hf-low-percentile", type=float, default=70.0)
    parser.add_argument("--hf-high-percentile", type=float, default=95.0)
    parser.add_argument("--stem-box-size", type=int, default=54)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path: str | Path, repo_root: Path, remote_root: str = "/root/Fruit_reid_transformer") -> Path:
    raw = str(path).replace("\\", "/")
    if raw.startswith(remote_root):
        return repo_root / raw[len(remote_root) :].lstrip("/\\")
    marker = "/Fruit_reid_transformer/"
    if marker in raw:
        return repo_root / raw.split(marker, 1)[1]
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        return repo_root / candidate
    return candidate


def load_eval_payload(manifest: Path, split: str, repo_root: Path, remote_root: str) -> dict[str, list[dict[str, str]]]:
    payload = json.loads(resolve_path(manifest, repo_root, remote_root).read_text(encoding="utf-8"))
    eval_payload = payload["eval"]
    if isinstance(eval_payload, dict) and split in eval_payload:
        eval_payload = eval_payload[split]
    out = {"query": [], "gallery": []}
    for section in ("query", "gallery"):
        seen = set()
        for item in eval_payload.get(section, []):
            path = resolve_path(item["path"], repo_root, remote_root)
            if not path.exists() or str(path) in seen:
                continue
            seen.add(str(path))
            out[section].append({"pid": str(item["pid"]), "path": str(path), "section": section})
    return out


def dedupe_records(eval_payload: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen = set()
    for section in ("query", "gallery"):
        for item in eval_payload[section]:
            if item["path"] in seen:
                continue
            seen.add(item["path"])
            out.append(item)
    return out


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    try:
        rel = image_path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{image_path.stem}.png"
    except ValueError:
        return mask_root / image_path.parent.name / f"{image_path.stem}.png"


def read_mask(image_path: Path, image_size: tuple[int, int], image_root: Path, mask_root: Path) -> np.ndarray:
    path = mask_path_for(image_path, image_root, mask_root)
    if path.exists():
        mask = Image.open(path).convert("L").resize(image_size, Image.Resampling.NEAREST)
        return np.asarray(mask) > 127
    return np.ones((image_size[1], image_size[0]), dtype=bool)


def parse_ints(raw: str) -> list[int]:
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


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


def highlight_mask(rgb: np.ndarray, mask: np.ndarray, percentile: float, s_threshold: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    thresh = percentile_inside(val, mask, percentile)
    high = (val >= thresh) & (sat <= float(s_threshold)) & mask
    high = cv2.dilate(high.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return high & mask


def non_hf_weight(hf: np.ndarray, mask: np.ndarray, low_p: float, high_p: float) -> np.ndarray:
    low = percentile_inside(hf, mask, low_p)
    high = percentile_inside(hf, mask, high_p)
    ramp = np.clip((hf - low) / max(high - low, 1e-6), 0.0, 1.0)
    return (1.0 - ramp).astype(np.float32) * mask.astype(np.float32)


def edge_relaxation_weight(mask: np.ndarray, edge_start_px: float, edge_full_px: float) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    span = max(float(edge_full_px) - float(edge_start_px), 1e-6)
    inside_weight = np.clip((dist - float(edge_start_px)) / span, 0.0, 1.0)
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = inside_weight[mask]
    return out


def region_masks(mask: np.ndarray, edge_full_px: float) -> dict[str, np.ndarray]:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    edge = mask & (dist <= float(edge_full_px))
    inner = mask & (~edge)
    return {"edge": edge, "inner": inner, "outside": ~mask}


def component_filtered_map(
    values: np.ndarray,
    valid: np.ndarray,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    out = np.zeros(values.shape, dtype=np.float32)
    valid_count = int(valid.sum())
    if valid_count <= 0:
        return out, {"component_count": 0, "kept_component_count": 0, "kept_area_ratio": 0.0, "mean_kept_area_ratio": 0.0}
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    binary = (values >= threshold) & valid
    if closing_kernel > 1:
        kernel = odd_kernel(closing_kernel, values.shape[0], values.shape[1])
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8)) > 0
        binary &= valid
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    min_area = max(1, int(round(valid_count * float(min_area_ratio))))
    max_area = max(min_area, int(round(valid_count * float(max_area_ratio))))
    kept_areas = []
    keep = np.zeros(values.shape, dtype=bool)
    for label in range(1, label_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            keep |= labels == label
            kept_areas.append(area)
    out[keep] = values[keep]
    out = normalize_map(out, keep) * keep.astype(np.float32) if keep.any() else out
    return out, {
        "component_count": int(max(label_count - 1, 0)),
        "kept_component_count": int(len(kept_areas)),
        "kept_area_ratio": float(sum(kept_areas) / max(valid_count, 1)),
        "mean_kept_area_ratio": float(np.mean(kept_areas) / max(valid_count, 1)) if kept_areas else 0.0,
    }


def lab_c4_map(
    rgb: np.ndarray,
    mask: np.ndarray,
    hf: np.ndarray,
    highlight: np.ndarray,
    blur_kernel: int,
    l_weight: float,
    edge_start_px: float,
    edge_full_px: float,
    hf_low_percentile: float,
    hf_high_percentile: float,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    kernel = odd_kernel(blur_kernel, height, width)
    mask_f = mask.astype(np.float32)
    denom = cv2.GaussianBlur(mask_f, (kernel, kernel), 0)
    base = np.zeros_like(lab, dtype=np.float32)
    for channel in range(3):
        numer = cv2.GaussianBlur(lab[:, :, channel] * mask_f, (kernel, kernel), 0)
        base[:, :, channel] = numer / np.maximum(denom, 1e-6)
        base[:, :, channel][denom <= 1e-6] = lab[:, :, channel][denom <= 1e-6]

    l = lab[:, :, 0] / 255.0
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0
    l_base = base[:, :, 0] / 255.0
    a_base = base[:, :, 1] / 255.0
    b_base = base[:, :, 2] / 255.0
    ab = np.sqrt(np.square(a - a_base) + np.square(b - b_base))
    l_abs = np.abs(l - l_base)
    c1 = normalize_map(ab, mask) * mask.astype(np.float32)
    c2 = normalize_map(c1 + float(l_weight) * normalize_map(l_abs, mask), mask) * mask.astype(np.float32)
    c3 = (
        c2
        * non_hf_weight(hf, mask, hf_low_percentile, hf_high_percentile)
        * edge_relaxation_weight(mask, edge_start_px, edge_full_px)
        * (~highlight).astype(np.float32)
    )
    c3 = normalize_map(c3, mask & (~highlight)) * (mask & (~highlight)).astype(np.float32)
    return component_filtered_map(c3, mask & (~highlight), top_ratio, min_area_ratio, max_area_ratio, closing_kernel)


def mass_ratio(values: np.ndarray, mask: np.ndarray) -> float:
    total = float(values.sum()) + 1e-8
    return float(values[mask].sum() / total)


def binary_mask(values: np.ndarray, valid: np.ndarray, top_ratio: float) -> np.ndarray:
    if not valid.any():
        return np.zeros(values.shape, dtype=bool)
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    return (values >= threshold) & valid


def binary_overlap(values: np.ndarray, reference: np.ndarray, valid: np.ndarray, top_ratio: float) -> tuple[float, float]:
    v_bin = binary_mask(values, valid, top_ratio)
    r_bin = binary_mask(reference, valid, top_ratio)
    if not v_bin.any():
        return 0.0, 1.0
    overlap = float((v_bin & r_bin).sum() / max(int(v_bin.sum()), 1))
    return overlap, 1.0 - overlap


def low_hf_ratio(values: np.ndarray, hf: np.ndarray, mask: np.ndarray, low_percentile: float) -> float:
    thresh = percentile_inside(hf, mask, low_percentile)
    return mass_ratio(values, mask & (hf <= thresh))


def hf_on_c4_ratio(values: np.ndarray, hf: np.ndarray) -> float:
    selected = values > 0
    total = float(hf.sum()) + 1e-8
    return float(hf[selected].sum() / total)


def detect_stem_center(rgb: np.ndarray, mask: np.ndarray, search_top_frac: float = 0.58, min_mask_area: int = 100) -> tuple[int, int, float]:
    height, width = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < min_mask_area:
        return width // 2, height // 3, 0.0
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    y_cut = y_min + int((y_max - y_min + 1) * max(0.20, min(0.95, float(search_top_frac))))
    valid = mask.copy()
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


def square_mask(shape: tuple[int, int], center: tuple[int, int], size: int) -> np.ndarray:
    height, width = shape
    half = max(1, int(size) // 2)
    cx, cy = center
    left, right = max(0, cx - half), min(width, cx + half)
    top, bottom = max(0, cy - half), min(height, cy + half)
    out = np.zeros(shape, dtype=bool)
    out[top:bottom, left:right] = True
    return out


def feature_from_map(values: np.ndarray, grid: int = 16) -> np.ndarray:
    small = cv2.resize(values.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    vec = small.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def histogram_feature(values: np.ndarray, mask: np.ndarray, bins: int = 8) -> np.ndarray:
    subset = values[mask].astype(np.float32)
    hist, _ = np.histogram(subset, bins=bins, range=(0.0, 1.0), density=False)
    hist = hist.astype(np.float32)
    hist = hist / max(float(hist.sum()), 1e-8)
    return hist


def map_feature(values: np.ndarray, mask: np.ndarray, grid: int = 16) -> np.ndarray:
    feat = np.concatenate([feature_from_map(values, grid), histogram_feature(values, mask)], axis=0)
    norm = float(np.linalg.norm(feat))
    return feat / max(norm, 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def compute_ap_inp(matches: np.ndarray) -> tuple[float, float]:
    positives = int(matches.sum())
    if positives <= 0:
        return 0.0, 0.0
    hit_positions = np.flatnonzero(matches) + 1
    precisions = np.arange(1, positives + 1, dtype=np.float32) / hit_positions.astype(np.float32)
    ap = float(precisions.mean())
    inp = float(positives / int(hit_positions[-1]))
    return ap, inp


def evaluate_retrieval(
    records: dict[str, list[dict[str, str]]],
    computed_by_path: dict[str, dict[str, object]],
    feature_name: str,
    fusion_name: str | None = None,
    fusion_alpha: float = 0.5,
) -> dict[str, object]:
    aps, inps, rank1s = [], [], []
    query_count = 0
    gallery_count = len(records["gallery"])
    for query in records["query"]:
        q_row = computed_by_path.get(query["path"])
        if q_row is None:
            continue
        sims = []
        labels = []
        paths = []
        q_feat = q_row[f"{feature_name}_map_feature"]
        q_fusion = q_row[f"{fusion_name}_map_feature"] if fusion_name else None
        for gallery in records["gallery"]:
            if gallery["path"] == query["path"]:
                continue
            g_row = computed_by_path.get(gallery["path"])
            if g_row is None:
                continue
            sim = cosine(q_feat, g_row[f"{feature_name}_map_feature"])
            if fusion_name:
                sim2 = cosine(q_fusion, g_row[f"{fusion_name}_map_feature"])
                sim = (1.0 - fusion_alpha) * sim + fusion_alpha * sim2
            sims.append(sim)
            labels.append(gallery["pid"] == query["pid"])
            paths.append(gallery["path"])
        if not sims:
            continue
        order = np.argsort(-np.asarray(sims, dtype=np.float32))
        matches = np.asarray(labels, dtype=bool)[order]
        ap, inp = compute_ap_inp(matches)
        aps.append(ap)
        inps.append(inp)
        rank1s.append(float(matches[0]))
        query_count += 1
    return {
        "method": f"{feature_name}+{fusion_alpha:.2f}{fusion_name}" if fusion_name else feature_name,
        "query_count": query_count,
        "gallery_count": gallery_count,
        "mAP": f"{100.0 * float(np.mean(aps)):.4f}" if aps else "",
        "Rank1": f"{100.0 * float(np.mean(rank1s)):.4f}" if rank1s else "",
        "mINP": f"{100.0 * float(np.mean(inps)):.4f}" if inps else "",
    }


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.46) -> Image.Image:
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 40, 40), alpha: float = 0.48) -> Image.Image:
    out = rgb.astype(np.float32).copy()
    color_arr = np.asarray(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + color_arr * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def fit_cell(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def compute_record(
    item: dict[str, str],
    image_root: Path,
    mask_root: Path,
    resize: int,
    scale_kernels: list[int],
    blackhat_kernel: int,
    l_weight: float,
    edge_start_px: float,
    edge_full_px: float,
    top_ratio: float,
    min_component_area_ratio: float,
    max_component_area_ratio: float,
    closing_kernel: int,
    highlight_percentile: float,
    highlight_s_threshold: float,
    hf_low_percentile: float,
    hf_high_percentile: float,
    stem_box_size: int,
) -> dict[str, object]:
    path = Path(item["path"])
    image = Image.open(path).convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    mask = read_mask(path, image.size, image_root, mask_root)
    highlight = highlight_mask(rgb, mask, highlight_percentile, highlight_s_threshold)
    regions = region_masks(mask, edge_full_px)
    hf = high_frequency_map(rgb, mask)
    p4 = p4_blackhat_dark(rgb, blackhat_kernel, mask)
    stem_x, stem_y, stem_score = detect_stem_center(rgb, mask)
    stem = square_mask(mask.shape, (stem_x, stem_y), stem_box_size) & mask
    maps: dict[str, np.ndarray] = {
        "HF_laplacian": hf,
        "C0_P4_k31": p4,
    }
    stats_by_map: dict[str, dict[str, float | int]] = {}
    for kernel in scale_kernels:
        c4, stats = lab_c4_map(
            rgb,
            mask,
            hf,
            highlight,
            kernel,
            l_weight,
            edge_start_px,
            edge_full_px,
            hf_low_percentile,
            hf_high_percentile,
            top_ratio,
            min_component_area_ratio,
            max_component_area_ratio,
            closing_kernel,
        )
        name = f"C4_k{kernel}"
        maps[name] = c4
        stats_by_map[name] = stats

    row: dict[str, object] = {
        **item,
        "rgb": rgb,
        "mask": mask,
        "highlight": highlight,
        "edge_mask": regions["edge"],
        "stem_mask": stem,
        "stem_score": stem_score,
        "maps": maps,
        "sam_area": int(mask.sum()),
        "highlight_area_ratio": float(highlight.sum() / max(int(mask.sum()), 1)),
        "HF_laplacian_energy_mean": float(hf[mask].mean()) if mask.any() else 0.0,
    }
    for name, values in maps.items():
        active = (values > 0) & mask
        row[f"{name}_map_feature"] = map_feature(values, mask)
        row[f"{name}_pair_feature"] = feature_from_map(values)
        row[f"{name}_energy_mean"] = float(values[mask].mean()) if mask.any() else 0.0
        row[f"{name}_active_area_ratio"] = float(active.sum() / max(int(mask.sum()), 1))
        row[f"{name}_highlight_ratio"] = mass_ratio(values, highlight)
        row[f"{name}_edge_ratio"] = mass_ratio(values, regions["edge"])
        row[f"{name}_outside_ratio"] = mass_ratio(values, ~mask)
        row[f"{name}_stem_ratio"] = mass_ratio(values, stem)
        row[f"{name}_low_hf_ratio"] = low_hf_ratio(values, hf, mask, hf_low_percentile)
        row[f"{name}_hf_on_map_ratio"] = hf_on_c4_ratio(values, hf)
        overlap, comp = binary_overlap(values, hf, mask, top_ratio)
        row[f"{name}_hf_overlap"] = overlap
        row[f"{name}_hf_complementarity"] = comp
        stats = stats_by_map.get(name, {})
        row[f"{name}_component_count"] = int(stats.get("component_count", 0))
        row[f"{name}_kept_component_count"] = int(stats.get("kept_component_count", 0))
        row[f"{name}_kept_area_ratio"] = float(stats.get("kept_area_ratio", row[f"{name}_active_area_ratio"]))
        row[f"{name}_mean_kept_area_ratio"] = float(stats.get("mean_kept_area_ratio", 0.0))
    return row


def forced_records(image_root: Path, force_pids: str, max_force_cases: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for pid in [part.strip() for part in force_pids.split(",") if part.strip()]:
        pid_dir = image_root / pid
        if not pid_dir.exists():
            continue
        count = 0
        for path in sorted(pid_dir.glob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            out.append({"pid": pid, "path": str(path), "section": "forced_wogan31"})
            count += 1
            if count >= max_force_cases:
                break
    return out


def build_pair_rows(by_pid: dict[str, list[dict[str, object]]], metric_names: list[str], pairs_per_id: int, negatives_per_id: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    pids = sorted(by_pid)
    for pid_index, pid in enumerate(pids):
        items = by_pid[pid]
        if len(items) >= 2:
            for idx in range(min(pairs_per_id, len(items) - 1)):
                a = items[idx]
                b = items[idx + 1]
                row: dict[str, object] = {"pair_type": "same_id", "pid_a": pid, "pid_b": pid, "path_a": a["path"], "path_b": b["path"]}
                for name in metric_names:
                    row[name] = cosine(a[f"{name}_pair_feature"], b[f"{name}_pair_feature"])
                rows.append(row)
        for offset in range(1, negatives_per_id + 1):
            neg_pid = pids[(pid_index + offset) % len(pids)]
            if neg_pid == pid or not by_pid[neg_pid] or not items:
                continue
            a = items[0]
            b = by_pid[neg_pid][0]
            row = {"pair_type": "different_id", "pid_a": pid, "pid_b": neg_pid, "path_a": a["path"], "path_b": b["path"]}
            for name in metric_names:
                row[name] = cosine(a[f"{name}_pair_feature"], b[f"{name}_pair_feature"])
            rows.append(row)
    return rows


def summarize_similarity(pair_rows: list[dict[str, object]], metric_names: list[str], group_name: str = "all", anchor_paths: set[str] | None = None) -> list[dict[str, object]]:
    rows = pair_rows
    if anchor_paths is not None:
        rows = [row for row in rows if str(row["path_a"]) in anchor_paths]
    out: list[dict[str, object]] = []
    for name in metric_names:
        same = np.asarray([float(row[name]) for row in rows if row["pair_type"] == "same_id"], dtype=np.float32)
        diff = np.asarray([float(row[name]) for row in rows if row["pair_type"] == "different_id"], dtype=np.float32)
        out.append(
            {
                "group": group_name,
                "map": name,
                "same_mean": f"{float(same.mean()):.6f}" if same.size else "",
                "different_mean": f"{float(diff.mean()):.6f}" if diff.size else "",
                "gap": f"{float(same.mean() - diff.mean()):.6f}" if same.size and diff.size else "",
                "same_n": int(same.size),
                "different_n": int(diff.size),
            }
        )
    return out


def mean_metric(rows: list[dict[str, object]], key: str) -> float:
    vals = np.asarray([float(row[key]) for row in rows], dtype=np.float32)
    return float(vals.mean()) if vals.size else 0.0


def build_quality_summary(computed: list[dict[str, object]], scale_names: list[str], similarity_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    gap_by_map = {str(row["map"]): row.get("gap", "") for row in similarity_rows if row.get("group") == "all"}
    out: list[dict[str, object]] = []
    for name in scale_names:
        out.append(
            {
                "map": name,
                "gap": gap_by_map.get(name, ""),
                "hf_overlap": f"{mean_metric(computed, f'{name}_hf_overlap'):.6f}",
                "hf_complementarity": f"{mean_metric(computed, f'{name}_hf_complementarity'):.6f}",
                "active_area": f"{mean_metric(computed, f'{name}_active_area_ratio'):.6f}",
                "component_count": f"{mean_metric(computed, f'{name}_component_count'):.6f}",
                "kept_component_count": f"{mean_metric(computed, f'{name}_kept_component_count'):.6f}",
                "highlight_ratio": f"{mean_metric(computed, f'{name}_highlight_ratio'):.6f}",
                "edge_ratio": f"{mean_metric(computed, f'{name}_edge_ratio'):.6f}",
                "stem_ratio": f"{mean_metric(computed, f'{name}_stem_ratio'):.6f}",
                "outside_ratio": f"{mean_metric(computed, f'{name}_outside_ratio'):.6f}",
                "low_hf_ratio": f"{mean_metric(computed, f'{name}_low_hf_ratio'):.6f}",
                "hf_on_map_ratio": f"{mean_metric(computed, f'{name}_hf_on_map_ratio'):.6f}",
            }
        )
    return out


def select_visual_items(
    computed: list[dict[str, object]],
    forced: list[dict[str, object]],
    candidate_names: list[str],
    sample_per_group: int,
    random_cases: int,
    seed: int,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen = set()

    def add(items: list[dict[str, object]], group: str, limit: int) -> None:
        count = 0
        for item in items:
            key = str(item["path"])
            if key in seen:
                continue
            copy = dict(item)
            copy["visual_group"] = group
            selected.append(copy)
            seen.add(key)
            count += 1
            if count >= limit:
                break

    add(forced, "wogan31_darkspot", len(forced))
    main = candidate_names[0]
    high_color = sorted(computed, key=lambda row: max(float(row[f"{name}_energy_mean"]) for name in candidate_names), reverse=True)
    low_color = sorted(computed, key=lambda row: max(float(row[f"{name}_energy_mean"]) for name in candidate_names))
    high_highlight = sorted(computed, key=lambda row: float(row["highlight_area_ratio"]), reverse=True)
    high_hf = sorted(computed, key=lambda row: float(row["HF_laplacian_energy_mean"]), reverse=True)
    low_hf = sorted(computed, key=lambda row: float(row["HF_laplacian_energy_mean"]))
    rng = random.Random(seed)
    random_items = list(computed)
    rng.shuffle(random_items)
    add(high_color, "high_color_change", sample_per_group)
    add(low_color, "low_color_change", sample_per_group)
    add(high_highlight, "high_highlight", sample_per_group)
    add(high_hf, "high_HF", sample_per_group)
    add(low_hf, "low_HF", sample_per_group)
    add(random_items, "random", random_cases)
    return selected


def draw_candidate_board(path: Path, items: list[dict[str, object]], k_a: int, k_b: int, cell: int) -> None:
    columns = ["Original", "SAM", "HF", f"C4-k{k_a}", f"C4-k{k_b}", f"k{k_a} overlay", f"k{k_b} overlay"]
    label_h = 30
    row_h = cell + label_h
    sheet = Image.new("RGB", (len(columns) * cell, label_h + len(items) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, label in enumerate(columns):
        draw.text((idx * cell + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(items):
        y = label_h + row_idx * row_h
        draw.text((5, y + 6), f"{row_idx:02d} {item.get('visual_group', '')} {item['pid']}"[:52], fill=(0, 0, 0))
        rgb = item["rgb"]
        maps = item["maps"]
        views = [
            Image.fromarray(rgb, mode="RGB"),
            mask_overlay(rgb, item["mask"], color=(40, 210, 80)),
            heat_overlay(rgb, maps["HF_laplacian"]),
            heat_overlay(rgb, maps[f"C4_k{k_a}"]),
            heat_overlay(rgb, maps[f"C4_k{k_b}"]),
            mask_overlay(rgb, maps[f"C4_k{k_a}"] > 0),
            mask_overlay(rgb, maps[f"C4_k{k_b}"] > 0),
        ]
        for col_idx, view in enumerate(views):
            sheet.paste(fit_cell(view, cell), (col_idx * cell, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)


def draw_complement_board(path: Path, items: list[dict[str, object]], k_a: int, k_b: int, top_ratio: float, cell: int) -> None:
    columns = ["Original", "HF", f"k{k_a}", f"k{k_a}\\HF", f"k{k_b}", f"k{k_b}\\HF", "HF high"]
    label_h = 30
    row_h = cell + label_h
    sheet = Image.new("RGB", (len(columns) * cell, label_h + len(items) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, label in enumerate(columns):
        draw.text((idx * cell + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(items):
        y = label_h + row_idx * row_h
        draw.text((5, y + 6), f"{row_idx:02d} {item.get('visual_group', '')} {item['pid']}"[:52], fill=(0, 0, 0))
        rgb = item["rgb"]
        mask = item["mask"]
        hf = item["maps"]["HF_laplacian"]
        hf_high = binary_mask(hf, mask, top_ratio)
        k_a_mask = item["maps"][f"C4_k{k_a}"] > 0
        k_b_mask = item["maps"][f"C4_k{k_b}"] > 0
        views = [
            Image.fromarray(rgb, mode="RGB"),
            heat_overlay(rgb, hf),
            mask_overlay(rgb, k_a_mask),
            mask_overlay(rgb, k_a_mask & (~hf_high), color=(255, 128, 0)),
            mask_overlay(rgb, k_b_mask),
            mask_overlay(rgb, k_b_mask & (~hf_high), color=(255, 128, 0)),
            mask_overlay(rgb, hf_high, color=(80, 80, 255)),
        ]
        for col_idx, view in enumerate(views):
            sheet.paste(fit_cell(view, cell), (col_idx * cell, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_path(args.image_root, repo_root, args.remote_root)
    mask_root = resolve_path(args.mask_root, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale_kernels = parse_ints(args.scale_kernels)
    candidate_kernels = parse_ints(args.candidate_kernels)
    if len(candidate_kernels) < 2:
        candidate_kernels = [25, 31]
    candidate_names = [f"C4_k{kernel}" for kernel in candidate_kernels]

    eval_payload = load_eval_payload(args.manifest, args.split, repo_root, args.remote_root)
    records = dedupe_records(eval_payload)
    computed: list[dict[str, object]] = []
    by_pid: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in records:
        row = compute_record(
            item,
            image_root,
            mask_root,
            args.resize,
            scale_kernels,
            args.blackhat_kernel,
            args.l_weight,
            args.edge_start_px,
            args.edge_full_px,
            args.top_ratio,
            args.min_component_area_ratio,
            args.max_component_area_ratio,
            args.closing_kernel,
            args.highlight_percentile,
            args.highlight_s_threshold,
            args.hf_low_percentile,
            args.hf_high_percentile,
            args.stem_box_size,
        )
        computed.append(row)
        by_pid[str(item["pid"])].append(row)
    computed_by_path = {str(row["path"]): row for row in computed}

    forced_items = [
        compute_record(
            item,
            image_root,
            mask_root,
            args.resize,
            scale_kernels,
            args.blackhat_kernel,
            args.l_weight,
            args.edge_start_px,
            args.edge_full_px,
            args.top_ratio,
            args.min_component_area_ratio,
            args.max_component_area_ratio,
            args.closing_kernel,
            args.highlight_percentile,
            args.highlight_s_threshold,
            args.hf_low_percentile,
            args.hf_high_percentile,
            args.stem_box_size,
        )
        for item in forced_records(image_root, args.force_pids, args.max_force_cases)
    ]

    metric_names = ["HF_laplacian", "C0_P4_k31"] + [f"C4_k{kernel}" for kernel in scale_kernels]
    pair_rows = build_pair_rows(by_pid, metric_names, args.pairs_per_id, args.negatives_per_id)
    similarity_rows = summarize_similarity(pair_rows, metric_names, "all")

    hf_values = np.asarray([float(row["HF_laplacian_energy_mean"]) for row in computed], dtype=np.float32)
    color_values = np.asarray([max(float(row[f"{name}_energy_mean"]) for name in candidate_names) for row in computed], dtype=np.float32)
    highlight_values = np.asarray([float(row["highlight_area_ratio"]) for row in computed], dtype=np.float32)
    high_color = {str(row["path"]) for row, val in zip(computed, color_values) if val >= float(np.percentile(color_values, 70))}
    low_color = {str(row["path"]) for row, val in zip(computed, color_values) if val <= float(np.percentile(color_values, 30))}
    high_hf = {str(row["path"]) for row, val in zip(computed, hf_values) if val >= float(np.percentile(hf_values, 70))}
    low_hf = {str(row["path"]) for row, val in zip(computed, hf_values) if val <= float(np.percentile(hf_values, 30))}
    high_highlight = {str(row["path"]) for row, val in zip(computed, highlight_values) if val >= float(np.percentile(highlight_values, 70))}
    low_highlight = {str(row["path"]) for row, val in zip(computed, highlight_values) if val <= float(np.percentile(highlight_values, 30))}
    group_defs = {
        "high_color_change": high_color,
        "low_color_change": low_color,
        "high_HF": high_hf,
        "low_HF": low_hf,
        "high_highlight": high_highlight,
        "low_highlight": low_highlight,
        "low_HF_high_color": low_hf & high_color,
    }
    grouped_rows = summarize_similarity(pair_rows, ["HF_laplacian", "C0_P4_k31"] + candidate_names, "all")
    for group_name, paths in group_defs.items():
        grouped_rows.extend(summarize_similarity(pair_rows, ["HF_laplacian", "C0_P4_k31"] + candidate_names, group_name, paths))

    quality_rows = build_quality_summary(computed, [f"C4_k{kernel}" for kernel in scale_kernels], similarity_rows)
    retrieval_rows = [
        evaluate_retrieval(eval_payload, computed_by_path, "HF_laplacian"),
        evaluate_retrieval(eval_payload, computed_by_path, "C0_P4_k31"),
        evaluate_retrieval(eval_payload, computed_by_path, "C4_k25"),
        evaluate_retrieval(eval_payload, computed_by_path, "C4_k31"),
        evaluate_retrieval(eval_payload, computed_by_path, "HF_laplacian", fusion_name="C4_k25", fusion_alpha=0.5),
        evaluate_retrieval(eval_payload, computed_by_path, "HF_laplacian", fusion_name="C4_k31", fusion_alpha=0.5),
    ]

    image_quality_rows: list[dict[str, object]] = []
    for row in computed:
        out_row: dict[str, object] = {
            "pid": row["pid"],
            "path": row["path"],
            "section": row["section"],
            "HF_energy": f"{float(row['HF_laplacian_energy_mean']):.6f}",
            "highlight_area_ratio": f"{float(row['highlight_area_ratio']):.6f}",
            "stem_score": f"{float(row['stem_score']):.6f}",
        }
        for name in candidate_names:
            for suffix in (
                "energy_mean",
                "active_area_ratio",
                "hf_overlap",
                "highlight_ratio",
                "edge_ratio",
                "stem_ratio",
                "low_hf_ratio",
                "hf_on_map_ratio",
                "kept_component_count",
                "kept_area_ratio",
            ):
                out_row[f"{name}_{suffix}"] = f"{float(row[f'{name}_{suffix}']):.6f}"
        image_quality_rows.append(out_row)

    visual_items = select_visual_items(computed, forced_items, candidate_names, args.sample_per_group, args.random_cases, args.seed)
    visual_rows = [
        {
            "visual_group": item.get("visual_group", ""),
            "pid": item["pid"],
            "path": item["path"],
            **{f"{name}_energy": f"{float(item[f'{name}_energy_mean']):.6f}" for name in candidate_names},
            **{f"{name}_hf_overlap": f"{float(item[f'{name}_hf_overlap']):.6f}" for name in candidate_names},
        }
        for item in visual_items
    ]

    write_tsv(out_dir / "wogan_stage49_pair_similarity.tsv", similarity_rows)
    write_tsv(out_dir / "wogan_stage49_grouped_gap.tsv", grouped_rows)
    write_tsv(out_dir / "wogan_stage49_scale_quality_summary.tsv", quality_rows)
    write_tsv(out_dir / "wogan_stage49_map_level_retrieval.tsv", retrieval_rows)
    write_tsv(out_dir / "wogan_stage49_image_quality.tsv", image_quality_rows)
    write_tsv(out_dir / "wogan_stage49_visual_cases.tsv", visual_rows)
    write_tsv(out_dir / "wogan_stage49_pair_rows.tsv", pair_rows)

    k_a, k_b = candidate_kernels[0], candidate_kernels[1]
    draw_candidate_board(out_dir / "wogan_stage49_k25_k31_candidate_board.jpg", visual_items, k_a, k_b, args.image_size)
    draw_candidate_board(
        out_dir / "wogan31_stage49_k25_k31_candidate_board.jpg",
        [item for item in visual_items if item.get("visual_group") == "wogan31_darkspot"] or forced_items,
        k_a,
        k_b,
        args.image_size,
    )
    draw_complement_board(out_dir / "wogan_stage49_c4_hf_complement_board.jpg", visual_items, k_a, k_b, args.top_ratio, args.image_size)

    report = {
        "num_eval_images": len(computed),
        "num_pairs": len(pair_rows),
        "candidate_kernels": candidate_kernels,
        "scale_kernels": scale_kernels,
        "mask_root": str(mask_root),
        "outputs": {
            "candidate_board": str(out_dir / "wogan_stage49_k25_k31_candidate_board.jpg"),
            "wogan31_board": str(out_dir / "wogan31_stage49_k25_k31_candidate_board.jpg"),
            "complement_board": str(out_dir / "wogan_stage49_c4_hf_complement_board.jpg"),
            "scale_quality": str(out_dir / "wogan_stage49_scale_quality_summary.tsv"),
            "grouped_gap": str(out_dir / "wogan_stage49_grouped_gap.tsv"),
            "retrieval": str(out_dir / "wogan_stage49_map_level_retrieval.tsv"),
            "image_quality": str(out_dir / "wogan_stage49_image_quality.tsv"),
        },
    }
    (out_dir / "wogan_stage49_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

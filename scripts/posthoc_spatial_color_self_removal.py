from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from posthoc_ccr_fusion_self_removal import (  # noqa: E402
    compute_self_removal_metrics,
    erode_mask,
    extract_model_features,
    fft_high,
    mask_for_record,
    normalize_map,
    records_for_split,
    row_normalize_dist,
    write_tsv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc spatial Lab/HSV color fusion for self-removal ReID."
    )
    parser.add_argument("--framework", choices=("rottrans", "transreid", "adafreq"), default="rottrans")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--kernel", type=int, default=33)
    parser.add_argument("--inner-erode", type=int, default=0)
    parser.add_argument("--hist-bins", type=int, default=8)
    parser.add_argument("--grid-shapes", default="1x3,2x3,3x3,4x4")
    parser.add_argument("--patch-grids", default="14,16")
    parser.add_argument("--aligned-stripes", default="3,5")
    parser.add_argument("--aligned-grids", default="2x3")
    parser.add_argument("--schemes", default="spatial_hist,patch_map,patch_color")
    parser.add_argument("--alphas", default="0,0.005,0.01,0.02,0.05,0.10,0.20,0.30,0.50")
    parser.add_argument("--candidate-topks", default="0,10,20,40")
    parser.add_argument("--query-gate-percentiles", default="all,20,40,60")
    parser.add_argument("--nonhf-strength", type=float, default=0.35)
    parser.add_argument("--dark-weight", type=float, default=0.15)
    parser.add_argument("--light-weight", type=float, default=0.20)
    parser.add_argument("--ab-weight", type=float, default=0.45)
    parser.add_argument("--sat-weight", type=float, default=0.15)
    parser.add_argument("--hue-weight", type=float, default=0.05)
    parser.add_argument("--save-matrices", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def parse_grid_shapes(text: str) -> list[tuple[int, int]]:
    grids: list[tuple[int, int]] = []
    for item in text.replace(";", ",").split(","):
        item = item.strip().lower()
        if not item:
            continue
        if "x" in item:
            rows, cols = item.split("x", 1)
        else:
            rows, cols = item, item
        grids.append((max(1, int(rows)), max(1, int(cols))))
    if not grids:
        grids.append((3, 3))
    return grids


def parse_float_list(text: str) -> list[float]:
    return [float(item) for item in text.replace(";", ",").replace(" ", ",").split(",") if item]


def parse_int_list(text: str) -> list[int]:
    return [int(float(item)) for item in text.replace(";", ",").replace(" ", ",").split(",") if item]


def l2_normalize(feature: np.ndarray) -> np.ndarray:
    feature = feature.astype(np.float32)
    norm = float(np.linalg.norm(feature))
    if norm > 1e-8:
        return feature / norm
    return feature


def masked_blur(channel: np.ndarray, mask: np.ndarray, kernel: int) -> np.ndarray:
    mask_f = mask.astype(np.float32)
    numerator = cv2.blur(channel.astype(np.float32) * mask_f, (kernel, kernel), borderType=cv2.BORDER_REFLECT)
    denominator = cv2.blur(mask_f, (kernel, kernel), borderType=cv2.BORDER_REFLECT)
    return numerator / np.maximum(denominator, 1e-6)


def weighted_hist(values: np.ndarray, weights: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    if values.size == 0 or float(weights.sum()) <= 1e-8:
        return np.zeros(bins, dtype=np.float32)
    hist, _ = np.histogram(values, bins=bins, range=value_range, weights=weights)
    hist = hist.astype(np.float32)
    return hist / (float(hist.sum()) + 1e-8)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 1e-8:
        return 0.0
    return float((values * weights).sum() / total)


def circular_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 1e-8:
        return 0.0
    sin_v = float((np.sin(2.0 * np.pi * values) * weights).sum() / total)
    cos_v = float((np.cos(2.0 * np.pi * values) * weights).sum() / total)
    return float((np.arctan2(sin_v, cos_v) / (2.0 * np.pi)) % 1.0)


def cosine_dist(features: np.ndarray) -> np.ndarray:
    sim = np.clip(features @ features.T, -1.0, 1.0)
    return (1.0 - sim).astype(np.float32)


# 计算方向翻转不变的颜色特征距离。
# 在正常方向和 180 度反转方向的四种组合中选择最大余弦相似度，降低拍摄朝向变化的影响。
def flip_cosine_dist(features: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    normal, reversed_feature = features
    sims = np.stack(
        [
            normal @ normal.T,
            normal @ reversed_feature.T,
            reversed_feature @ normal.T,
            reversed_feature @ reversed_feature.T,
        ],
        axis=0,
    )
    sim = np.clip(sims.max(axis=0), -1.0, 1.0)
    return (1.0 - sim).astype(np.float32)


def query_margin_gates(base_norm: np.ndarray, spec: str) -> np.ndarray:
    spec = str(spec).strip().lower()
    n = base_norm.shape[0]
    if spec in {"", "all", "none", "100"}:
        return np.ones(n, dtype=np.float32)
    percentile = float(spec)
    margins = []
    for i in range(n):
        order = np.argsort(base_norm[i])
        order = order[order != i]
        if len(order) < 2:
            margins.append(0.0)
        else:
            margins.append(float(base_norm[i, order[1]] - base_norm[i, order[0]]))
    margins_arr = np.asarray(margins, dtype=np.float32)
    threshold = float(np.percentile(margins_arr, percentile))
    return (margins_arr <= threshold).astype(np.float32)


# 将归一化后的 HFA-RW 外观距离与 OASCH 颜色距离进行加权融合。
# 可选的候选限制和查询门控只影响颜色修正范围，不改变基础模型提取的特征。
def candidate_refine_fusion(
    base_norm: np.ndarray,
    color_norm: np.ndarray,
    alpha: float,
    topk: int,
    query_gates: np.ndarray | None = None,
) -> np.ndarray:
    if query_gates is None:
        query_gates = np.ones(base_norm.shape[0], dtype=np.float32)
    if topk <= 0:
        fused = base_norm + float(alpha) * query_gates[:, None].astype(np.float32) * color_norm
        np.fill_diagonal(fused, 0.0)
        return fused.astype(np.float32)
    n = base_norm.shape[0]
    fused = base_norm.copy()
    for i in range(n):
        if float(query_gates[i]) <= 0.0:
            continue
        order = np.argsort(base_norm[i])
        order = order[order != i]
        candidates = order[: min(topk, len(order))]
        fused[i, candidates] = base_norm[i, candidates] + float(alpha) * color_norm[i, candidates]
        non_candidates = np.ones(n, dtype=bool)
        non_candidates[i] = False
        non_candidates[candidates] = False
        fused[i, non_candidates] = base_norm[i, non_candidates] + float(alpha)
        fused[i, i] = 0.0
    return fused.astype(np.float32)


def metric_row(
    method: str,
    scheme: str,
    variant: str,
    query_gate: object,
    topk: object,
    alpha: object,
    metrics: dict[str, float],
) -> dict[str, object]:
    return {
        "method": method,
        "scheme": scheme,
        "variant": variant,
        "query_gate": query_gate,
        "candidate_topk": topk,
        "alpha": alpha,
        "mAP": metrics["mAP"] * 100.0,
        "rank1": metrics["rank1"] * 100.0,
        "rank5": metrics["rank5"] * 100.0,
        "rank10": metrics["rank10"] * 100.0,
        "mINP": metrics["mINP"] * 100.0,
        "valid_queries": metrics["valid_queries"],
    }


def scheme_for_variant(variant: str) -> str:
    if variant.startswith("aligned_stripe"):
        return "aligned_stripe_flip" if variant.endswith("_flip") else "aligned_stripe"
    if variant.startswith("aligned_grid"):
        return "aligned_grid_flip" if variant.endswith("_flip") else "aligned_grid"
    if variant.startswith("spatial_hist"):
        return "spatial_hist"
    if variant.startswith("patch_map"):
        return "patch_map"
    if variant.startswith("patch_color"):
        return "patch_color"
    return variant.rsplit("_", 1)[0]


# 读取单张图像及其前景掩码，生成 Lab、HSV 等颜色通道和有效像素权重。
# 这是 OASCH 的输入预处理入口，后续空间直方图只统计掩码内部的主体区域。
def channels_for_record(record: dict[str, str], args: argparse.Namespace) -> dict[str, object]:
    image = Image.open(record["path"]).convert("RGB").resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    mask = mask_for_record(record, args.mask_root, rgb.shape[:2], args.image_size)
    if mask.sum() < 32:
        mask = np.ones(rgb.shape[:2], dtype=bool)
    if args.inner_erode > 0:
        inner = erode_mask(mask, args.inner_erode)
        if inner.sum() >= 32:
            mask = inner

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    l_chan = lab[:, :, 0] / 100.0
    a_chan = (lab[:, :, 1] + 128.0) / 255.0
    b_chan = (lab[:, :, 2] + 128.0) / 255.0
    h_chan = hsv[:, :, 0] / 360.0
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    kernel = max(3, int(args.kernel) | 1)
    base_l = masked_blur(l_chan, mask, kernel)
    base_a = masked_blur(a_chan, mask, kernel)
    base_b = masked_blur(b_chan, mask, kernel)
    base_s = masked_blur(s_chan, mask, kernel)
    base_h_sin = masked_blur(np.sin(2.0 * np.pi * h_chan), mask, kernel)
    base_h_cos = masked_blur(np.cos(2.0 * np.pi * h_chan), mask, kernel)
    base_h = (np.arctan2(base_h_sin, base_h_cos) / (2.0 * np.pi)) % 1.0
    hue_delta = np.minimum(np.abs(h_chan - base_h), 1.0 - np.abs(h_chan - base_h))

    dark = normalize_map(np.maximum(base_l - l_chan, 0.0), mask)
    light = normalize_map(np.maximum(l_chan - base_l, 0.0), mask)
    ab = normalize_map(np.sqrt((a_chan - base_a) ** 2 + (b_chan - base_b) ** 2), mask)
    sat_delta = normalize_map(np.abs(s_chan - base_s), mask)
    hue = normalize_map(hue_delta, mask)
    color_map = normalize_map(
        args.dark_weight * dark
        + args.light_weight * light
        + args.ab_weight * ab
        + args.sat_weight * sat_delta
        + args.hue_weight * hue,
        mask,
    )

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    high = fft_high(gray)
    hf_values = high[mask] if mask.any() else high.reshape(-1)
    lo = float(np.percentile(hf_values, 80))
    hi = float(np.percentile(hf_values, 98))
    non_hf = 1.0 - np.clip((high - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    color_map = normalize_map(color_map * (1.0 - args.nonhf_strength + args.nonhf_strength * non_hf), mask)

    highlight = np.zeros(mask.shape, dtype=bool)
    if mask.any():
        v_thr = float(np.percentile(v_chan[mask], 95))
        highlight = (v_chan >= v_thr) & (s_chan < 0.35) & mask
    color_map = np.where(mask & ~highlight, color_map, 0.0).astype(np.float32)

    return {
        "mask": mask,
        "channels": {
            "L": l_chan.astype(np.float32),
            "a": a_chan.astype(np.float32),
            "b": b_chan.astype(np.float32),
            "H": h_chan.astype(np.float32),
            "S": s_chan.astype(np.float32),
            "V": v_chan.astype(np.float32),
        },
        "color_map": color_map,
        "high": high.astype(np.float32),
        "meta": {
            "mask_area": float(mask.mean()),
            "color_energy": float(color_map[mask].mean()) if mask.any() else 0.0,
            "color_active_ratio": float(((color_map > 0.05) & mask).sum() / max(1, int(mask.sum()))),
            "highlight_ratio": float(highlight.sum() / max(1, int(mask.sum()))),
        },
    }


def spatial_hist_feature(payload: dict[str, object], grid: tuple[int, int], bins: int) -> np.ndarray:
    mask = payload["mask"]
    channels = payload["channels"]
    rows, cols = grid
    h, w = mask.shape
    parts: list[np.ndarray] = []
    for row in range(rows):
        y0 = int(round(row * h / rows))
        y1 = int(round((row + 1) * h / rows))
        for col in range(cols):
            x0 = int(round(col * w / cols))
            x1 = int(round((col + 1) * w / cols))
            cell = np.zeros_like(mask, dtype=bool)
            cell[y0:y1, x0:x1] = True
            valid = mask & cell
            occ = np.asarray([float(valid.sum() / max(1, int(mask.sum())))], dtype=np.float32)
            if valid.sum() < 8:
                parts.append(np.zeros(5 * bins + 1, dtype=np.float32))
                continue
            weights = np.ones(int(valid.sum()), dtype=np.float32)
            channel_hists = [
                weighted_hist(channels["L"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["a"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["b"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["S"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["H"][valid], weights, bins, (0.0, 1.0)),
            ]
            parts.append(np.concatenate([occ, *channel_hists]).astype(np.float32))
    return l2_normalize(np.concatenate(parts, axis=0))


# 根据前景掩码像素执行 PCA 主方向估计，建立沿主体长轴和横轴的归一化坐标。
# 该步骤使后续空间分区尽量跟随果蔬自身方向，而不是固定依赖原图的水平和垂直方向。
def aligned_coordinates(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    if int(mask.sum()) < 16:
        return xx.astype(np.float32) / max(1, w - 1), yy.astype(np.float32) / max(1, h - 1)

    points = np.stack([xx[mask].astype(np.float32), yy[mask].astype(np.float32)], axis=1)
    center = points.mean(axis=0, keepdims=True)
    centered = points - center
    cov = centered.T @ centered / max(1, len(points) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    main = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    # Give the non-flipped version a deterministic image-coordinate direction.
    if main[1] < 0 or (abs(float(main[1])) < 1e-6 and main[0] < 0):
        main = -main
    perp = np.asarray([-main[1], main[0]], dtype=np.float32)

    all_points = np.stack([xx.astype(np.float32).reshape(-1), yy.astype(np.float32).reshape(-1)], axis=1)
    all_centered = all_points - center
    long_proj = (all_centered @ main).reshape(h, w)
    cross_proj = (all_centered @ perp).reshape(h, w)

    long_vals = long_proj[mask]
    cross_vals = cross_proj[mask]
    long_norm = (long_proj - float(long_vals.min())) / (float(long_vals.max() - long_vals.min()) + 1e-6)
    cross_norm = (cross_proj - float(cross_vals.min())) / (float(cross_vals.max() - cross_vals.min()) + 1e-6)
    return np.clip(long_norm, 0.0, 1.0).astype(np.float32), np.clip(cross_norm, 0.0, 1.0).astype(np.float32)


# 在 PCA 对齐坐标系中划分空间条带，并统计各区域的加权颜色直方图。
# reverse_long=True 时反转长轴坐标，用于生成与 180 度翻转相对应的描述符。
def aligned_hist_feature(
    payload: dict[str, object],
    cross_bins: int,
    long_bins: int,
    bins: int,
    reverse_long: bool = False,
) -> np.ndarray:
    mask = payload["mask"]
    channels = payload["channels"]
    long_coord, cross_coord = aligned_coordinates(mask)
    if reverse_long:
        long_coord = 1.0 - long_coord
    parts: list[np.ndarray] = []
    total_mask = max(1, int(mask.sum()))
    for long_index in range(long_bins):
        long_lo = long_index / long_bins
        long_hi = (long_index + 1) / long_bins
        long_valid = (long_coord >= long_lo) & (long_coord <= long_hi if long_index == long_bins - 1 else long_coord < long_hi)
        for cross_index in range(cross_bins):
            cross_lo = cross_index / cross_bins
            cross_hi = (cross_index + 1) / cross_bins
            cross_valid = (cross_coord >= cross_lo) & (
                cross_coord <= cross_hi if cross_index == cross_bins - 1 else cross_coord < cross_hi
            )
            valid = mask & long_valid & cross_valid
            occ = np.asarray([float(valid.sum() / total_mask)], dtype=np.float32)
            if valid.sum() < 8:
                parts.append(np.zeros(5 * bins + 1, dtype=np.float32))
                continue
            weights = np.ones(int(valid.sum()), dtype=np.float32)
            channel_hists = [
                weighted_hist(channels["L"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["a"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["b"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["S"][valid], weights, bins, (0.0, 1.0)),
                weighted_hist(channels["H"][valid], weights, bins, (0.0, 1.0)),
            ]
            parts.append(np.concatenate([occ, *channel_hists]).astype(np.float32))
    return l2_normalize(np.concatenate(parts, axis=0))


def patch_feature(payload: dict[str, object], grid: int, include_color: bool) -> np.ndarray:
    mask = payload["mask"]
    channels = payload["channels"]
    color_map = payload["color_map"]
    h, w = mask.shape
    parts: list[float] = []
    total_mask = max(1, int(mask.sum()))
    for row in range(grid):
        y0 = int(round(row * h / grid))
        y1 = int(round((row + 1) * h / grid))
        for col in range(grid):
            x0 = int(round(col * w / grid))
            x1 = int(round((col + 1) * w / grid))
            valid = mask[y0:y1, x0:x1]
            local_map = color_map[y0:y1, x0:x1]
            parts.append(float(valid.sum() / total_mask))
            parts.append(float(local_map[valid].mean()) if valid.any() else 0.0)
            if include_color:
                weights = local_map[valid].astype(np.float32) if valid.any() else np.zeros(0, dtype=np.float32)
                if weights.size == 0 or float(weights.sum()) <= 1e-8:
                    weights = np.ones(int(valid.sum()), dtype=np.float32) if valid.any() else np.zeros(0, dtype=np.float32)
                if weights.size == 0 or float(weights.sum()) <= 1e-8:
                    parts.extend([0.0, 0.0, 0.0, 0.0, 0.0])
                    continue
                weights = weights / (float(weights.sum()) + 1e-8)
                local_channels = {key: value[y0:y1, x0:x1] for key, value in channels.items()}
                parts.extend(
                    [
                        weighted_mean(local_channels["L"][valid], weights),
                        weighted_mean(local_channels["a"][valid], weights),
                        weighted_mean(local_channels["b"][valid], weights),
                        weighted_mean(local_channels["S"][valid], weights),
                        circular_mean(local_channels["H"][valid], weights),
                    ]
                )
    return l2_normalize(np.asarray(parts, dtype=np.float32))


# 根据命令行选择的方案批量生成 OASCH 颜色描述符。
# 对齐方案同时保存正常方向和反转方向特征，供 flip_cosine_dist 完成方向不变匹配。
def build_color_features(
    payloads: list[dict[str, object]],
    args: argparse.Namespace,
) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]:
    features: dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]] = {}
    schemes = {item.strip() for item in args.schemes.replace(";", ",").split(",") if item.strip()}
    if "spatial_hist" in schemes:
        for grid in parse_grid_shapes(args.grid_shapes):
            name = f"spatial_hist_{grid[0]}x{grid[1]}"
            features[name] = np.stack(
                [spatial_hist_feature(payload, grid, args.hist_bins) for payload in payloads],
                axis=0,
            )
    patch_grids = parse_int_list(args.patch_grids)
    if "patch_map" in schemes:
        for grid in patch_grids:
            name = f"patch_map_{grid}"
            features[name] = np.stack([patch_feature(payload, grid, include_color=False) for payload in payloads], axis=0)
    if "patch_color" in schemes:
        for grid in patch_grids:
            name = f"patch_color_{grid}"
            features[name] = np.stack([patch_feature(payload, grid, include_color=True) for payload in payloads], axis=0)
    aligned_stripes = parse_int_list(args.aligned_stripes)
    aligned_grids = parse_grid_shapes(args.aligned_grids)
    if "aligned_stripe" in schemes:
        for long_bins in aligned_stripes:
            name = f"aligned_stripe_1x{long_bins}"
            features[name] = np.stack(
                [aligned_hist_feature(payload, 1, long_bins, args.hist_bins, reverse_long=False) for payload in payloads],
                axis=0,
            )
    if "aligned_grid" in schemes:
        for cross_bins, long_bins in aligned_grids:
            name = f"aligned_grid_{cross_bins}x{long_bins}"
            features[name] = np.stack(
                [
                    aligned_hist_feature(payload, cross_bins, long_bins, args.hist_bins, reverse_long=False)
                    for payload in payloads
                ],
                axis=0,
            )
    if "aligned_flip" in schemes:
        for long_bins in aligned_stripes:
            name = f"aligned_stripe_1x{long_bins}_flip"
            normal = np.stack(
                [aligned_hist_feature(payload, 1, long_bins, args.hist_bins, reverse_long=False) for payload in payloads],
                axis=0,
            )
            reversed_feature = np.stack(
                [aligned_hist_feature(payload, 1, long_bins, args.hist_bins, reverse_long=True) for payload in payloads],
                axis=0,
            )
            features[name] = (normal, reversed_feature)
        for cross_bins, long_bins in aligned_grids:
            name = f"aligned_grid_{cross_bins}x{long_bins}_flip"
            normal = np.stack(
                [
                    aligned_hist_feature(payload, cross_bins, long_bins, args.hist_bins, reverse_long=False)
                    for payload in payloads
                ],
                axis=0,
            )
            reversed_feature = np.stack(
                [
                    aligned_hist_feature(payload, cross_bins, long_bins, args.hist_bins, reverse_long=True)
                    for payload in payloads
                ],
                axis=0,
            )
            features[name] = (normal, reversed_feature)
    return features


# OASCH 后处理实验入口：加载 HFA-RW 特征距离和前景掩码，构造空间颜色描述符，
# 完成距离归一化、加权融合、逐图像留一评估，并将各参数组合结果写入报告文件。
def main() -> None:
    args = parse_args()
    payload, records = records_for_split(args.manifest, args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hfa_dist, pids = extract_model_features(args, payload, records)
    hfa_norm = row_normalize_dist(hfa_dist)
    hfa_metrics, _ = compute_self_removal_metrics(hfa_dist, pids, records=records)

    color_payloads = [channels_for_record(record, args) for record in records]
    feature_dict = build_color_features(color_payloads, args)
    alphas = parse_float_list(args.alphas)
    topks = parse_int_list(args.candidate_topks)
    query_gate_specs = [item.strip() for item in args.query_gate_percentiles.replace(";", ",").split(",") if item.strip()]

    rows: list[dict[str, object]] = [metric_row("HFA baseline", "", "", "", "", 0.0, hfa_metrics)]
    best_rows: list[dict[str, object]] = []
    matrices: dict[str, np.ndarray] = {}
    for variant, features in feature_dict.items():
        scheme = scheme_for_variant(variant)
        color_dist = flip_cosine_dist(features) if isinstance(features, tuple) else cosine_dist(features)
        color_norm = row_normalize_dist(color_dist)
        matrices[variant] = color_norm
        color_metrics, _ = compute_self_removal_metrics(color_dist, pids, records=None)
        rows.append(metric_row("color-only", scheme, variant, "", "", "", color_metrics))
        best_for_variant = metric_row("color-only", scheme, variant, "", "", "", color_metrics)
        for gate_spec in query_gate_specs:
            gates = query_margin_gates(hfa_norm, gate_spec)
            for topk in topks:
                for alpha in alphas:
                    fused = candidate_refine_fusion(hfa_norm, color_norm, alpha, topk, gates)
                    metrics, _ = compute_self_removal_metrics(fused, pids, records=None)
                    row = metric_row("HFA + spatial color", scheme, variant, gate_spec, topk, alpha, metrics)
                    rows.append(row)
                    if float(row["mAP"]) > float(best_for_variant["mAP"]):
                        best_for_variant = row
                    elif float(row["mAP"]) == float(best_for_variant["mAP"]) and float(row["mINP"]) > float(best_for_variant["mINP"]):
                        best_for_variant = row
        best_rows.append(best_for_variant)

    meta_rows = []
    for record, payload_item in zip(records, color_payloads):
        meta_rows.append({"pid": record["pid"], "path": record["path"], **payload_item["meta"]})

    write_tsv(args.out_dir / "spatial_color_fusion_summary.tsv", rows)
    write_tsv(args.out_dir / "spatial_color_best_by_variant.tsv", best_rows)
    write_tsv(args.out_dir / "spatial_color_quality_rows.tsv", meta_rows)

    best_map = max(rows, key=lambda row: float(row["mAP"]))
    best_inp = max(rows, key=lambda row: float(row["mINP"]))
    result = {
        "protocol": payload.get("protocol", {}),
        "num_images": len(records),
        "num_ids": len(set(pids)),
        "weight": str(args.weight),
        "manifest": str(args.manifest),
        "mask_root": str(args.mask_root) if args.mask_root else "",
        "hfa_metrics": hfa_metrics,
        "best_mAP": best_map,
        "best_mINP": best_inp,
        "variants": sorted(feature_dict.keys()),
    }
    (args.out_dir / "spatial_color_fusion_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.save_matrices:
        np.save(args.out_dir / "hfa_dist.npy", hfa_dist)
        for variant, matrix in matrices.items():
            np.save(args.out_dir / f"{variant}_norm_dist.npy", matrix)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

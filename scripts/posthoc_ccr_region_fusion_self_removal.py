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
        description="Region-level CCR post-hoc fusion for self-removal ReID."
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
    parser.add_argument("--inner-erode", type=int, default=8)
    parser.add_argument("--edge-radius", type=int, default=8)
    parser.add_argument("--top-percentile", type=float, default=94.0)
    parser.add_argument("--min-component-area", type=float, default=0.0008)
    parser.add_argument("--max-component-area", type=float, default=0.10)
    parser.add_argument("--max-components", type=int, default=6)
    parser.add_argument("--dark-weight", type=float, default=0.20)
    parser.add_argument("--light-weight", type=float, default=0.20)
    parser.add_argument("--ab-weight", type=float, default=0.42)
    parser.add_argument("--sat-weight", type=float, default=0.14)
    parser.add_argument("--hue-weight", type=float, default=0.04)
    parser.add_argument("--nonhf-strength", type=float, default=0.45)
    parser.add_argument("--alphas", default="0,0.005,0.01,0.02,0.05,0.10,0.20")
    parser.add_argument("--gate-percentiles", default="0,50,70,85")
    parser.add_argument("--candidate-topks", default="0,10,20,40")
    parser.add_argument("--schemes", default="masked_hist,region_stats,component_match")
    parser.add_argument("--save-matrices", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def masked_blur(channel: np.ndarray, mask: np.ndarray, kernel: int) -> np.ndarray:
    mask_f = mask.astype(np.float32)
    numerator = cv2.blur(channel.astype(np.float32) * mask_f, (kernel, kernel), borderType=cv2.BORDER_REFLECT)
    denominator = cv2.blur(mask_f, (kernel, kernel), borderType=cv2.BORDER_REFLECT)
    return numerator / np.maximum(denominator, 1e-6)


def hist(values: np.ndarray, weights: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    if len(values) == 0 or float(weights.sum()) <= 1e-8:
        return np.zeros(bins, dtype=np.float32)
    h, _ = np.histogram(values, bins=bins, range=value_range, weights=weights)
    h = h.astype(np.float32)
    return h / (float(h.sum()) + 1e-8)


def weighted_stats(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    total = float(weights.sum())
    if total <= 1e-8:
        return 0.0, 0.0
    mean = float((values * weights).sum() / total)
    var = float((((values - mean) ** 2) * weights).sum() / total)
    return mean, float(np.sqrt(max(var, 0.0)))


def normalize_feature(feature: np.ndarray) -> np.ndarray:
    feature = feature.astype(np.float32)
    norm = float(np.linalg.norm(feature))
    if norm > 1e-8:
        return feature / norm
    return feature


def ccr_regions_for_record(record: dict[str, str], args: argparse.Namespace) -> dict[str, object]:
    image = Image.open(record["path"]).convert("RGB").resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
    rgb_u8 = np.asarray(image)
    rgb = rgb_u8.astype(np.float32) / 255.0
    mask = mask_for_record(record, args.mask_root, rgb.shape[:2], args.image_size)
    if mask.sum() < 32:
        mask = np.ones(rgb.shape[:2], dtype=bool)
    inner = erode_mask(mask, args.inner_erode)
    if inner.sum() < 32:
        inner = mask.copy()
    edge = mask & ~erode_mask(mask, args.edge_radius)

    kernel = max(3, int(args.kernel) | 1)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    l_chan = lab[:, :, 0] / 100.0
    a_chan = (lab[:, :, 1] + 128.0) / 255.0
    b_chan = (lab[:, :, 2] + 128.0) / 255.0
    h_chan = hsv[:, :, 0] / 360.0
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    base_l = masked_blur(l_chan, mask, kernel)
    base_a = masked_blur(a_chan, mask, kernel)
    base_b = masked_blur(b_chan, mask, kernel)
    base_s = masked_blur(s_chan, mask, kernel)
    base_h_sin = masked_blur(np.sin(2.0 * np.pi * h_chan), mask, kernel)
    base_h_cos = masked_blur(np.cos(2.0 * np.pi * h_chan), mask, kernel)
    base_h = (np.arctan2(base_h_sin, base_h_cos) / (2.0 * np.pi)) % 1.0
    hue_delta = np.minimum(np.abs(h_chan - base_h), 1.0 - np.abs(h_chan - base_h))

    dark = normalize_map(np.maximum(base_l - l_chan, 0.0), inner)
    light = normalize_map(np.maximum(l_chan - base_l, 0.0), inner)
    ab = normalize_map(np.sqrt((a_chan - base_a) ** 2 + (b_chan - base_b) ** 2), inner)
    sat_delta = normalize_map(np.abs(s_chan - base_s), inner)
    hue = normalize_map(hue_delta, inner)
    raw = normalize_map(
        args.dark_weight * dark
        + args.light_weight * light
        + args.ab_weight * ab
        + args.sat_weight * sat_delta
        + args.hue_weight * hue,
        inner,
    )

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    high = fft_high(gray)
    high_values = high[inner] if inner.any() else high[mask]
    lo = float(np.percentile(high_values, 80))
    hi = float(np.percentile(high_values, 98))
    non_hf = 1.0 - np.clip((high - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    raw = normalize_map(raw * (1.0 - args.nonhf_strength + args.nonhf_strength * non_hf), inner)

    if inner.any():
        highlight_v = float(np.percentile(v_chan[inner], 95))
    else:
        highlight_v = 0.95
    highlight = (v_chan >= highlight_v) & (s_chan < 0.35) & mask
    valid = inner & ~highlight

    clean = np.zeros_like(raw, dtype=np.float32)
    components: list[dict[str, object]] = []
    if valid.any():
        threshold = float(np.percentile(raw[valid], args.top_percentile))
        binary = (raw >= threshold) & valid
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel).astype(bool)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
        mask_area = max(1, int(mask.sum()))
        candidates = []
        yy, xx = np.mgrid[: raw.shape[0], : raw.shape[1]]
        for label in range(1, count):
            comp_mask = labels == label
            area_ratio = float(comp_mask.sum() / mask_area)
            if not (args.min_component_area <= area_ratio <= args.max_component_area):
                continue
            energy = float(raw[comp_mask].sum() / mask_area)
            candidates.append((energy, label, comp_mask, area_ratio))
        candidates.sort(reverse=True, key=lambda item: item[0])
        for energy, label, comp_mask, area_ratio in candidates[: args.max_components]:
            clean[comp_mask] = raw[comp_mask]
            weights = raw[comp_mask].astype(np.float32)
            weights = weights / (float(weights.sum()) + 1e-8)
            xs = xx[comp_mask].astype(np.float32) / max(1, raw.shape[1] - 1)
            ys = yy[comp_mask].astype(np.float32) / max(1, raw.shape[0] - 1)
            channels = [l_chan, a_chan, b_chan, s_chan, v_chan]
            means = [float((ch[comp_mask] * weights).sum()) for ch in channels]
            stds = [
                float(np.sqrt((((ch[comp_mask] - means[index]) ** 2) * weights).sum()))
                for index, ch in enumerate(channels)
            ]
            cx, cy = centroids[label]
            descriptor = np.asarray(
                [
                    float(cx / max(1, raw.shape[1] - 1)),
                    float(cy / max(1, raw.shape[0] - 1)),
                    area_ratio,
                    energy,
                    *means,
                    *stds,
                ],
                dtype=np.float32,
            )
            components.append({"descriptor": descriptor, "energy": energy})

    clean = normalize_map(clean, clean > 0) if np.any(clean > 0) else clean
    active = clean > 0
    mask_area = max(1, int(mask.sum()))
    active_area = float(active.sum() / mask_area)
    energy = float(clean.sum() / mask_area)
    edge_ratio = float(clean[edge].sum() / (clean.sum() + 1e-8)) if clean.sum() > 0 else 1.0
    highlight_ratio = float(clean[highlight].sum() / (clean.sum() + 1e-8)) if clean.sum() > 0 else 0.0

    mask_weights = mask.astype(np.float32)
    mask_weights /= float(mask_weights.sum()) + 1e-8
    active_weights = clean.astype(np.float32)
    if float(active_weights.sum()) > 1e-8:
        active_weights /= float(active_weights.sum())

    masked_hist = np.concatenate(
        [
            hist(l_chan[mask], mask_weights[mask], 12, (0.0, 1.0)),
            hist(a_chan[mask], mask_weights[mask], 12, (0.0, 1.0)),
            hist(b_chan[mask], mask_weights[mask], 12, (0.0, 1.0)),
            hist(s_chan[mask], mask_weights[mask], 12, (0.0, 1.0)),
            hist(h_chan[mask], mask_weights[mask], 12, (0.0, 1.0)),
        ]
    )
    masked_stats_values = []
    for channel in [l_chan, a_chan, b_chan, s_chan, v_chan]:
        mean, std = weighted_stats(channel[mask], mask_weights[mask])
        masked_stats_values.extend([mean, std])
    masked_feature = normalize_feature(np.concatenate([masked_hist, np.asarray(masked_stats_values, dtype=np.float32)]))

    region_values = []
    if float(active_weights.sum()) > 1e-8:
        for channel in [l_chan, a_chan, b_chan, s_chan, v_chan, raw, high]:
            mean, std = weighted_stats(channel.reshape(-1), active_weights.reshape(-1))
            region_values.extend([mean, std])
        yy, xx = np.mgrid[: clean.shape[0], : clean.shape[1]]
        x_norm = xx.astype(np.float32) / max(1, clean.shape[1] - 1)
        y_norm = yy.astype(np.float32) / max(1, clean.shape[0] - 1)
        cx, sx = weighted_stats(x_norm.reshape(-1), active_weights.reshape(-1))
        cy, sy = weighted_stats(y_norm.reshape(-1), active_weights.reshape(-1))
        region_values.extend([cx, cy, sx, sy, active_area, energy, len(components), edge_ratio, highlight_ratio])
    else:
        region_values = [0.0] * (7 * 2 + 9)
    region_feature = normalize_feature(np.asarray(region_values, dtype=np.float32))

    quality = energy * np.sqrt(max(active_area, 0.0)) * max(0.0, 1.0 - edge_ratio) * max(0.0, 1.0 - highlight_ratio)
    return {
        "masked_hist": masked_feature,
        "region_stats": region_feature,
        "components": components,
        "meta": {
            "active_area": active_area,
            "edge_ratio": edge_ratio,
            "highlight_ratio": highlight_ratio,
            "energy": energy,
            "component_count": float(len(components)),
            "quality": float(quality),
        },
    }


def cosine_dist(features: np.ndarray) -> np.ndarray:
    sim = np.clip(features @ features.T, -1.0, 1.0)
    return (1.0 - sim).astype(np.float32)


def component_distance(a: list[dict[str, object]], b: list[dict[str, object]]) -> float:
    if not a or not b:
        return 1.0
    desc_a = np.stack([item["descriptor"] for item in a], axis=0).astype(np.float32)
    desc_b = np.stack([item["descriptor"] for item in b], axis=0).astype(np.float32)
    color_a = desc_a[:, 4:14]
    color_b = desc_b[:, 4:14]
    pos_a = desc_a[:, 0:2]
    pos_b = desc_b[:, 0:2]
    area_a = desc_a[:, 2:4]
    area_b = desc_b[:, 2:4]
    color = np.linalg.norm(color_a[:, None, :] - color_b[None, :, :], axis=2)
    pos = np.linalg.norm(pos_a[:, None, :] - pos_b[None, :, :], axis=2)
    area = np.linalg.norm(area_a[:, None, :] - area_b[None, :, :], axis=2)
    pair = color + 0.20 * pos + 2.0 * area
    forward = float(pair.min(axis=1).mean())
    backward = float(pair.min(axis=0).mean())
    return min(1.5, 0.5 * (forward + backward))


def component_dist_matrix(region_payloads: list[dict[str, object]]) -> np.ndarray:
    n = len(region_payloads)
    dist = np.zeros((n, n), dtype=np.float32)
    comps = [payload["components"] for payload in region_payloads]
    for i in range(n):
        for j in range(i + 1, n):
            value = component_distance(comps[i], comps[j])
            dist[i, j] = value
            dist[j, i] = value
    return dist


def dataset_gates(metas: list[dict[str, float]], percentile: float) -> np.ndarray:
    qualities = np.asarray([float(meta["quality"]) for meta in metas], dtype=np.float32)
    if percentile <= 0:
        gates = (qualities > 0).astype(np.float32)
    else:
        threshold = float(np.percentile(qualities, percentile))
        gates = (qualities >= threshold).astype(np.float32)
    component_counts = np.asarray([float(meta["component_count"]) for meta in metas], dtype=np.float32)
    gates *= (component_counts > 0).astype(np.float32)
    return gates


def candidate_refine_fusion(hfa_norm: np.ndarray, color_norm: np.ndarray, gates: np.ndarray, alpha: float, topk: int) -> np.ndarray:
    n = hfa_norm.shape[0]
    pair_gate = np.sqrt(np.maximum(gates[:, None] * gates[None, :], 0.0)).astype(np.float32)
    if topk <= 0:
        return hfa_norm + float(alpha) * pair_gate * color_norm
    fused = hfa_norm.copy()
    for i in range(n):
        order = np.argsort(hfa_norm[i])
        order = order[order != i]
        candidates = order[: min(topk, len(order))]
        gated_color = pair_gate[i, candidates] * color_norm[i, candidates]
        fused[i, candidates] = hfa_norm[i, candidates] + float(alpha) * gated_color
        non_candidates = np.ones(n, dtype=bool)
        non_candidates[i] = False
        non_candidates[candidates] = False
        fused[i, non_candidates] = hfa_norm[i, non_candidates] + float(alpha)
        fused[i, i] = 0.0
    return fused


def metric_row(method: str, color_scheme: str, gate_percentile: object, topk: object, alpha: object, metrics: dict[str, float]) -> dict[str, object]:
    return {
        "method": method,
        "color_scheme": color_scheme,
        "gate_percentile": gate_percentile,
        "candidate_topk": topk,
        "alpha": alpha,
        "mAP": metrics["mAP"] * 100.0,
        "rank1": metrics["rank1"] * 100.0,
        "rank5": metrics["rank5"] * 100.0,
        "rank10": metrics["rank10"] * 100.0,
        "mINP": metrics["mINP"] * 100.0,
        "valid_queries": metrics["valid_queries"],
    }


def main() -> None:
    args = parse_args()
    payload, records = records_for_split(args.manifest, args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hfa_dist, pids = extract_model_features(args, payload, records)
    hfa_norm = row_normalize_dist(hfa_dist)
    hfa_metrics, _ = compute_self_removal_metrics(hfa_dist, pids, records=records)

    region_payloads = [ccr_regions_for_record(record, args) for record in records]
    metas = [payload_item["meta"] for payload_item in region_payloads]
    schemes = [item for item in args.schemes.replace(" ", ",").split(",") if item]
    alphas = [float(item) for item in args.alphas.replace(" ", ",").split(",") if item]
    gate_percentiles = [float(item) for item in args.gate_percentiles.replace(" ", ",").split(",") if item]
    candidate_topks = [int(item) for item in args.candidate_topks.replace(" ", ",").split(",") if item]

    rows: list[dict[str, object]] = [metric_row("HFA baseline", "", "", "", 0.0, hfa_metrics)]
    scheme_matrices: dict[str, np.ndarray] = {}
    for scheme in schemes:
        if scheme == "masked_hist":
            features = np.stack([item["masked_hist"] for item in region_payloads], axis=0)
            color_dist = cosine_dist(features)
        elif scheme == "region_stats":
            features = np.stack([item["region_stats"] for item in region_payloads], axis=0)
            color_dist = cosine_dist(features)
        elif scheme == "component_match":
            color_dist = component_dist_matrix(region_payloads)
        else:
            raise ValueError(f"Unknown color scheme: {scheme}")
        color_norm = row_normalize_dist(color_dist)
        scheme_matrices[scheme] = color_norm
        color_metrics, _ = compute_self_removal_metrics(color_dist, pids, records=None)
        rows.append(metric_row("color-only", scheme, "", "", "", color_metrics))
        for gate_percentile in gate_percentiles:
            gates = dataset_gates(metas, gate_percentile)
            for topk in candidate_topks:
                for alpha in alphas:
                    fused = candidate_refine_fusion(hfa_norm, color_norm, gates, alpha, topk)
                    metrics, _ = compute_self_removal_metrics(fused, pids, records=None)
                    rows.append(metric_row("HFA + region CCR", scheme, gate_percentile, topk, alpha, metrics))

    write_tsv(args.out_dir / "ccr_region_fusion_summary.tsv", rows)
    meta_rows = []
    for record, meta in zip(records, metas):
        meta_rows.append({"pid": record["pid"], "path": record["path"], **meta})
    write_tsv(args.out_dir / "ccr_region_quality_rows.tsv", meta_rows)

    best_map = max(rows, key=lambda row: float(row["mAP"]))
    best_inp = max(rows, key=lambda row: float(row["mINP"]))
    qualities = np.asarray([float(meta["quality"]) for meta in metas], dtype=np.float32)
    result = {
        "protocol": payload.get("protocol", {}),
        "num_images": len(records),
        "num_ids": len(set(pids)),
        "weight": str(args.weight),
        "manifest": str(args.manifest),
        "mask_root": str(args.mask_root) if args.mask_root else "",
        "hfa_metrics": hfa_metrics,
        "quality_mean": float(qualities.mean()) if len(qualities) else 0.0,
        "quality_p50": float(np.percentile(qualities, 50)) if len(qualities) else 0.0,
        "quality_p70": float(np.percentile(qualities, 70)) if len(qualities) else 0.0,
        "quality_p85": float(np.percentile(qualities, 85)) if len(qualities) else 0.0,
        "best_mAP": best_map,
        "best_mINP": best_inp,
    }
    (args.out_dir / "ccr_region_fusion_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.save_matrices:
        np.save(args.out_dir / "hfa_dist.npy", hfa_dist)
        for scheme, matrix in scheme_matrices.items():
            np.save(args.out_dir / f"{scheme}_norm_dist.npy", matrix)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

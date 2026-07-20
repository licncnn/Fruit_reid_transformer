from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose highlight pollution in Wogan P4 blackhat pigment maps.")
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
    parser.add_argument("--pairs-per-id", type=int, default=3)
    parser.add_argument("--negatives-per-id", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=144)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--main-blackhat-kernel", type=int, default=15)
    parser.add_argument("--blackhat-kernels", default="9,15,21,31")
    parser.add_argument("--soft-inner-px", type=float, default=10.0)
    parser.add_argument("--highlight-percentile", type=float, default=90.0)
    parser.add_argument("--highlight-s-threshold", type=float, default=0.35)
    parser.add_argument("--highlight-grad-percentile", type=float, default=75.0)
    parser.add_argument("--rgb-high-threshold", type=float, default=0.72)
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


def load_eval_records(manifest: Path, split: str, repo_root: Path, remote_root: str) -> list[dict[str, str]]:
    payload = json.loads(resolve_path(manifest, repo_root, remote_root).read_text(encoding="utf-8"))
    eval_payload = payload["eval"]
    if isinstance(eval_payload, dict) and split in eval_payload:
        eval_payload = eval_payload[split]
    records: list[dict[str, str]] = []
    seen = set()
    for section in ("query", "gallery"):
        for item in eval_payload.get(section, []):
            path = resolve_path(item["path"], repo_root, remote_root)
            if not path.exists() or path in seen:
                continue
            seen.add(path)
            records.append({"pid": str(item["pid"]), "path": str(path), "section": section})
    return records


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


def odd_kernel(kernel: int, height: int, width: int) -> int:
    limit = max(3, min(height, width) - 1)
    if limit % 2 == 0:
        limit -= 1
    kernel = max(3, min(int(kernel), limit))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    lo = float(values.min())
    hi = float(values.max())
    return (values - lo) / max(hi - lo, 1e-6)


def p4_blackhat_dark(rgb: np.ndarray, kernel_size: int) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.uint8)
    l_channel = lab[:, :, 0]
    kernel = odd_kernel(kernel_size, l_channel.shape[0], l_channel.shape[1])
    closed = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8))
    blackhat = closed.astype(np.float32) - l_channel.astype(np.float32)
    return normalize_map(blackhat)


def percentile_inside(values: np.ndarray, inside: np.ndarray, percentile: float) -> float:
    subset = values[inside]
    if subset.size <= 0:
        subset = values.reshape(-1)
    return float(np.percentile(subset, percentile))


def dilate_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0


def build_highlight_masks(
    rgb: np.ndarray,
    inside: np.ndarray,
    percentile: float,
    s_threshold: float,
    grad_percentile: float,
    rgb_high_threshold: float,
) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[:, :, 0] / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(np.square(grad_x) + np.square(grad_y))
    rgb_float = rgb.astype(np.float32) / 255.0
    rgb_min = np.min(rgb_float, axis=2)

    v_thr = percentile_inside(val, inside, percentile)
    l_thr = percentile_inside(lightness, inside, percentile)
    g_thr = percentile_inside(grad, inside, grad_percentile)

    masks = {
        "highlight_v1_v_p90": (val >= v_thr) & inside,
        "highlight_v2_v_p90_s_low": (val >= v_thr) & (sat <= float(s_threshold)) & inside,
        "highlight_v3_l_p90_grad_high": (lightness >= l_thr) & (grad >= g_thr) & inside,
        "highlight_v4_rgb_high": (val >= v_thr) & (rgb_min >= float(rgb_high_threshold)) & inside,
    }
    return {name: dilate_bool(mask & inside, radius=1) & inside for name, mask in masks.items()}


def soft_inner_weight(mask: np.ndarray, soft_inner_px: float) -> np.ndarray:
    inside_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(inside_u8, cv2.DIST_L2, 5)
    weight = np.zeros(mask.shape, dtype=np.float32)
    if inside_u8.any():
        inner_weight = np.clip(dist / max(float(soft_inner_px), 1e-6), 0.30, 1.0)
        weight[mask] = inner_weight[mask]
    return weight


def region_masks(mask: np.ndarray, soft_inner_px: float) -> dict[str, np.ndarray]:
    inside_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(inside_u8, cv2.DIST_L2, 5)
    inner = mask & (dist > float(soft_inner_px))
    edge = mask & (~inner)
    return {
        "inside": mask,
        "inner": inner,
        "edge": edge,
        "outside": ~mask,
    }


def build_clean_variants(base: np.ndarray, highlight: np.ndarray, soft_weight: np.ndarray) -> dict[str, np.ndarray]:
    h_weight = (~highlight).astype(np.float32)
    return {
        "P4_blackhat": base.astype(np.float32),
        "P4_H_nohighlight": base.astype(np.float32) * h_weight,
        "P4_S_softinner": base.astype(np.float32) * soft_weight,
        "P4_HS_nohighlight_softinner": base.astype(np.float32) * h_weight * soft_weight,
    }


def feature_from_map(values: np.ndarray, grid: int = 16) -> np.ndarray:
    small = cv2.resize(values.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    vec = small.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def mass_ratio(values: np.ndarray, mask: np.ndarray) -> float:
    total = float(values.sum()) + 1e-8
    return float(values[mask].sum() / total)


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(values[mask].mean())


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.46) -> Image.Image:
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 24, 24), alpha: float = 0.50) -> Image.Image:
    out = rgb.astype(np.float32).copy()
    color_arr = np.asarray(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + color_arr * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def gray_view(values: np.ndarray) -> Image.Image:
    return Image.fromarray((normalize_map(values) * 255).astype(np.uint8), mode="L").convert("RGB")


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


def parse_kernel_list(raw: str) -> list[int]:
    kernels = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        kernels.append(int(part))
    return kernels or [9, 15, 21, 31]


def compute_record(
    item: dict[str, str],
    image_root: Path,
    mask_root: Path,
    resize: int,
    main_blackhat_kernel: int,
    kernel_sizes: list[int],
    soft_inner_px: float,
    highlight_percentile: float,
    highlight_s_threshold: float,
    highlight_grad_percentile: float,
    rgb_high_threshold: float,
) -> dict[str, object]:
    path = Path(item["path"])
    image = Image.open(path).convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    mask = read_mask(path, image.size, image_root, mask_root)
    regions = region_masks(mask, soft_inner_px)
    soft_weight = soft_inner_weight(mask, soft_inner_px)
    highlights = build_highlight_masks(
        rgb,
        regions["inside"],
        highlight_percentile,
        highlight_s_threshold,
        highlight_grad_percentile,
        rgb_high_threshold,
    )
    main_highlight = highlights["highlight_v2_v_p90_s_low"]
    p4 = p4_blackhat_dark(rgb, main_blackhat_kernel)
    variants = build_clean_variants(p4, main_highlight, soft_weight)
    kernels = {}
    for kernel_size in kernel_sizes:
        kernel_map = p4_blackhat_dark(rgb, kernel_size)
        kernels[f"P4_k{kernel_size}"] = kernel_map
        kernels[f"P4_H_k{kernel_size}"] = kernel_map * (~main_highlight).astype(np.float32)

    row: dict[str, object] = {
        **item,
        "rgb": rgb,
        "mask": mask,
        "regions": regions,
        "soft_weight": soft_weight,
        "highlights": highlights,
        "main_highlight": main_highlight,
        "p4": p4,
        "variants": variants,
        "kernels": kernels,
        "p4_inside_mean": masked_mean(p4, regions["inside"]),
        "p4_inner_mean": masked_mean(p4, regions["inner"]),
        "p4_highlight_ratio": mass_ratio(p4, main_highlight),
        "highlight_area_inside_ratio": float(main_highlight.sum() / max(int(regions["inside"].sum()), 1)),
    }
    for name, mask_item in highlights.items():
        row[f"{name}_area_inside_ratio"] = float(mask_item.sum() / max(int(regions["inside"].sum()), 1))
        row[f"{name}_p4_energy_ratio"] = mass_ratio(p4, mask_item)
    for name, values in variants.items():
        row[f"{name}_feature"] = feature_from_map(values)
        row[f"{name}_inner_ratio"] = mass_ratio(values, regions["inner"])
        row[f"{name}_edge_ratio"] = mass_ratio(values, regions["edge"])
        row[f"{name}_highlight_ratio"] = mass_ratio(values, main_highlight)
        row[f"{name}_outside_ratio"] = mass_ratio(values, regions["outside"])
    for name, values in kernels.items():
        row[f"{name}_feature"] = feature_from_map(values)
    return row


def forced_records(image_root: Path, force_pids: str, max_force_cases: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for pid in [part.strip() for part in force_pids.split(",") if part.strip()]:
        pid_dir = image_root / pid
        if not pid_dir.exists():
            continue
        for path in sorted(pid_dir.glob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            out.append({"pid": pid, "path": str(path), "section": "forced_darkspot"})
            if len([item for item in out if item["pid"] == pid]) >= max_force_cases:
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
                row: dict[str, object] = {
                    "pair_type": "same_id",
                    "pid_a": pid,
                    "pid_b": pid,
                    "path_a": a["path"],
                    "path_b": b["path"],
                }
                for name in metric_names:
                    row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
                rows.append(row)
        for offset in range(1, negatives_per_id + 1):
            neg_pid = pids[(pid_index + offset) % len(pids)]
            if neg_pid == pid or not by_pid[neg_pid] or not items:
                continue
            a = items[0]
            b = by_pid[neg_pid][0]
            row = {
                "pair_type": "different_id",
                "pid_a": pid,
                "pid_b": neg_pid,
                "path_a": a["path"],
                "path_b": b["path"],
            }
            for name in metric_names:
                row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
            rows.append(row)
    return rows


def summarize_similarity(pair_rows: list[dict[str, object]], metric_names: list[str], group_name: str = "all", anchor_paths: set[str] | None = None) -> list[dict[str, object]]:
    rows = pair_rows
    if anchor_paths is not None:
        rows = [row for row in pair_rows if str(row["path_a"]) in anchor_paths]
    out: list[dict[str, object]] = []
    for name in metric_names:
        same = np.asarray([float(row[name]) for row in rows if row["pair_type"] == "same_id"], dtype=np.float32)
        diff = np.asarray([float(row[name]) for row in rows if row["pair_type"] == "different_id"], dtype=np.float32)
        out.append(
            {
                "group": group_name,
                "map": name,
                "same_mean": f"{float(same.mean()):.6f}" if same.size else "",
                "same_std": f"{float(same.std(ddof=1)):.6f}" if same.size > 1 else "0.000000",
                "different_mean": f"{float(diff.mean()):.6f}" if diff.size else "",
                "different_std": f"{float(diff.std(ddof=1)):.6f}" if diff.size > 1 else "0.000000",
                "gap": f"{float(same.mean() - diff.mean()):.6f}" if same.size and diff.size else "",
                "same_n": int(same.size),
                "different_n": int(diff.size),
            }
        )
    return out


def choose_visual_items(computed: list[dict[str, object]], forced: list[dict[str, object]], sample_per_group: int) -> list[dict[str, object]]:
    chosen: list[dict[str, object]] = []
    seen = set()

    def add(items: list[dict[str, object]], group: str, limit: int) -> None:
        added = 0
        for item in items:
            key = str(item["path"])
            if key in seen:
                continue
            copy = dict(item)
            copy["visual_group"] = group
            chosen.append(copy)
            seen.add(key)
            added += 1
            if added >= limit:
                break

    add(forced, "forced_wogan_31_darkspot", len(forced))
    high_highlight = sorted(computed, key=lambda row: float(row["p4_highlight_ratio"]), reverse=True)
    high_pigment = sorted(computed, key=lambda row: float(row["p4_inside_mean"]), reverse=True)
    if computed:
        med_h = float(np.median([float(row["p4_highlight_ratio"]) for row in computed]))
        med_p = float(np.median([float(row["p4_inside_mean"]) for row in computed]))
        normal = sorted(
            computed,
            key=lambda row: abs(float(row["p4_highlight_ratio"]) - med_h) + abs(float(row["p4_inside_mean"]) - med_p),
        )
    else:
        normal = []
    add(high_highlight, "high_highlight", sample_per_group)
    add(high_pigment, "high_pigment", sample_per_group)
    add(normal, "normal", sample_per_group)
    return chosen


def draw_board(path: Path, items: list[dict[str, object]], columns: list[tuple[str, str]], cell: int) -> None:
    label_h = 30
    row_h = cell + label_h
    width = len(columns) * cell
    height = label_h + len(items) * row_h
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for col, (label, _) in enumerate(columns):
        draw.text((col * cell + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(items):
        y = label_h + row_idx * row_h
        title = f"{row_idx:02d} {item.get('visual_group', item.get('section', ''))} {item['pid']}"
        draw.text((5, y + 6), title[:50], fill=(0, 0, 0))
        rgb = item["rgb"]
        variants = item["variants"]
        highlights = item["highlights"]
        view_map = {
            "original": Image.fromarray(rgb, mode="RGB"),
            "p4": heat_overlay(rgb, item["p4"]),
            "highlight_v1": mask_overlay(rgb, highlights["highlight_v1_v_p90"]),
            "highlight_v2": mask_overlay(rgb, highlights["highlight_v2_v_p90_s_low"]),
            "highlight_v3": mask_overlay(rgb, highlights["highlight_v3_l_p90_grad_high"]),
            "highlight_v4": mask_overlay(rgb, highlights["highlight_v4_rgb_high"]),
            "p4_h": heat_overlay(rgb, variants["P4_H_nohighlight"]),
            "soft_inner": gray_view(item["soft_weight"]),
            "p4_s": heat_overlay(rgb, variants["P4_S_softinner"]),
            "p4_hs": heat_overlay(rgb, variants["P4_HS_nohighlight_softinner"]),
        }
        for col, (_, key) in enumerate(columns):
            sheet.paste(fit_cell(view_map[key], cell), (col * cell, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)


def mean_std_rows(rows: list[dict[str, object]], key_names: list[str], group_key: str, group_values: list[str]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for group_value in group_values:
        subset = [row for row in rows if row.get(group_key) == group_value]
        result: dict[str, object] = {group_key: group_value, "count": len(subset)}
        for key in key_names:
            vals = np.asarray([float(row[key]) for row in subset], dtype=np.float32)
            result[f"{key}_mean"] = f"{float(vals.mean()):.6f}" if vals.size else ""
            result[f"{key}_std"] = f"{float(vals.std(ddof=1)):.6f}" if vals.size > 1 else "0.000000"
        out.append(result)
    return out


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_path(args.image_root, repo_root, args.remote_root)
    mask_root = resolve_path(args.mask_root, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_sizes = parse_kernel_list(args.blackhat_kernels)

    records = load_eval_records(args.manifest, args.split, repo_root, args.remote_root)
    computed: list[dict[str, object]] = []
    by_pid: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in records:
        row = compute_record(
            item,
            image_root,
            mask_root,
            args.resize,
            args.main_blackhat_kernel,
            kernel_sizes,
            args.soft_inner_px,
            args.highlight_percentile,
            args.highlight_s_threshold,
            args.highlight_grad_percentile,
            args.rgb_high_threshold,
        )
        computed.append(row)
        by_pid[str(item["pid"])].append(row)

    forced_items = []
    for item in forced_records(image_root, args.force_pids, args.max_force_cases):
        if Path(item["path"]).exists():
            forced_items.append(
                compute_record(
                    item,
                    image_root,
                    mask_root,
                    args.resize,
                    args.main_blackhat_kernel,
                    kernel_sizes,
                    args.soft_inner_px,
                    args.highlight_percentile,
                    args.highlight_s_threshold,
                    args.highlight_grad_percentile,
                    args.rgb_high_threshold,
                )
            )

    variant_names = ["P4_blackhat", "P4_H_nohighlight", "P4_S_softinner", "P4_HS_nohighlight_softinner"]
    kernel_metric_names = []
    for kernel_size in kernel_sizes:
        kernel_metric_names.extend([f"P4_k{kernel_size}", f"P4_H_k{kernel_size}"])
    metric_names = variant_names + kernel_metric_names
    pair_rows = build_pair_rows(by_pid, metric_names, args.pairs_per_id, args.negatives_per_id)

    similarity_rows = summarize_similarity(pair_rows, variant_names, group_name="all")
    kernel_similarity_rows = summarize_similarity(pair_rows, kernel_metric_names, group_name="all")

    image_metric_rows: list[dict[str, object]] = []
    for item in computed:
        row: dict[str, object] = {
            "pid": item["pid"],
            "path": item["path"],
            "section": item["section"],
            "p4_inside_mean": f"{float(item['p4_inside_mean']):.6f}",
            "p4_inner_mean": f"{float(item['p4_inner_mean']):.6f}",
            "p4_highlight_ratio": f"{float(item['p4_highlight_ratio']):.6f}",
            "highlight_area_inside_ratio": f"{float(item['highlight_area_inside_ratio']):.6f}",
        }
        for name in item["highlights"]:
            row[f"{name}_area_inside_ratio"] = f"{float(item[f'{name}_area_inside_ratio']):.6f}"
            row[f"{name}_p4_energy_ratio"] = f"{float(item[f'{name}_p4_energy_ratio']):.6f}"
        for name in variant_names:
            for region in ("inner", "edge", "highlight", "outside"):
                row[f"{name}_{region}_ratio"] = f"{float(item[f'{name}_{region}_ratio']):.6f}"
        image_metric_rows.append(row)

    highlight_summary_input = []
    for item in computed:
        for name in item["highlights"]:
            highlight_summary_input.append(
                {
                    "highlight_mask": name,
                    "area_inside_ratio": float(item[f"{name}_area_inside_ratio"]),
                    "p4_energy_ratio": float(item[f"{name}_p4_energy_ratio"]),
                }
            )
    highlight_summary_rows = mean_std_rows(
        highlight_summary_input,
        ["area_inside_ratio", "p4_energy_ratio"],
        "highlight_mask",
        [
            "highlight_v1_v_p90",
            "highlight_v2_v_p90_s_low",
            "highlight_v3_l_p90_grad_high",
            "highlight_v4_rgb_high",
        ],
    )

    overlap_rows: list[dict[str, object]] = []
    for name in variant_names:
        row: dict[str, object] = {"map": name}
        for region in ("inner", "edge", "highlight", "outside"):
            vals = np.asarray([float(item[f"{name}_{region}_ratio"]) for item in computed], dtype=np.float32)
            row[f"{region}_ratio_mean"] = f"{float(vals.mean()):.6f}"
            row[f"{region}_ratio_std"] = f"{float(vals.std(ddof=1)) if vals.size > 1 else 0.0:.6f}"
        overlap_rows.append(row)

    p4_highlight_values = np.asarray([float(item["p4_highlight_ratio"]) for item in computed], dtype=np.float32)
    p4_inside_values = np.asarray([float(item["p4_inside_mean"]) for item in computed], dtype=np.float32)
    group_paths = {
        "high_pigment": {
            str(item["path"])
            for item in computed
            if float(item["p4_inside_mean"]) >= float(np.percentile(p4_inside_values, 70))
        },
        "low_pigment": {
            str(item["path"])
            for item in computed
            if float(item["p4_inside_mean"]) <= float(np.percentile(p4_inside_values, 30))
        },
        "high_highlight": {
            str(item["path"])
            for item in computed
            if float(item["p4_highlight_ratio"]) >= float(np.percentile(p4_highlight_values, 70))
        },
        "low_highlight": {
            str(item["path"])
            for item in computed
            if float(item["p4_highlight_ratio"]) <= float(np.percentile(p4_highlight_values, 30))
        },
    }
    grouped_similarity_rows = summarize_similarity(pair_rows, variant_names, group_name="all")
    for group_name, paths in group_paths.items():
        grouped_similarity_rows.extend(summarize_similarity(pair_rows, variant_names, group_name=group_name, anchor_paths=paths))

    visual_items = choose_visual_items(computed, forced_items, args.sample_per_group)
    visual_case_rows = [
        {
            "visual_group": item.get("visual_group", item.get("section", "")),
            "pid": item["pid"],
            "path": item["path"],
            "p4_inside_mean": f"{float(item['p4_inside_mean']):.6f}",
            "p4_highlight_ratio": f"{float(item['p4_highlight_ratio']):.6f}",
        }
        for item in visual_items
    ]

    write_tsv(out_dir / "wogan_stage46_image_metrics.tsv", image_metric_rows)
    write_tsv(out_dir / "wogan_stage46_highlight_mask_summary.tsv", highlight_summary_rows)
    write_tsv(out_dir / "wogan_stage46_variant_overlap_summary.tsv", overlap_rows)
    write_tsv(out_dir / "wogan_stage46_similarity_summary.tsv", similarity_rows)
    write_tsv(out_dir / "wogan_stage46_grouped_similarity_summary.tsv", grouped_similarity_rows)
    write_tsv(out_dir / "wogan_stage46_kernel_similarity_summary.tsv", kernel_similarity_rows)
    write_tsv(out_dir / "wogan_stage46_pair_rows.tsv", pair_rows)
    write_tsv(out_dir / "wogan_stage46_visual_cases.tsv", visual_case_rows)

    draw_board(
        out_dir / "wogan31_highlight_darkspot_board.jpg",
        [item for item in visual_items if item.get("visual_group") == "forced_wogan_31_darkspot"] or forced_items,
        [
            ("Original", "original"),
            ("P4", "p4"),
            ("HL-v1", "highlight_v1"),
            ("HL-v2", "highlight_v2"),
            ("HL-v3", "highlight_v3"),
            ("HL-v4", "highlight_v4"),
            ("P4-H", "p4_h"),
            ("SoftInner", "soft_inner"),
            ("P4-HS", "p4_hs"),
        ],
        args.image_size,
    )
    draw_board(
        out_dir / "wogan_highlight_mask_quality_board.jpg",
        visual_items[: len(forced_items) + args.sample_per_group],
        [
            ("Original", "original"),
            ("P4", "p4"),
            ("HL-v1", "highlight_v1"),
            ("HL-v2", "highlight_v2"),
            ("HL-v3", "highlight_v3"),
            ("HL-v4", "highlight_v4"),
            ("P4-H", "p4_h"),
        ],
        args.image_size,
    )
    draw_board(
        out_dir / "wogan_p4_clean_variants_board.jpg",
        visual_items,
        [
            ("Original", "original"),
            ("P4", "p4"),
            ("HL-v2", "highlight_v2"),
            ("P4-H", "p4_h"),
            ("SoftInner", "soft_inner"),
            ("P4-S", "p4_s"),
            ("P4-HS", "p4_hs"),
        ],
        args.image_size,
    )

    report = {
        "num_eval_images": len(computed),
        "num_forced_images": len(forced_items),
        "num_pairs": len(pair_rows),
        "mask_root": str(mask_root),
        "main_highlight": "highlight_v2_v_p90_s_low",
        "outputs": {
            "wogan31_board": str(out_dir / "wogan31_highlight_darkspot_board.jpg"),
            "highlight_board": str(out_dir / "wogan_highlight_mask_quality_board.jpg"),
            "clean_variants_board": str(out_dir / "wogan_p4_clean_variants_board.jpg"),
            "highlight_summary": str(out_dir / "wogan_stage46_highlight_mask_summary.tsv"),
            "overlap_summary": str(out_dir / "wogan_stage46_variant_overlap_summary.tsv"),
            "similarity_summary": str(out_dir / "wogan_stage46_similarity_summary.tsv"),
            "grouped_similarity": str(out_dir / "wogan_stage46_grouped_similarity_summary.tsv"),
            "kernel_similarity": str(out_dir / "wogan_stage46_kernel_similarity_summary.tsv"),
            "image_metrics": str(out_dir / "wogan_stage46_image_metrics.tsv"),
        },
    }
    (out_dir / "wogan_stage46_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

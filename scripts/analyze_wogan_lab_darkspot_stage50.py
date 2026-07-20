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
    parser = argparse.ArgumentParser(description="Stage50 Lab dark/color anomaly diagnostics for Wogan.")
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
    parser.add_argument("--blur-kernel", type=int, default=31)
    parser.add_argument("--top-ratio", type=float, default=0.10)
    parser.add_argument("--min-component-area-ratio", type=float, default=0.001)
    parser.add_argument("--max-component-area-ratio", type=float, default=0.20)
    parser.add_argument("--closing-kernel", type=int, default=5)
    parser.add_argument("--edge-start-px", type=float, default=2.0)
    parser.add_argument("--edge-full-px", type=float, default=14.0)
    parser.add_argument("--highlight-percentile", type=float, default=90.0)
    parser.add_argument("--highlight-s-threshold", type=float, default=0.35)
    parser.add_argument("--hf-low-percentile", type=float, default=70.0)
    parser.add_argument("--hf-high-percentile", type=float, default=95.0)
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
            if not path.exists() or str(path) in seen:
                continue
            seen.add(str(path))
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


def non_hf_weight(hf: np.ndarray, mask: np.ndarray, low_p: float, high_p: float) -> np.ndarray:
    low = percentile_inside(hf, mask, low_p)
    high = percentile_inside(hf, mask, high_p)
    ramp = np.clip((hf - low) / max(high - low, 1e-6), 0.0, 1.0)
    return (1.0 - ramp).astype(np.float32) * mask.astype(np.float32)


def highlight_mask(rgb: np.ndarray, mask: np.ndarray, percentile: float, s_threshold: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    thresh = percentile_inside(val, mask, percentile)
    high = (val >= thresh) & (sat <= float(s_threshold)) & mask
    high = cv2.dilate(high.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return high & mask


def edge_weight(mask: np.ndarray, start_px: float, full_px: float) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    span = max(float(full_px) - float(start_px), 1e-6)
    weight = np.clip((dist - float(start_px)) / span, 0.0, 1.0)
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = weight[mask]
    return out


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
        return out, {"component_count": 0, "kept_component_count": 0, "kept_area_ratio": 0.0}
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    binary = (values >= threshold) & valid
    if closing_kernel > 1:
        kernel = odd_kernel(closing_kernel, values.shape[0], values.shape[1])
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8)) > 0
        binary &= valid
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    min_area = max(1, int(round(valid_count * float(min_area_ratio))))
    max_area = max(min_area, int(round(valid_count * float(max_area_ratio))))
    keep = np.zeros(values.shape, dtype=bool)
    kept_areas = []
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
    }


def build_variant_maps(
    rgb: np.ndarray,
    mask: np.ndarray,
    blur_kernel: int,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
    edge_start_px: float,
    edge_full_px: float,
    highlight_percentile: float,
    highlight_s_threshold: float,
    hf_low_percentile: float,
    hf_high_percentile: float,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float | int]]]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    base = mask_aware_lab_base(lab, mask, blur_kernel)
    l = lab[:, :, 0] / 255.0
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0
    l_base = base[:, :, 0] / 255.0
    a_base = base[:, :, 1] / 255.0
    b_base = base[:, :, 2] / 255.0

    hf = high_frequency_map(rgb, mask)
    highlight = highlight_mask(rgb, mask, highlight_percentile, highlight_s_threshold)
    valid = mask & (~highlight)
    w_non_hf = non_hf_weight(hf, mask, hf_low_percentile, hf_high_percentile)
    w_edge = edge_weight(mask, edge_start_px, edge_full_px)

    ab = normalize_map(np.sqrt(np.square(a - a_base) + np.square(b - b_base)), mask)
    dark = normalize_map(np.maximum(l_base - l, 0.0), mask)
    light_abs = normalize_map(np.abs(l - l_base), mask)
    color = normalize_map(ab + 0.30 * light_abs, mask)
    gate = np.sqrt(np.maximum(color, 0.0) * np.maximum(dark, 0.0))

    raw_maps = {
        "C4_color": color * w_non_hf * w_edge,
        "C4_darkL": dark * w_edge,
        "C4_ab_only": ab * w_edge,
        "C4_color_dark_gate": gate * w_non_hf * w_edge,
        "C4_darkL_nonHF": dark * w_non_hf * w_edge,
    }
    maps: dict[str, np.ndarray] = {"HF_laplacian": hf}
    stats: dict[str, dict[str, float | int]] = {}
    for name, values in raw_maps.items():
        clean = normalize_map(values * valid.astype(np.float32), valid) * valid.astype(np.float32)
        filtered, stat = component_filtered_map(clean, valid, top_ratio, min_area_ratio, max_area_ratio, closing_kernel)
        maps[name] = filtered
        stats[name] = stat
    return maps, stats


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


def binary_mask(values: np.ndarray, valid: np.ndarray, top_ratio: float) -> np.ndarray:
    if not valid.any():
        return np.zeros(values.shape, dtype=bool)
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    return (values >= threshold) & valid


def overlap_ratio(values: np.ndarray, reference: np.ndarray, valid: np.ndarray, top_ratio: float) -> float:
    src = binary_mask(values, valid, top_ratio)
    ref = binary_mask(reference, valid, top_ratio)
    if not src.any():
        return 0.0
    return float((src & ref).sum() / max(int(src.sum()), 1))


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
    args: argparse.Namespace,
) -> dict[str, object]:
    path = Path(item["path"])
    image = Image.open(path).convert("RGB").resize((args.resize, args.resize), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    mask = read_mask(path, image.size, image_root, mask_root)
    maps, stats = build_variant_maps(
        rgb,
        mask,
        args.blur_kernel,
        args.top_ratio,
        args.min_component_area_ratio,
        args.max_component_area_ratio,
        args.closing_kernel,
        args.edge_start_px,
        args.edge_full_px,
        args.highlight_percentile,
        args.highlight_s_threshold,
        args.hf_low_percentile,
        args.hf_high_percentile,
    )
    row: dict[str, object] = {**item, "rgb": rgb, "mask": mask, "maps": maps, "stats": stats}
    for name, values in maps.items():
        row[f"{name}_feature"] = feature_from_map(values)
        row[f"{name}_energy_mean"] = float(values[mask].mean()) if mask.any() else 0.0
        row[f"{name}_active_area_ratio"] = float(((values > 0) & mask).sum() / max(int(mask.sum()), 1))
        row[f"{name}_hf_overlap"] = overlap_ratio(values, maps["HF_laplacian"], mask, args.top_ratio)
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
                a, b = items[idx], items[idx + 1]
                row = {"pair_type": "same_id", "pid_a": pid, "pid_b": pid, "path_a": a["path"], "path_b": b["path"]}
                for name in metric_names:
                    row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
                rows.append(row)
        for offset in range(1, negatives_per_id + 1):
            neg_pid = pids[(pid_index + offset) % len(pids)]
            if neg_pid == pid or not by_pid[neg_pid] or not items:
                continue
            a, b = items[0], by_pid[neg_pid][0]
            row = {"pair_type": "different_id", "pid_a": pid, "pid_b": neg_pid, "path_a": a["path"], "path_b": b["path"]}
            for name in metric_names:
                row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
            rows.append(row)
    return rows


def summarize_similarity(pair_rows: list[dict[str, object]], metric_names: list[str]) -> list[dict[str, object]]:
    out = []
    for name in metric_names:
        same = np.asarray([float(row[name]) for row in pair_rows if row["pair_type"] == "same_id"], dtype=np.float32)
        diff = np.asarray([float(row[name]) for row in pair_rows if row["pair_type"] == "different_id"], dtype=np.float32)
        out.append(
            {
                "map": name,
                "same_mean": f"{float(same.mean()):.6f}" if same.size else "",
                "different_mean": f"{float(diff.mean()):.6f}" if diff.size else "",
                "gap": f"{float(same.mean() - diff.mean()):.6f}" if same.size and diff.size else "",
                "same_n": int(same.size),
                "different_n": int(diff.size),
            }
        )
    return out


def select_visual_items(computed: list[dict[str, object]], forced: list[dict[str, object]], metric_names: list[str], sample_per_group: int) -> list[dict[str, object]]:
    selected = []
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

    add(forced, "wogan31", len(forced))
    add(sorted(computed, key=lambda row: float(row["C4_darkL_energy_mean"]), reverse=True), "high_darkL", sample_per_group)
    add(sorted(computed, key=lambda row: float(row["C4_color_dark_gate_energy_mean"]), reverse=True), "high_color_dark_gate", sample_per_group)
    add(sorted(computed, key=lambda row: float(row["C4_ab_only_energy_mean"]), reverse=True), "high_ab", sample_per_group)
    return selected


def draw_board(path: Path, items: list[dict[str, object]], cell: int) -> None:
    columns = [
        ("Original", "original"),
        ("HF", "HF_laplacian"),
        ("color", "C4_color"),
        ("darkL", "C4_darkL"),
        ("ab-only", "C4_ab_only"),
        ("color*dark", "C4_color_dark_gate"),
        ("darkL nonHF", "C4_darkL_nonHF"),
        ("dark overlay", "C4_darkL_overlay"),
        ("gate overlay", "C4_color_dark_gate_overlay"),
    ]
    label_h = 30
    row_h = cell + label_h
    sheet = Image.new("RGB", (len(columns) * cell, label_h + len(items) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, _) in enumerate(columns):
        draw.text((idx * cell + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(items):
        y = label_h + row_idx * row_h
        draw.text((5, y + 6), f"{row_idx:02d} {item.get('visual_group', '')} {item['pid']}"[:50], fill=(0, 0, 0))
        rgb = item["rgb"]
        maps = item["maps"]
        views = {
            "original": Image.fromarray(rgb, mode="RGB"),
            "C4_darkL_overlay": mask_overlay(rgb, maps["C4_darkL"] > 0),
            "C4_color_dark_gate_overlay": mask_overlay(rgb, maps["C4_color_dark_gate"] > 0),
        }
        for name in ("HF_laplacian", "C4_color", "C4_darkL", "C4_ab_only", "C4_color_dark_gate", "C4_darkL_nonHF"):
            views[name] = heat_overlay(rgb, maps[name])
        for col_idx, (_, key) in enumerate(columns):
            sheet.paste(fit_cell(views[key], cell), (col_idx * cell, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_path(args.image_root, repo_root, args.remote_root)
    mask_root = resolve_path(args.mask_root, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_eval_records(args.manifest, args.split, repo_root, args.remote_root)
    computed = []
    by_pid: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in records:
        row = compute_record(item, image_root, mask_root, args)
        computed.append(row)
        by_pid[str(item["pid"])].append(row)
    forced = [compute_record(item, image_root, mask_root, args) for item in forced_records(image_root, args.force_pids, args.max_force_cases)]

    metric_names = ["HF_laplacian", "C4_color", "C4_darkL", "C4_ab_only", "C4_color_dark_gate", "C4_darkL_nonHF"]
    pair_rows = build_pair_rows(by_pid, metric_names, args.pairs_per_id, args.negatives_per_id)
    summary_rows = summarize_similarity(pair_rows, metric_names)
    quality_rows = []
    for name in metric_names:
        quality_rows.append(
            {
                "map": name,
                "energy_mean": f"{float(np.mean([float(row[f'{name}_energy_mean']) for row in computed])):.6f}",
                "active_area": f"{float(np.mean([float(row[f'{name}_active_area_ratio']) for row in computed])):.6f}",
                "hf_overlap": f"{float(np.mean([float(row[f'{name}_hf_overlap']) for row in computed])):.6f}",
            }
        )
    visual_items = select_visual_items(computed, forced, metric_names, args.sample_per_group)
    visual_rows = [
        {
            "visual_group": item.get("visual_group", ""),
            "pid": item["pid"],
            "path": item["path"],
            "darkL_energy": f"{float(item['C4_darkL_energy_mean']):.6f}",
            "gate_energy": f"{float(item['C4_color_dark_gate_energy_mean']):.6f}",
        }
        for item in visual_items
    ]
    write_tsv(out_dir / "wogan_stage50_darkspot_similarity.tsv", summary_rows)
    write_tsv(out_dir / "wogan_stage50_darkspot_quality.tsv", quality_rows)
    write_tsv(out_dir / "wogan_stage50_darkspot_visual_cases.tsv", visual_rows)
    write_tsv(out_dir / "wogan_stage50_darkspot_pair_rows.tsv", pair_rows)
    draw_board(out_dir / "wogan_stage50_darkspot_variant_board.jpg", visual_items, args.image_size)
    draw_board(
        out_dir / "wogan31_stage50_darkspot_variant_board.jpg",
        [item for item in visual_items if item.get("visual_group") == "wogan31"] or forced,
        args.image_size,
    )
    report = {
        "num_eval_images": len(computed),
        "num_pairs": len(pair_rows),
        "outputs": {
            "wogan31_board": str(out_dir / "wogan31_stage50_darkspot_variant_board.jpg"),
            "visual_board": str(out_dir / "wogan_stage50_darkspot_variant_board.jpg"),
            "similarity": str(out_dir / "wogan_stage50_darkspot_similarity.tsv"),
            "quality": str(out_dir / "wogan_stage50_darkspot_quality.tsv"),
        },
    }
    (out_dir / "wogan_stage50_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

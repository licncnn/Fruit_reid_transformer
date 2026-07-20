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
    parser = argparse.ArgumentParser(description="Diagnose SAM-constrained Lab/HSV low-mid frequency color anomalies for Wogan.")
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
    parser.add_argument("--main-blur-kernel", type=int, default=35)
    parser.add_argument("--blur-kernels", default="25,35,45")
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


def parse_ints(raw: str) -> list[int]:
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out or [25, 35, 45]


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


def p4_blackhat_dark(rgb: np.ndarray, kernel_size: int, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.uint8)
    l_channel = lab[:, :, 0]
    kernel = odd_kernel(kernel_size, l_channel.shape[0], l_channel.shape[1])
    closed = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8))
    blackhat = closed.astype(np.float32) - l_channel.astype(np.float32)
    return normalize_map(blackhat, mask) * mask.astype(np.float32)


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
    weight = 1.0 - ramp
    return weight.astype(np.float32) * mask.astype(np.float32)


def highlight_mask(rgb: np.ndarray, mask: np.ndarray, percentile: float, s_threshold: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    v_thr = percentile_inside(val, mask, percentile)
    high = (val >= v_thr) & (sat <= float(s_threshold)) & mask
    high = cv2.dilate(high.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return high & mask


def lab_color_maps(
    rgb: np.ndarray,
    mask: np.ndarray,
    blur_kernel: int,
    l_weight: float,
    edge_start_px: float,
    edge_full_px: float,
    hf_low_percentile: float,
    hf_high_percentile: float,
    highlight: np.ndarray,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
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

    c1_raw = np.sqrt(np.square(a - a_base) + np.square(b - b_base))
    l_abs = np.abs(l - l_base)
    c1 = normalize_map(c1_raw, mask) * mask.astype(np.float32)
    c2 = normalize_map(c1 + float(l_weight) * normalize_map(l_abs, mask), mask) * mask.astype(np.float32)
    hf = high_frequency_map(rgb, mask)
    w_non_hf = non_hf_weight(hf, mask, hf_low_percentile, hf_high_percentile)
    w_inner = edge_relaxation_weight(mask, edge_start_px, edge_full_px)
    valid = mask & (~highlight)
    c3 = c2 * w_non_hf * w_inner * valid.astype(np.float32)
    c3 = normalize_map(c3, valid) * valid.astype(np.float32)

    c4, component_stats = component_filtered_map(
        c3,
        valid,
        top_ratio,
        min_area_ratio,
        max_area_ratio,
        closing_kernel,
    )
    maps = {
        "C1_lab_ab": c1,
        "C2_lab_ab_L": c2,
        "C3_nonhf_color": c3,
        "C4_nonhf_color_cc": c4,
        "HF_laplacian": hf,
        "W_nonHF": w_non_hf,
        "W_inner": w_inner,
    }
    return maps, component_stats


def edge_relaxation_weight(mask: np.ndarray, edge_start_px: float, edge_full_px: float) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.zeros(mask.shape, dtype=np.float32)
    span = max(float(edge_full_px) - float(edge_start_px), 1e-6)
    inside_weight = np.clip((dist - float(edge_start_px)) / span, 0.0, 1.0)
    weight[mask] = inside_weight[mask]
    return weight


def component_filtered_map(
    values: np.ndarray,
    valid: np.ndarray,
    top_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
    closing_kernel: int,
) -> tuple[np.ndarray, dict[str, object]]:
    out = np.zeros(values.shape, dtype=np.float32)
    valid_count = int(valid.sum())
    if valid_count <= 0:
        return out, {
            "component_count": 0,
            "kept_component_count": 0,
            "kept_area_ratio": 0.0,
            "mean_kept_area_ratio": 0.0,
        }
    threshold = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    binary = (values >= threshold) & valid
    if closing_kernel > 1:
        kernel = odd_kernel(closing_kernel, values.shape[0], values.shape[1])
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8)) > 0
        binary &= valid
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    min_area = max(1, int(round(valid_count * float(min_area_ratio))))
    max_area = max(min_area, int(round(valid_count * float(max_area_ratio))))
    kept_areas = []
    keep = np.zeros(values.shape, dtype=bool)
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            keep |= labels == label
            kept_areas.append(area)
    out[keep] = values[keep]
    out = normalize_map(out, keep) * keep.astype(np.float32) if keep.any() else out
    return out, {
        "component_count": int(max(labels_count - 1, 0)),
        "kept_component_count": int(len(kept_areas)),
        "kept_area_ratio": float(sum(kept_areas) / max(valid_count, 1)),
        "mean_kept_area_ratio": float(np.mean(kept_areas) / max(valid_count, 1)) if kept_areas else 0.0,
    }


def mass_ratio(values: np.ndarray, mask: np.ndarray) -> float:
    total = float(values.sum()) + 1e-8
    return float(values[mask].sum() / total)


def binary_overlap(values: np.ndarray, reference: np.ndarray, valid: np.ndarray, top_ratio: float) -> tuple[float, float]:
    if not valid.any():
        return 0.0, 1.0
    v_thr = float(np.percentile(values[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    r_thr = float(np.percentile(reference[valid], max(0.0, min(100.0, 100.0 * (1.0 - top_ratio)))))
    v_bin = (values >= v_thr) & valid
    r_bin = (reference >= r_thr) & valid
    if not v_bin.any():
        return 0.0, 1.0
    overlap = float((v_bin & r_bin).sum() / max(int(v_bin.sum()), 1))
    return overlap, 1.0 - overlap


def feature_from_map(values: np.ndarray, grid: int = 16) -> np.ndarray:
    small = cv2.resize(values.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    vec = small.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.46) -> Image.Image:
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (35, 210, 80), alpha: float = 0.48) -> Image.Image:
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


def compute_record(
    item: dict[str, str],
    image_root: Path,
    mask_root: Path,
    resize: int,
    main_blur_kernel: int,
    blur_kernels: list[int],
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
) -> dict[str, object]:
    path = Path(item["path"])
    image = Image.open(path).convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    mask = read_mask(path, image.size, image_root, mask_root)
    highlight = highlight_mask(rgb, mask, highlight_percentile, highlight_s_threshold)
    p4 = p4_blackhat_dark(rgb, blackhat_kernel, mask)
    maps, component_stats = lab_color_maps(
        rgb,
        mask,
        main_blur_kernel,
        l_weight,
        edge_start_px,
        edge_full_px,
        hf_low_percentile,
        hf_high_percentile,
        highlight,
        top_ratio,
        min_component_area_ratio,
        max_component_area_ratio,
        closing_kernel,
    )
    maps = {"C0_P4_k31": p4, **maps}
    scale_maps: dict[str, np.ndarray] = {}
    for kernel in blur_kernels:
        scale, _ = lab_color_maps(
            rgb,
            mask,
            kernel,
            l_weight,
            edge_start_px,
            edge_full_px,
            hf_low_percentile,
            hf_high_percentile,
            highlight,
            top_ratio,
            min_component_area_ratio,
            max_component_area_ratio,
            closing_kernel,
        )
        scale_maps[f"C4_k{kernel}"] = scale["C4_nonhf_color_cc"]

    row: dict[str, object] = {
        **item,
        "rgb": rgb,
        "mask": mask,
        "highlight": highlight,
        "maps": maps,
        "scale_maps": scale_maps,
        "component_stats": component_stats,
        "sam_area": int(mask.sum()),
        "highlight_area_ratio": float(highlight.sum() / max(int(mask.sum()), 1)),
    }
    metric_maps = {**maps, **scale_maps}
    for name, values in metric_maps.items():
        row[f"{name}_feature"] = feature_from_map(values)
        row[f"{name}_energy_mean"] = float(values[mask].mean()) if mask.any() else 0.0
        row[f"{name}_outside_ratio"] = mass_ratio(values, ~mask)
        row[f"{name}_highlight_ratio"] = mass_ratio(values, highlight)
        overlap, comp = binary_overlap(values, maps["HF_laplacian"], mask, top_ratio)
        row[f"{name}_hf_overlap"] = overlap
        row[f"{name}_hf_complementarity"] = comp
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
            out.append({"pid": pid, "path": str(path), "section": "forced_color_change"})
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
        count = 0
        for item in items:
            key = str(item["path"])
            if key in seen:
                continue
            copy = dict(item)
            copy["visual_group"] = group
            chosen.append(copy)
            seen.add(key)
            count += 1
            if count >= limit:
                break

    add(forced, "forced_wogan_31_color_change", len(forced))
    high_color = sorted(computed, key=lambda row: float(row["C4_nonhf_color_cc_energy_mean"]), reverse=True)
    high_hf_low_color = sorted(
        computed,
        key=lambda row: float(row["HF_laplacian_energy_mean"]) - float(row["C4_nonhf_color_cc_energy_mean"]),
        reverse=True,
    )
    if computed:
        med_c = float(np.median([float(row["C4_nonhf_color_cc_energy_mean"]) for row in computed]))
        med_hf = float(np.median([float(row["HF_laplacian_energy_mean"]) for row in computed]))
        normal = sorted(
            computed,
            key=lambda row: abs(float(row["C4_nonhf_color_cc_energy_mean"]) - med_c)
            + abs(float(row["HF_laplacian_energy_mean"]) - med_hf),
        )
    else:
        normal = []
    add(high_color, "high_color_change", sample_per_group)
    add(high_hf_low_color, "high_hf_low_color", sample_per_group)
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
        draw.text((5, y + 6), title[:52], fill=(0, 0, 0))
        rgb = item["rgb"]
        maps = item["maps"]
        c4_binary = maps["C4_nonhf_color_cc"] > 0
        view_map = {
            "original": Image.fromarray(rgb, mode="RGB"),
            "sam": mask_overlay(rgb, item["mask"]),
            "hf": heat_overlay(rgb, maps["HF_laplacian"]),
            "c0": heat_overlay(rgb, maps["C0_P4_k31"]),
            "c1": heat_overlay(rgb, maps["C1_lab_ab"]),
            "c2": heat_overlay(rgb, maps["C2_lab_ab_L"]),
            "c3": heat_overlay(rgb, maps["C3_nonhf_color"]),
            "c4": heat_overlay(rgb, maps["C4_nonhf_color_cc"]),
            "c4_overlay": mask_overlay(rgb, c4_binary, color=(255, 40, 40), alpha=0.48),
        }
        for col, (_, key) in enumerate(columns):
            sheet.paste(fit_cell(view_map[key], cell), (col * cell, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_path(args.image_root, repo_root, args.remote_root)
    mask_root = resolve_path(args.mask_root, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    blur_kernels = parse_ints(args.blur_kernels)

    records = load_eval_records(args.manifest, args.split, repo_root, args.remote_root)
    computed: list[dict[str, object]] = []
    by_pid: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in records:
        row = compute_record(
            item,
            image_root,
            mask_root,
            args.resize,
            args.main_blur_kernel,
            blur_kernels,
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
        )
        computed.append(row)
        by_pid[str(item["pid"])].append(row)

    forced_items = []
    for item in forced_records(image_root, args.force_pids, args.max_force_cases):
        forced_items.append(
            compute_record(
                item,
                image_root,
                mask_root,
                args.resize,
                args.main_blur_kernel,
                blur_kernels,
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
            )
        )

    metric_names = ["HF_laplacian", "C0_P4_k31", "C1_lab_ab", "C2_lab_ab_L", "C3_nonhf_color", "C4_nonhf_color_cc"]
    scale_metric_names = [f"C4_k{kernel}" for kernel in blur_kernels]
    pair_rows = build_pair_rows(by_pid, metric_names + scale_metric_names, args.pairs_per_id, args.negatives_per_id)
    similarity_rows = summarize_similarity(pair_rows, metric_names, group_name="all")
    scale_similarity_rows = summarize_similarity(pair_rows, scale_metric_names, group_name="all")

    c4_energy = np.asarray([float(row["C4_nonhf_color_cc_energy_mean"]) for row in computed], dtype=np.float32)
    group_paths = {
        "high_color_change": {
            str(row["path"])
            for row in computed
            if float(row["C4_nonhf_color_cc_energy_mean"]) >= float(np.percentile(c4_energy, 70))
        },
        "low_color_change": {
            str(row["path"])
            for row in computed
            if float(row["C4_nonhf_color_cc_energy_mean"]) <= float(np.percentile(c4_energy, 30))
        },
    }
    grouped_rows = summarize_similarity(pair_rows, metric_names, group_name="all")
    for group_name, paths in group_paths.items():
        grouped_rows.extend(summarize_similarity(pair_rows, metric_names, group_name=group_name, anchor_paths=paths))

    overlap_rows: list[dict[str, object]] = []
    for name in metric_names:
        overlaps = np.asarray([float(row[f"{name}_hf_overlap"]) for row in computed], dtype=np.float32)
        complements = np.asarray([float(row[f"{name}_hf_complementarity"]) for row in computed], dtype=np.float32)
        highlight_ratios = np.asarray([float(row[f"{name}_highlight_ratio"]) for row in computed], dtype=np.float32)
        outside_ratios = np.asarray([float(row[f"{name}_outside_ratio"]) for row in computed], dtype=np.float32)
        overlap_rows.append(
            {
                "map": name,
                "hf_overlap_mean": f"{float(overlaps.mean()):.6f}",
                "hf_overlap_std": f"{float(overlaps.std(ddof=1)) if overlaps.size > 1 else 0.0:.6f}",
                "hf_complementarity_mean": f"{float(complements.mean()):.6f}",
                "highlight_ratio_mean": f"{float(highlight_ratios.mean()):.6f}",
                "outside_ratio_mean": f"{float(outside_ratios.mean()):.6f}",
            }
        )

    component_rows: list[dict[str, object]] = []
    image_rows: list[dict[str, object]] = []
    for row in computed:
        stats = row["component_stats"]
        component_rows.append(
            {
                "pid": row["pid"],
                "path": row["path"],
                **{key: f"{float(value):.6f}" if isinstance(value, float) else value for key, value in stats.items()},
                "highlight_area_ratio": f"{float(row['highlight_area_ratio']):.6f}",
            }
        )
        image_row: dict[str, object] = {
            "pid": row["pid"],
            "path": row["path"],
            "section": row["section"],
            "sam_area": row["sam_area"],
            "highlight_area_ratio": f"{float(row['highlight_area_ratio']):.6f}",
        }
        for name in metric_names:
            image_row[f"{name}_energy_mean"] = f"{float(row[f'{name}_energy_mean']):.6f}"
            image_row[f"{name}_hf_overlap"] = f"{float(row[f'{name}_hf_overlap']):.6f}"
            image_row[f"{name}_highlight_ratio"] = f"{float(row[f'{name}_highlight_ratio']):.6f}"
        image_rows.append(image_row)

    component_summary: list[dict[str, object]] = []
    for key in ("component_count", "kept_component_count", "kept_area_ratio", "mean_kept_area_ratio"):
        vals = np.asarray([float(row["component_stats"][key]) for row in computed], dtype=np.float32)
        component_summary.append(
            {
                "metric": key,
                "mean": f"{float(vals.mean()):.6f}",
                "std": f"{float(vals.std(ddof=1)) if vals.size > 1 else 0.0:.6f}",
                "p25": f"{float(np.percentile(vals, 25)):.6f}",
                "p50": f"{float(np.percentile(vals, 50)):.6f}",
                "p75": f"{float(np.percentile(vals, 75)):.6f}",
            }
        )

    visual_items = choose_visual_items(computed, forced_items, args.sample_per_group)
    visual_rows = [
        {
            "visual_group": item.get("visual_group", item.get("section", "")),
            "pid": item["pid"],
            "path": item["path"],
            "C4_energy_mean": f"{float(item['C4_nonhf_color_cc_energy_mean']):.6f}",
            "C4_hf_overlap": f"{float(item['C4_nonhf_color_cc_hf_overlap']):.6f}",
        }
        for item in visual_items
    ]

    write_tsv(out_dir / "wogan_stage47_color_variant_similarity.tsv", similarity_rows)
    write_tsv(out_dir / "wogan_stage47_color_scale_similarity.tsv", scale_similarity_rows)
    write_tsv(out_dir / "wogan_stage47_color_grouped_gap.tsv", grouped_rows)
    write_tsv(out_dir / "wogan_stage47_color_hf_overlap.tsv", overlap_rows)
    write_tsv(out_dir / "wogan_stage47_color_component_stats.tsv", component_rows)
    write_tsv(out_dir / "wogan_stage47_color_component_summary.tsv", component_summary)
    write_tsv(out_dir / "wogan_stage47_color_image_metrics.tsv", image_rows)
    write_tsv(out_dir / "wogan_stage47_color_pair_rows.tsv", pair_rows)
    write_tsv(out_dir / "wogan_stage47_color_visual_cases.tsv", visual_rows)

    columns = [
        ("Original", "original"),
        ("SAM", "sam"),
        ("HF", "hf"),
        ("C0 P4-k31", "c0"),
        ("C1 Lab-ab", "c1"),
        ("C2 +L", "c2"),
        ("C3 nonHF", "c3"),
        ("C4 final", "c4"),
        ("C4 overlay", "c4_overlay"),
    ]
    draw_board(
        out_dir / "wogan31_lab_color_nonhf_board.jpg",
        [item for item in visual_items if item.get("visual_group") == "forced_wogan_31_color_change"] or forced_items,
        columns,
        args.image_size,
    )
    draw_board(
        out_dir / "wogan_lab_color_nonhf_visual_board.jpg",
        visual_items,
        columns,
        args.image_size,
    )

    report = {
        "num_eval_images": len(computed),
        "num_forced_images": len(forced_items),
        "num_pairs": len(pair_rows),
        "mask_root": str(mask_root),
        "main_blur_kernel": args.main_blur_kernel,
        "outputs": {
            "wogan31_board": str(out_dir / "wogan31_lab_color_nonhf_board.jpg"),
            "visual_board": str(out_dir / "wogan_lab_color_nonhf_visual_board.jpg"),
            "similarity": str(out_dir / "wogan_stage47_color_variant_similarity.tsv"),
            "scale_similarity": str(out_dir / "wogan_stage47_color_scale_similarity.tsv"),
            "hf_overlap": str(out_dir / "wogan_stage47_color_hf_overlap.tsv"),
            "component_summary": str(out_dir / "wogan_stage47_color_component_summary.tsv"),
            "grouped_gap": str(out_dir / "wogan_stage47_color_grouped_gap.tsv"),
        },
    }
    (out_dir / "wogan_stage47_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

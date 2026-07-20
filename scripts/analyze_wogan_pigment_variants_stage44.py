from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose Wogan pigment-map variants P0-P5 without training.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--case-tsv", type=Path, default=None)
    parser.add_argument("--case-group", default="clean_high")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--remote-root", default="/root/Fruit_reid_transformer")
    parser.add_argument("--max-visual-cases", type=int, default=20)
    parser.add_argument("--pairs-per-id", type=int, default=2)
    parser.add_argument("--negatives-per-id", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=150)
    parser.add_argument("--blur-kernel", type=int, default=31)
    parser.add_argument("--blackhat-kernel", type=int, default=15)
    parser.add_argument("--inner-erode-px", type=int, default=8)
    parser.add_argument("--edge-radius", type=int, default=5)
    parser.add_argument("--highlight-percentile", type=float, default=92.0)
    parser.add_argument("--highlight-s-threshold", type=float, default=0.30)
    parser.add_argument("--filter-d", type=float, default=70.0)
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
    records = []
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
        return (np.asarray(mask) > 127)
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
    return (values - float(values.min())) / max(float(values.max() - values.min()), 1e-6)


def normalize_nonzero(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    values = values.astype(np.float32).copy()
    if valid is None:
        valid = np.ones(values.shape, dtype=bool)
    subset = values[valid]
    if subset.size <= 0:
        return np.zeros_like(values, dtype=np.float32)
    lo = float(subset.min())
    hi = float(subset.max())
    out = np.zeros_like(values, dtype=np.float32)
    out[valid] = (values[valid] - lo) / max(hi - lo, 1e-6)
    return out


def high_frequency_map(rgb: np.ndarray, filter_d: float = 70.0) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    height, width = gray.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    dist2 = (yy - center_y) ** 2 + (xx - center_x) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * float(filter_d) ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    return normalize_map(np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass))))


def region_masks(mask: np.ndarray, inner_erode_px: int, edge_radius: int) -> dict[str, np.ndarray]:
    mask_u8 = mask.astype(np.uint8)
    erode_k = max(1, int(inner_erode_px))
    if erode_k > 1:
        kernel = np.ones((erode_k * 2 + 1, erode_k * 2 + 1), dtype=np.uint8)
        inner = cv2.erode(mask_u8, kernel, iterations=1) > 0
    else:
        inner = mask.copy()
    edge_k = max(1, int(edge_radius))
    edge_kernel = np.ones((edge_k * 2 + 1, edge_k * 2 + 1), dtype=np.uint8)
    dilated = cv2.dilate(mask_u8, edge_kernel, iterations=1) > 0
    eroded_edge = cv2.erode(mask_u8, edge_kernel, iterations=1) > 0
    edge = dilated & (~eroded_edge)
    return {
        "inside": mask,
        "inner": inner,
        "edge": edge,
        "outside": ~mask,
    }


def highlight_mask(rgb: np.ndarray, inside: np.ndarray, percentile: float, s_threshold: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    if inside.any():
        thresh = float(np.percentile(val[inside], percentile))
    else:
        thresh = float(np.percentile(val, percentile))
    high = (val >= thresh) & (sat <= float(s_threshold))
    high = high & inside
    high = cv2.dilate(high.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    return high


def p0_current_residual(rgb: np.ndarray, blur_kernel: int) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    height, width = arr.shape[:2]
    kernel = odd_kernel(blur_kernel, height, width)
    base = cv2.GaussianBlur(arr, (kernel, kernel), 0)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    base_gray = 0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]
    dark = np.maximum(base_gray - gray, 0.0)
    color = np.mean(np.abs(arr - base), axis=2)
    return normalize_map(0.70 * dark + 0.30 * color)


def p3_lab_ab_residual(rgb: np.ndarray, blur_kernel: int) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    kernel = odd_kernel(blur_kernel, height, width)
    ab = lab[:, :, 1:3]
    base = cv2.GaussianBlur(ab, (kernel, kernel), 0)
    return normalize_map(np.sqrt(np.square(ab[:, :, 0] - base[:, :, 0]) + np.square(ab[:, :, 1] - base[:, :, 1])))


def p4_blackhat_dark(rgb: np.ndarray, kernel_size: int) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.uint8)
    l_channel = lab[:, :, 0]
    kernel = odd_kernel(kernel_size, l_channel.shape[0], l_channel.shape[1])
    closed = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, np.ones((kernel, kernel), dtype=np.uint8))
    blackhat = closed.astype(np.float32) - l_channel.astype(np.float32)
    return normalize_map(blackhat)


def apply_clean(base: np.ndarray, inner: np.ndarray | None = None, highlight: np.ndarray | None = None) -> np.ndarray:
    out = base.astype(np.float32).copy()
    valid = np.ones(out.shape, dtype=bool)
    if inner is not None:
        valid &= inner
    if highlight is not None:
        valid &= ~highlight
    out[~valid] = 0.0
    return normalize_nonzero(out, valid)


def build_variants(
    rgb: np.ndarray,
    regions: dict[str, np.ndarray],
    highlight: np.ndarray,
    blur_kernel: int,
    blackhat_kernel: int,
) -> dict[str, np.ndarray]:
    p0 = p0_current_residual(rgb, blur_kernel)
    p3 = p3_lab_ab_residual(rgb, blur_kernel)
    p4 = p4_blackhat_dark(rgb, blackhat_kernel)
    return {
        "P0_current": p0,
        "P1_inner_residual": apply_clean(p0, inner=regions["inner"]),
        "P2_inner_nohighlight": apply_clean(p0, inner=regions["inner"], highlight=highlight),
        "P3_lab_ab": apply_clean(p3, inner=regions["inner"], highlight=highlight),
        "P4_blackhat": p4,
        "P5_blackhat_clean": apply_clean(p4, inner=regions["inner"], highlight=highlight),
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


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.46) -> Image.Image:
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def gray_view(values: np.ndarray) -> Image.Image:
    return Image.fromarray((normalize_map(values) * 255).astype(np.uint8), mode="L").convert("RGB")


def fit_cell(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def choose_visual_records(
    records: list[dict[str, str]],
    case_tsv: Path | None,
    repo_root: Path,
    remote_root: str,
    group: str,
    max_cases: int,
) -> list[dict[str, str]]:
    by_path = {str(Path(item["path"]).resolve()): item for item in records}
    by_stem_pid = {(Path(item["path"]).parent.name, Path(item["path"]).stem): item for item in records}
    def suffix_key(path_text: str | Path) -> tuple[str, str] | None:
        text = str(path_text).replace("\\", "/")
        pid_match = re.search(r"(wogan_\d+)", text)
        if not pid_match:
            return None
        stem = Path(text).stem
        suffix_match = re.search(r"(\d{10,}_\d+_\d+)$", stem)
        if suffix_match:
            return pid_match.group(1), suffix_match.group(1)
        simple_match = re.search(r"/(wogan_\d+)/(\d+)\.[^.]+$", text)
        if simple_match:
            return simple_match.group(1), simple_match.group(2)
        return None

    by_pid_suffix = {}
    for item in records:
        key = suffix_key(item["path"])
        if key is not None:
            by_pid_suffix[key] = item
    chosen: list[dict[str, str]] = []
    if case_tsv:
        path = resolve_path(case_tsv, repo_root, remote_root)
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    if group and row.get("group") != group:
                        continue
                    case_path = resolve_path(row["path"], repo_root, remote_root)
                    item = by_path.get(str(case_path.resolve()))
                    if item is None:
                        item = by_stem_pid.get((case_path.parent.name, case_path.stem))
                    if item is None:
                        key = suffix_key(row["path"])
                        if key is not None:
                            item = by_pid_suffix.get(key)
                            if item is None:
                                pid, suffix = key
                                image_dir = repo_root / "data" / "wogan_merged_yolo_bbox_v1" / "images" / pid
                                if image_dir.exists():
                                    matches = sorted(image_dir.glob(f"*{suffix}.*"))
                                    if matches:
                                        case_path = matches[0]
                    if item is None:
                        remote_like = str(row["path"]).replace("\\", "/")
                        marker = "data/wogan_merged_yolo_bbox_v1/images/"
                        if marker in remote_like:
                            rel = remote_like.split(marker, 1)[1]
                            candidate = repo_root / marker / rel
                            if candidate.exists():
                                case_path = candidate
                    if item is None and case_path.exists():
                        item = {"pid": row.get("pid", case_path.parent.name), "path": str(case_path), "section": "case"}
                    if item is not None:
                        chosen.append(item)
                    if len(chosen) >= max_cases:
                        return chosen
    return records[:max_cases]


def compute_record_maps(
    item: dict[str, str],
    image_root: Path,
    mask_root: Path,
    inner_erode_px: int,
    edge_radius: int,
    highlight_percentile: float,
    highlight_s_threshold: float,
    blur_kernel: int,
    blackhat_kernel: int,
    filter_d: float,
) -> dict[str, object]:
    path = Path(item["path"])
    image = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    mask = read_mask(path, image.size, image_root, mask_root)
    regions = region_masks(mask, inner_erode_px, edge_radius)
    highlight = highlight_mask(rgb, regions["inside"], highlight_percentile, highlight_s_threshold)
    high = high_frequency_map(rgb, filter_d)
    variants = build_variants(rgb, regions, highlight, blur_kernel, blackhat_kernel)
    row: dict[str, object] = {
        **item,
        "high_feature": feature_from_map(high),
        "rgb": rgb,
        "high": high,
        "regions": regions,
        "highlight": highlight,
        "variants": variants,
    }
    for name, values in variants.items():
        row[f"{name}_feature"] = feature_from_map(values)
        row[f"{name}_inner_ratio"] = mass_ratio(values, regions["inner"])
        row[f"{name}_edge_ratio"] = mass_ratio(values, regions["edge"])
        row[f"{name}_highlight_ratio"] = mass_ratio(values, highlight)
        row[f"{name}_outside_ratio"] = mass_ratio(values, regions["outside"])
    return row


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_path(args.image_root, repo_root, args.remote_root)
    mask_root = resolve_path(args.mask_root, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_eval_records(args.manifest, args.split, repo_root, args.remote_root)
    computed: list[dict[str, object]] = []
    by_pid: dict[str, list[dict[str, object]]] = defaultdict(list)

    for item in records:
        row = compute_record_maps(
            item,
            image_root,
            mask_root,
            args.inner_erode_px,
            args.edge_radius,
            args.highlight_percentile,
            args.highlight_s_threshold,
            args.blur_kernel,
            args.blackhat_kernel,
            args.filter_d,
        )
        computed.append(row)
        by_pid[item["pid"]].append(row)

    pair_rows: list[dict[str, object]] = []
    pids = sorted(by_pid)
    variant_names = list(computed[0]["variants"].keys()) if computed else []
    for pid in pids:
        items = by_pid[pid]
        if len(items) >= 2:
            for idx in range(min(args.pairs_per_id, len(items) - 1)):
                a = items[idx]
                b = items[idx + 1]
                row = {"pair_type": "same_id", "pid_a": pid, "pid_b": pid, "path_a": a["path"], "path_b": b["path"]}
                row["HF"] = cosine(a["high_feature"], b["high_feature"])
                for name in variant_names:
                    row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
                pair_rows.append(row)
        pid_index = pids.index(pid)
        for offset in range(1, args.negatives_per_id + 1):
            neg_pid = pids[(pid_index + offset) % len(pids)]
            if neg_pid == pid or not by_pid[neg_pid] or not items:
                continue
            a = items[0]
            b = by_pid[neg_pid][0]
            row = {"pair_type": "different_id", "pid_a": pid, "pid_b": neg_pid, "path_a": a["path"], "path_b": b["path"]}
            row["HF"] = cosine(a["high_feature"], b["high_feature"])
            for name in variant_names:
                row[name] = cosine(a[f"{name}_feature"], b[f"{name}_feature"])
            pair_rows.append(row)

    metric_names = ["HF"] + variant_names
    summary_rows: list[dict[str, object]] = []
    for name in metric_names:
        same = np.asarray([float(row[name]) for row in pair_rows if row["pair_type"] == "same_id"], dtype=np.float32)
        diff = np.asarray([float(row[name]) for row in pair_rows if row["pair_type"] == "different_id"], dtype=np.float32)
        summary_rows.append(
            {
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

    overlap_rows: list[dict[str, object]] = []
    for name in variant_names:
        row = {"map": name}
        for key in ("inner", "edge", "highlight", "outside"):
            vals = np.asarray([float(item[f"{name}_{key}_ratio"]) for item in computed], dtype=np.float32)
            row[f"{key}_ratio_mean"] = f"{float(vals.mean()):.6f}"
            row[f"{key}_ratio_std"] = f"{float(vals.std(ddof=1)) if vals.size > 1 else 0.0:.6f}"
        overlap_rows.append(row)

    write_tsv(out_dir / "wogan_pigment_variant_pair_rows.tsv", pair_rows)
    write_tsv(out_dir / "wogan_pigment_variant_similarity_summary.tsv", summary_rows)
    write_tsv(out_dir / "wogan_pigment_variant_region_overlap_summary.tsv", overlap_rows)

    visual_records = choose_visual_records(records, args.case_tsv, repo_root, args.remote_root, args.case_group, args.max_visual_cases)
    by_path_comp = {str(Path(item["path"]).resolve()): item for item in computed}
    visual_items = []
    for item in visual_records:
        key = str(Path(item["path"]).resolve())
        if key in by_path_comp:
            visual_items.append(by_path_comp[key])
        elif Path(item["path"]).exists():
            visual_items.append(
                compute_record_maps(
                    item,
                    image_root,
                    mask_root,
                    args.inner_erode_px,
                    args.edge_radius,
                    args.highlight_percentile,
                    args.highlight_s_threshold,
                    args.blur_kernel,
                    args.blackhat_kernel,
                    args.filter_d,
                )
            )
    if not visual_items:
        visual_items = computed[: args.max_visual_cases]

    columns = ["Original", "HFA high", "P0 current", "P1 inner", "P2 noHL", "P3 ab", "P4 blackhat", "P5 clean"]
    cell = args.image_size
    label_h = 28
    row_h = cell + label_h
    sheet = Image.new("RGB", (len(columns) * cell, (len(visual_items) + 1) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(columns):
        draw.text((col * cell + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(visual_items):
        y = (row_idx + 1) * row_h
        draw.text((5, y + 8), f"{row_idx:02d} {item['pid']}", fill=(0, 0, 0))
        rgb = item["rgb"]
        variants = item["variants"]
        views = [
            Image.fromarray(rgb, mode="RGB"),
            gray_view(item["high"]),
            heat_overlay(rgb, variants["P0_current"]),
            heat_overlay(rgb, variants["P1_inner_residual"]),
            heat_overlay(rgb, variants["P2_inner_nohighlight"]),
            heat_overlay(rgb, variants["P3_lab_ab"]),
            heat_overlay(rgb, variants["P4_blackhat"]),
            heat_overlay(rgb, variants["P5_blackhat_clean"]),
        ]
        for col, view in enumerate(views):
            sheet.paste(fit_cell(view, cell), (col * cell, y + label_h))
    sheet_path = out_dir / "wogan_pigment_variant_visual_board.jpg"
    sheet.save(sheet_path, quality=95)

    visual_case_rows = [
        {
            "pid": item["pid"],
            "path": item["path"],
        }
        for item in visual_items
    ]
    write_tsv(out_dir / "wogan_pigment_variant_visual_cases.tsv", visual_case_rows)

    report = {
        "num_images": len(computed),
        "num_pairs": len(pair_rows),
        "mask_root": str(mask_root),
        "outputs": {
            "visual": str(sheet_path),
            "similarity_summary": str(out_dir / "wogan_pigment_variant_similarity_summary.tsv"),
            "region_overlap_summary": str(out_dir / "wogan_pigment_variant_region_overlap_summary.tsv"),
            "pair_rows": str(out_dir / "wogan_pigment_variant_pair_rows.tsv"),
        },
    }
    (out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

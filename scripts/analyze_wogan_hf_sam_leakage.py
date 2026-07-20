from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def high_frequency_mask(image: np.ndarray, grid: int, ratio: float) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0, sigmaY=2.0)
    high = np.abs(gray - blur)
    h, w = gray.shape
    cell_h = h / grid
    cell_w = w / grid
    energy = np.zeros((grid, grid), dtype=np.float32)
    for gy in range(grid):
        y0 = int(round(gy * cell_h))
        y1 = int(round((gy + 1) * cell_h))
        for gx in range(grid):
            x0 = int(round(gx * cell_w))
            x1 = int(round((gx + 1) * cell_w))
            patch = high[y0:y1, x0:x1]
            energy[gy, gx] = float(patch.mean()) if patch.size else 0.0
    flat = energy.reshape(-1)
    k = max(1, min(len(flat), int(round(len(flat) * ratio))))
    threshold = np.partition(flat, len(flat) - k)[len(flat) - k]
    return (energy >= threshold).astype(np.uint8)


def connectivity(mask: np.ndarray) -> float:
    selected = (mask > 0).astype(np.uint8)
    area = int(selected.sum())
    if area <= 0:
        return 0.0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(selected, connectivity=8)
    if num_labels <= 1:
        return 0.0
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return float(largest / max(area, 1))


def region_grids(mask_path: Path, image_size: tuple[int, int], grid: int, inner_erode: int, mask_dilate: int) -> dict[str, np.ndarray]:
    mask = Image.open(mask_path).convert("L").resize((image_size[1], image_size[0]), Image.Resampling.NEAREST)
    obj = (np.asarray(mask) > 127).astype(np.uint8)
    if mask_dilate > 0:
        kernel = np.ones((2 * mask_dilate + 1, 2 * mask_dilate + 1), np.uint8)
        obj = cv2.dilate(obj, kernel, iterations=1)
    small = cv2.resize(obj, (grid, grid), interpolation=cv2.INTER_AREA)
    object_grid = (small >= 0.5).astype(np.uint8)
    if inner_erode > 0:
        kernel = np.ones((2 * inner_erode + 1, 2 * inner_erode + 1), np.uint8)
        inner = cv2.erode(object_grid, kernel, iterations=1)
    else:
        inner = object_grid.copy()
    edge = ((object_grid > 0) & (inner <= 0)).astype(np.uint8)
    outside = (object_grid <= 0).astype(np.uint8)
    return {"object": object_grid, "inner": inner, "edge": edge, "outside": outside}


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    try:
        rel = image_path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{image_path.stem}.png"
    except ValueError:
        return mask_root / image_path.parent.name / f"{image_path.stem}.png"


def iter_manifest_images(manifest: Path) -> list[tuple[str, str]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    records = []
    for record in payload.get("train", []):
        records.append((str(record["path"]), str(record["pid"])))
    for split in payload.get("eval", {}).values():
        for key in ("query", "gallery"):
            for record in split.get(key, []):
                records.append((str(record["path"]), str(record["pid"])))
    seen = set()
    out = []
    for path, pid in records:
        if path in seen:
            continue
        seen.add(path)
        out.append((path, pid))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Wogan high-frequency mask leakage outside SAM object masks.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=21)
    parser.add_argument("--ratio", type=float, default=0.50)
    parser.add_argument("--inner-erode", type=int, default=1)
    parser.add_argument("--mask-dilate", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path_str, pid in iter_manifest_images(args.manifest):
        image_path = Path(path_str)
        mask_path = mask_path_for(image_path, args.image_root, args.mask_root)
        if not image_path.exists() or not mask_path.exists():
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        hf = high_frequency_mask(image, args.grid, args.ratio)
        regions = region_grids(mask_path, image.shape[:2], args.grid, args.inner_erode, args.mask_dilate)
        selected = hf > 0
        selected_count = max(int(selected.sum()), 1)
        inner_ratio = float((hf * regions["inner"]).sum() / selected_count)
        edge_ratio = float((hf * regions["edge"]).sum() / selected_count)
        outside_ratio = float((hf * regions["outside"]).sum() / selected_count)
        conn = connectivity(hf)
        area = float(selected.mean())
        ra_v1_score = float(max(0.0, 1.0 - outside_ratio))
        rows.append(
            {
                "pid": pid,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "hf_area": area,
                "old_connectivity": conn,
                "inner_hf_ratio": inner_ratio,
                "edge_hf_ratio": edge_ratio,
                "outside_sam_hf_ratio": outside_ratio,
                "ra_v1_penalty_score": ra_v1_score,
                "mask_dilate": int(args.mask_dilate),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pid",
        "image_path",
        "mask_path",
        "hf_area",
        "old_connectivity",
        "inner_hf_ratio",
        "edge_hf_ratio",
        "outside_sam_hf_ratio",
        "ra_v1_penalty_score",
        "mask_dilate",
    ]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    values = defaultdict(list)
    for row in rows:
        for key in fields[3:]:
            values[key].append(float(row[key]))
    summary = []
    for key, arr in values.items():
        a = np.asarray(arr, dtype=np.float32)
        summary.append(
            {
                "metric": key,
                "count": len(a),
                "mean": float(a.mean()),
                "std": float(a.std()),
                "p25": float(np.percentile(a, 25)),
                "p50": float(np.percentile(a, 50)),
                "p75": float(np.percentile(a, 75)),
            }
        )
    summary_path = args.out.with_name(args.out.stem + "_summary.tsv")
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "count", "mean", "std", "p25", "p50", "p75"], delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

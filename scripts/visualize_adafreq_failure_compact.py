from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build compact AdaFreq failure visualizations.")
    parser.add_argument("--repo-root", type=Path, default=Path("D:/Fruit_reid_transformer"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/wogan_merged_yolo_bbox_v1/splits/"
            "wogan_merged_yolo_bbox_v1_closed_2train_2gallery_restquery_seed42_windows_deranged.json"
        ),
    )
    parser.add_argument("--split", default="normal")
    parser.add_argument(
        "--case-summary",
        type=Path,
        default=Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/selected_adafreq_failure_cases.tsv"),
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/feature_cache"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/wogan_adafreq_failure_compact"))
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    return parser.parse_args()


def localize_path(path: str, repo_root: Path) -> Path:
    text = path.replace("\\", "/")
    marker = "/Fruit_reid_transformer/"
    if marker in text:
        return repo_root / text.split(marker, 1)[1]
    windows_marker = "D:/Fruit_reid_transformer/"
    if text.startswith(windows_marker):
        return repo_root / text[len(windows_marker) :]
    return Path(path)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(path: Path, split: str, repo_root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    query = [dict(item) for item in eval_payload["query"]]
    gallery = [dict(item) for item in eval_payload["gallery"]]
    for item in query + gallery:
        item["path"] = str(localize_path(item["path"], repo_root))
    return query, gallery


def load_features(cache_dir: Path, prefix: str) -> np.ndarray:
    matches = sorted(cache_dir.glob(f"{prefix}*.npz"))
    if not matches:
        raise FileNotFoundError(f"No cached feature file matching {prefix}*.npz in {cache_dir}")
    return np.load(matches[0], allow_pickle=False)["features"]


def dist_order(features: np.ndarray, num_query: int) -> np.ndarray:
    qf = features[:num_query]
    gf = features[num_query:]
    q2 = np.sum(qf * qf, axis=1, keepdims=True)
    g2 = np.sum(gf * gf, axis=1, keepdims=True).T
    dist = q2 + g2 - 2.0 * qf @ gf.T
    return np.argsort(dist, axis=1)


def contain_image(path: str | Path, size: tuple[int, int], fill=(246, 246, 246)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, fill)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def high_frequency_map(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    height, width = gray.shape
    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    dist2 = (yy - center_y) ** 2 + (xx - center_x) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    return (high - high.min()) / max(float(high.max() - high.min()), 1e-6)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    labels = np.zeros(mask.shape, dtype=np.int32)
    visited = np.zeros(mask.shape, dtype=bool)
    sizes: list[int] = []
    current = 0
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            if visited[y, x] or mask[y, x] == 0:
                continue
            current += 1
            queue: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            size = 0
            while queue:
                cy, cx = queue.popleft()
                labels[cy, cx] = current
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            sizes.append(size)
    return labels, sizes


def hf_mask_overlay(path: str | Path, size: int, keep_ratio: float) -> tuple[Image.Image, dict[str, float]]:
    original = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    high = high_frequency_map(original)
    grid_size = 21
    grid = np.asarray(
        Image.fromarray((high * 255).astype(np.uint8)).resize((grid_size, grid_size), Image.Resampling.BOX),
        dtype=np.float32,
    )
    flat = grid.reshape(-1)
    keep = max(1, min(flat.size, int(math.ceil(flat.size * keep_ratio))))
    threshold = np.partition(flat, flat.size - keep)[flat.size - keep]
    mask_grid = (grid >= threshold).astype(np.uint8)
    labels, sizes = connected_components(mask_grid)
    total = int(mask_grid.sum())
    largest_label = int(np.argmax(sizes)) + 1 if sizes else 0
    largest = max(sizes) if sizes else 0
    connectivity = largest / float(total) if total else 0.0
    selected_ratio = float(mask_grid.mean())
    reliability = math.sqrt(selected_ratio) * connectivity
    mask = np.asarray(
        Image.fromarray((mask_grid * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0
    component = np.asarray(
        Image.fromarray(((labels == largest_label).astype(np.uint8) * 255)).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0
    overlay = original.copy()
    overlay.paste(Image.new("RGB", (size, size), (235, 55, 35)), (0, 0), Image.fromarray((mask * 80).astype(np.uint8)))
    overlay.paste(
        Image.new("RGB", (size, size), (35, 185, 80)),
        (0, 0),
        Image.fromarray((component * 125).astype(np.uint8)),
    )
    return overlay, {"reliability": reliability, "connectivity": connectivity, "components": len(sizes)}


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(25, 25, 25)) -> None:
    draw.text(xy, text, fill=fill)


def make_board(
    rows: list[dict[str, str]],
    query: list[dict[str, str]],
    gallery: list[dict[str, str]],
    ada_order: np.ndarray,
    hfa_order: np.ndarray,
    out_path: Path,
    mask_ratio: float,
) -> list[dict[str, object]]:
    columns = [
        ("Query", "query"),
        ("Query HF mask", "mask"),
        ("AdaFreq top-1 wrong", "ada"),
        ("HFA-RW top-1 correct", "hfa"),
    ]
    cell = 192
    label_h = 58
    header_h = 64
    board = Image.new("RGB", (cell * len(columns), header_h + (cell + label_h) * len(rows)), (248, 248, 248))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(34, 36, 44))
    draw_text(draw, (10, 8), "AdaFreq failure cases on Wogan", fill=(255, 255, 255))
    draw_text(draw, (10, 31), "AdaFreq retrieves a wrong ID; HFA-RW retrieves the correct ID.", fill=(225, 225, 225))
    for idx, (label, _key) in enumerate(columns):
        draw_text(draw, (idx * cell + 8, 47), label, fill=(235, 235, 235))

    out_rows: list[dict[str, object]] = []
    for row_idx, row in enumerate(rows):
        q_idx = int(row["q_idx"])
        q = query[q_idx]
        ada_gidx = int(ada_order[q_idx][0])
        hfa_gidx = int(hfa_order[q_idx][0])
        ada_g = gallery[ada_gidx]
        hfa_g = gallery[hfa_gidx]
        y = header_h + row_idx * (cell + label_h)

        q_img = contain_image(q["path"], (cell, cell))
        mask_img, metrics = hf_mask_overlay(q["path"], cell, mask_ratio)
        ada_img = contain_image(ada_g["path"], (cell, cell), fill=(255, 240, 238))
        hfa_img = contain_image(hfa_g["path"], (cell, cell), fill=(236, 252, 240))
        for col_idx, image in enumerate((q_img, mask_img, ada_img, hfa_img)):
            board.paste(image, (col_idx * cell, y))

        draw.rectangle([0, y + cell, board.width, y + cell + label_h], fill=(255, 255, 255))
        caption = (
            f"q{q_idx:03d} {q['pid']} | AdaFreq top1={ada_g['pid']} rank={row['adafreq_rank']} | "
            f"HFA-RW top1={hfa_g['pid']} rank={row['hf_reliability_rank']} | "
            f"R={metrics['reliability']:.3f}, conn={metrics['connectivity']:.3f}"
        )
        draw_text(draw, (8, y + cell + 8), caption)
        out_rows.append(
            {
                "q_idx": q_idx,
                "pid": q["pid"],
                "adafreq_top1_pid": ada_g["pid"],
                "adafreq_rank": row["adafreq_rank"],
                "hfa_rw_top1_pid": hfa_g["pid"],
                "hfa_rw_rank": row["hf_reliability_rank"],
                "reliability": f"{metrics['reliability']:.6f}",
                "connectivity": f"{metrics['connectivity']:.6f}",
                "components": metrics["components"],
                "query_path": q["path"],
                "adafreq_top1_path": ada_g["path"],
                "hfa_rw_top1_path": hfa_g["path"],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)
    return out_rows


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    case_summary = args.case_summary if args.case_summary.is_absolute() else repo_root / args.case_summary
    feature_cache = args.feature_cache if args.feature_cache.is_absolute() else repo_root / args.feature_cache
    out_dir = args.out_dir if args.out_dir.is_absolute() else repo_root / args.out_dir

    query, gallery = load_manifest(manifest, args.split, repo_root)
    cases = read_tsv(case_summary)[: args.max_cases]
    ada_features = load_features(feature_cache, "adafreq_")
    hfa_features = load_features(feature_cache, "hf_reliability_")
    num_query = len(query)
    ada_order = dist_order(ada_features, num_query)
    hfa_order = dist_order(hfa_features, num_query)

    rows = make_board(
        cases,
        query,
        gallery,
        ada_order,
        hfa_order,
        out_dir / "adafreq_failure_compact.jpg",
        args.mask_ratio,
    )
    write_tsv(out_dir / "adafreq_failure_compact_cases.tsv", rows)
    report = {
        "manifest": str(manifest),
        "case_summary": str(case_summary),
        "output": str(out_dir / "adafreq_failure_compact.jpg"),
        "rows": str(out_dir / "adafreq_failure_compact_cases.tsv"),
        "num_cases": len(rows),
    }
    (out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

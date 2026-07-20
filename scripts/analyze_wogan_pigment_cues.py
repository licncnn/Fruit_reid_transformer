from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Wogan pigment/defect cues missed by high-frequency maps.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/wogan_merged_yolo_bbox_v1/splits/"
            "wogan_merged_yolo_bbox_v1_open_set_97train_21val_21test_2gallery_seed42_test_linux_deranged.json"
        ),
    )
    parser.add_argument("--split", default="normal")
    parser.add_argument("--remote-root", default="/root/Fruit_reid_transformer")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/wogan_pigment_cues_stage43"))
    parser.add_argument("--max-cases", type=int, default=12)
    parser.add_argument("--pairs-per-id", type=int, default=2)
    parser.add_argument("--negatives-per-id", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--blur-kernel", type=int, default=31)
    parser.add_argument("--dark-weight", type=float, default=0.70)
    parser.add_argument("--color-weight", type=float, default=0.30)
    parser.add_argument("--mix-weight", type=float, default=0.30)
    return parser.parse_args()


def resolve_path(path: str | Path, repo_root: Path, remote_root: str) -> Path:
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


def load_records(manifest: Path, split: str, repo_root: Path, remote_root: str) -> list[dict[str, str]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    records: list[dict[str, str]] = []
    records.extend(payload.get("train", []))
    eval_payload = payload.get("eval", {})
    if isinstance(eval_payload, dict) and split in eval_payload:
        eval_payload = eval_payload[split]
    if isinstance(eval_payload, dict):
        records.extend(eval_payload.get("query", []))
        records.extend(eval_payload.get("gallery", []))
    output = []
    seen = set()
    for item in records:
        path = resolve_path(item["path"], repo_root, remote_root)
        if not path.exists() or path in seen:
            continue
        seen.add(path)
        output.append({"pid": str(item.get("pid", path.parent.name)), "path": str(path)})
    return output


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    return (values - values.min()) / max(float(values.max() - values.min()), 1e-6)


def high_frequency_map(rgb: np.ndarray, filter_d: float = 70.0) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    height, width = gray.shape
    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    dist2 = (yy - center_y) ** 2 + (xx - center_x) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * filter_d**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    return normalize_map(high)


def odd_kernel(kernel: int, height: int, width: int) -> int:
    limit = max(3, min(height, width) - 1)
    if limit % 2 == 0:
        limit -= 1
    kernel = max(3, min(int(kernel), limit))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def pigment_map(
    rgb: np.ndarray,
    blur_kernel: int = 31,
    dark_weight: float = 0.70,
    color_weight: float = 0.30,
) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    height, width = arr.shape[:2]
    kernel = odd_kernel(blur_kernel, height, width)
    base = cv2.GaussianBlur(arr, (kernel, kernel), 0)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    base_gray = 0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]
    dark = np.maximum(base_gray - gray, 0.0)
    color = np.mean(np.abs(arr - base), axis=2)
    return normalize_map(float(dark_weight) * dark + float(color_weight) * color)


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.50) -> Image.Image:
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def fit_image(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def feature_from_map(values: np.ndarray, grid: int = 16) -> np.ndarray:
    small = cv2.resize(values.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    vec = small.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def make_visual_board(records: list[dict[str, object]], out_path: Path, size: int, mix_weight: float) -> None:
    columns = ["Original", "FFT high", "Pigment map", "HF + Pigment"]
    label_h = 28
    row_h = size + label_h
    board = Image.new("RGB", (len(columns) * size, (len(records) + 1) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(board)
    for col, label in enumerate(columns):
        draw.text((col * size + 5, 8), label, fill=(0, 0, 0))
    for row_idx, item in enumerate(records):
        rgb = np.asarray(Image.open(item["path"]).convert("RGB"))
        high = high_frequency_map(rgb)
        pigment = pigment_map(rgb, item["blur_kernel"], item["dark_weight"], item["color_weight"])
        mixed = normalize_map(high + float(mix_weight) * pigment)
        y = (row_idx + 1) * row_h
        draw.text((5, y + 8), f"{item['pid']} | pigment={float(item['pigment_mean']):.3f}", fill=(0, 0, 0))
        views = [
            Image.fromarray(rgb, mode="RGB"),
            heat_overlay(rgb, high),
            heat_overlay(rgb, pigment),
            heat_overlay(rgb, mixed),
        ]
        for col, view in enumerate(views):
            board.paste(fit_image(view, size), (col * size, y + label_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    manifest = resolve_path(args.manifest, repo_root, args.remote_root)
    out_dir = resolve_path(args.out_dir, repo_root, args.remote_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(manifest, args.split, repo_root, args.remote_root)
    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        by_pid[record["pid"]].append(record)

    computed = []
    for record in records:
        rgb = np.asarray(Image.open(record["path"]).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
        high = high_frequency_map(rgb)
        pigment = pigment_map(rgb, args.blur_kernel, args.dark_weight, args.color_weight)
        computed.append(
            {
                **record,
                "pigment_mean": float(pigment.mean()),
                "pigment_top10_mean": float(np.partition(pigment.reshape(-1), int(0.90 * pigment.size))[int(0.90 * pigment.size) :].mean()),
                "high_mean": float(high.mean()),
                "high_feature": feature_from_map(high),
                "pigment_feature": feature_from_map(pigment),
                "blur_kernel": args.blur_kernel,
                "dark_weight": args.dark_weight,
                "color_weight": args.color_weight,
            }
        )

    visual_cases = sorted(computed, key=lambda row: (row["pigment_top10_mean"], row["pigment_mean"]), reverse=True)[
        : args.max_cases
    ]
    make_visual_board(visual_cases, out_dir / "wogan_pigment_vs_hf_examples.jpg", args.image_size, args.mix_weight)
    write_tsv(
        out_dir / "wogan_pigment_visual_cases.tsv",
        [
            {
                "pid": row["pid"],
                "path": row["path"],
                "pigment_mean": f"{row['pigment_mean']:.6f}",
                "pigment_top10_mean": f"{row['pigment_top10_mean']:.6f}",
                "high_mean": f"{row['high_mean']:.6f}",
            }
            for row in visual_cases
        ],
    )

    by_pid_comp: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in computed:
        by_pid_comp[row["pid"]].append(row)

    pair_rows = []
    pids = sorted(by_pid_comp)
    for pid in pids:
        items = by_pid_comp[pid]
        if len(items) < 2:
            continue
        for i in range(min(args.pairs_per_id, len(items) - 1)):
            a = items[i]
            b = items[i + 1]
            pair_rows.append(
                {
                    "pair_type": "same_id",
                    "pid_a": pid,
                    "pid_b": pid,
                    "path_a": a["path"],
                    "path_b": b["path"],
                    "pigment_similarity": cosine(a["pigment_feature"], b["pigment_feature"]),
                    "hf_similarity": cosine(a["high_feature"], b["high_feature"]),
                }
            )
        pid_index = pids.index(pid)
        for offset in range(1, args.negatives_per_id + 1):
            neg_pid = pids[(pid_index + offset) % len(pids)]
            if neg_pid == pid or not by_pid_comp[neg_pid]:
                continue
            a = items[0]
            b = by_pid_comp[neg_pid][0]
            pair_rows.append(
                {
                    "pair_type": "different_id",
                    "pid_a": pid,
                    "pid_b": neg_pid,
                    "path_a": a["path"],
                    "path_b": b["path"],
                    "pigment_similarity": cosine(a["pigment_feature"], b["pigment_feature"]),
                    "hf_similarity": cosine(a["high_feature"], b["high_feature"]),
                }
            )

    write_tsv(
        out_dir / "wogan_pigment_pair_similarity.tsv",
        [
            {
                **row,
                "pigment_similarity": f"{row['pigment_similarity']:.6f}",
                "hf_similarity": f"{row['hf_similarity']:.6f}",
            }
            for row in pair_rows
        ],
    )

    summary_rows = []
    for pair_type in ("same_id", "different_id"):
        subset = [row for row in pair_rows if row["pair_type"] == pair_type]
        if not subset:
            continue
        pigment_vals = np.asarray([float(row["pigment_similarity"]) for row in subset], dtype=np.float32)
        hf_vals = np.asarray([float(row["hf_similarity"]) for row in subset], dtype=np.float32)
        summary_rows.append(
            {
                "pair_type": pair_type,
                "n": len(subset),
                "pigment_similarity_mean": f"{float(pigment_vals.mean()):.6f}",
                "pigment_similarity_std": f"{float(pigment_vals.std(ddof=1)) if len(pigment_vals) > 1 else 0.0:.6f}",
                "hf_similarity_mean": f"{float(hf_vals.mean()):.6f}",
                "hf_similarity_std": f"{float(hf_vals.std(ddof=1)) if len(hf_vals) > 1 else 0.0:.6f}",
            }
        )
    write_tsv(out_dir / "wogan_pigment_pair_similarity_summary.tsv", summary_rows)
    report = {
        "manifest": str(manifest),
        "num_images": len(records),
        "num_pairs": len(pair_rows),
        "outputs": {
            "visual": str(out_dir / "wogan_pigment_vs_hf_examples.jpg"),
            "pair_summary": str(out_dir / "wogan_pigment_pair_similarity_summary.tsv"),
            "pair_rows": str(out_dir / "wogan_pigment_pair_similarity.tsv"),
        },
    }
    (out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

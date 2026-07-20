from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize FFT high, selected HF mask, masked high, and removed high with shared normalization."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--scan-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--remote-root", default="/root/Fruit_reid_transformer")
    parser.add_argument("--domain", default="dataset")
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--include-gallery", action="store_true")
    return parser.parse_args()


def resolve_path(path: str | Path, repo_root: Path, remote_root: str) -> Path:
    raw = str(path)
    if raw.startswith(remote_root):
        return repo_root / raw[len(remote_root) :].lstrip("/\\")
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        return repo_root / candidate
    return candidate


def load_manifest_records(path: Path, split: str, include_gallery: bool, repo_root: Path, remote_root: str) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[dict[str, str]] = []
    eval_payload = payload.get("eval", {}).get(split)
    if eval_payload:
        records.extend(eval_payload.get("query", []))
        if include_gallery:
            records.extend(eval_payload.get("gallery", []))
    else:
        records.extend(payload.get("query", []))
        if include_gallery:
            records.extend(payload.get("gallery", []))
    output = []
    for index, record in enumerate(records):
        image_path = resolve_path(record["path"], repo_root, remote_root)
        if image_path.exists():
            output.append(
                {
                    "path": str(image_path),
                    "pid": str(record.get("pid", image_path.parent.name)),
                    "domain": str(record.get("domain", "")),
                    "index": str(index),
                }
            )
    return output


def scan_records(root: Path, max_files: int | None = None) -> list[dict[str, str]]:
    files = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    files.sort()
    if max_files:
        files = files[:max_files]
    return [
        {
            "path": str(path),
            "pid": path.parent.name,
            "domain": root.name,
            "index": str(index),
        }
        for index, path in enumerate(files)
    ]


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, float]:
    total = int(mask.sum())
    if total <= 0:
        return np.zeros_like(mask, dtype=np.uint8), 0.0
    visited = np.zeros_like(mask, dtype=bool)
    best_cells: list[tuple[int, int]] = []
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            if visited[y, x] or mask[y, x] == 0:
                continue
            cells: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                cells.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            if len(cells) > len(best_cells):
                best_cells = cells
    component = np.zeros_like(mask, dtype=np.uint8)
    for y, x in best_cells:
        component[y, x] = 1
    return component, len(best_cells) / float(total)


def to_gray_image(values: np.ndarray, scale_max: float) -> Image.Image:
    if scale_max <= 1e-12:
        scaled = np.zeros_like(values, dtype=np.uint8)
    else:
        scaled = np.clip(values / scale_max, 0.0, 1.0)
        scaled = (scaled * 255.0).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def hf_views(path: str, size: int, keep_ratio: float) -> dict[str, object]:
    original = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    gray = np.asarray(original.convert("L"), dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    center = (size - 1) / 2.0
    dist2 = (yy - center) ** 2 + (xx - center) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass))).astype(np.float32)
    high = high - float(high.min())

    grid_size = 21
    high_norm_for_mask = high / max(float(high.max()), 1e-6)
    grid = np.asarray(
        Image.fromarray((high_norm_for_mask * 255).astype(np.uint8)).resize((grid_size, grid_size), Image.Resampling.BOX),
        dtype=np.float32,
    )
    flat = grid.reshape(-1)
    keep = max(1, min(flat.size, int(math.ceil(flat.size * keep_ratio))))
    top_indices = np.argpartition(flat, flat.size - keep)[flat.size - keep :]
    mask_flat = np.zeros_like(flat, dtype=np.uint8)
    mask_flat[top_indices] = 1
    mask_grid = mask_flat.reshape(grid.shape)
    component_grid, connectivity = largest_component(mask_grid)
    selected_ratio = float(mask_grid.mean())
    reliability = math.sqrt(selected_ratio) * connectivity

    mask = np.asarray(
        Image.fromarray(mask_grid * 255).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0
    component = np.asarray(
        Image.fromarray(component_grid * 255).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0

    masked_high = high * mask
    removed_high = high * (1.0 - mask)
    shared_max = max(float(high.max()), 1e-6)

    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(mask_img)
    # component in green, selected mask in gray; this keeps the mask legible in print.
    component_overlay = Image.new("RGB", (size, size), (35, 190, 80))
    mask_img.paste(component_overlay, (0, 0), Image.fromarray((component * 180).astype(np.uint8), mode="L"))

    return {
        "original": original,
        "high": to_gray_image(high, shared_max),
        "mask": mask_img,
        "masked": to_gray_image(masked_high, shared_max),
        "removed": to_gray_image(removed_high, shared_max),
        "selected_ratio": selected_ratio,
        "connectivity": connectivity,
        "reliability": reliability,
        "removed_ratio": float(removed_high.sum() / max(float(high.sum()), 1e-6)),
        "kept_ratio": float(masked_high.sum() / max(float(high.sum()), 1e-6)),
    }


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(30, 30, 30)) -> None:
    draw.text(xy, text, fill=fill)


def make_board(title: str, records: list[dict[str, str]], out_path: Path, size: int, keep_ratio: float) -> list[dict[str, object]]:
    columns = [("original", "original"), ("FFT high", "high"), ("selected mask", "mask"), ("masked high", "masked"), ("removed high", "removed")]
    cell_w = size + 24
    cell_h = size + 50
    header_h = 56
    board = Image.new("RGB", (cell_w * len(columns), header_h + cell_h * len(records)), (248, 248, 248))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(34, 36, 44))
    draw_text(draw, (8, 8), title[:180], fill=(255, 255, 255))
    draw_text(draw, (8, 30), "FFT high / masked high / removed high use the same display scale", fill=(225, 225, 225))
    for col, (label, _key) in enumerate(columns):
        draw_text(draw, (col * cell_w + 8, header_h - 18), label, fill=(245, 245, 245))

    rows = []
    for row_idx, record in enumerate(records):
        views = hf_views(record["path"], size=size, keep_ratio=keep_ratio)
        y = header_h + row_idx * cell_h
        label = (
            f"{record['pid']}  R={views['reliability']:.3f}  "
            f"conn={views['connectivity']:.3f} kept={views['kept_ratio']:.2f} removed={views['removed_ratio']:.2f}"
        )
        draw_text(draw, (8, y + 6), label, fill=(20, 20, 20))
        for col, (_label, key) in enumerate(columns):
            board.paste(views[key], (col * cell_w + 12, y + 30))
        rows.append(
            {
                "pid": record["pid"],
                "path": record["path"],
                "reliability": f"{views['reliability']:.6f}",
                "connectivity": f"{views['connectivity']:.6f}",
                "selected_ratio": f"{views['selected_ratio']:.6f}",
                "kept_ratio": f"{views['kept_ratio']:.6f}",
                "removed_ratio": f"{views['removed_ratio']:.6f}",
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)
    return rows


def make_contact(paths: list[Path], out_path: Path) -> None:
    images = [Image.open(path).convert("RGB") for path in paths if path.exists()]
    if not images:
        return
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    sheet = Image.new("RGB", (width, height * len(images)), (245, 245, 245))
    for idx, image in enumerate(images):
        sheet.paste(image, (0, idx * height))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=94)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        records = load_manifest_records(args.manifest, args.split, args.include_gallery, args.repo_root, args.remote_root)
    elif args.scan_root:
        records = scan_records(args.scan_root)
    else:
        raise SystemExit("Provide --manifest or --scan-root")

    scored = []
    for record in records:
        try:
            views = hf_views(record["path"], size=args.image_size, keep_ratio=args.mask_ratio)
        except Exception:
            continue
        scored.append((float(views["reliability"]), record))
    if not scored:
        raise SystemExit("No readable images found")

    scored.sort(key=lambda item: item[0])
    n = min(args.max_examples, len(scored))
    low = [item[1] for item in scored[:n]]
    high = [item[1] for item in scored[-n:]][::-1]
    step = max(1, len(scored) // max(n, 1))
    spread = [item[1] for item in scored[::step]][:n]

    all_rows = []
    outputs = []
    for group, selected in [("high_reliability", high), ("low_reliability", low), ("spread_examples", spread)]:
        out = args.out_dir / f"{args.domain}_{group}_hf_removed_high.jpg"
        rows = make_board(f"{args.domain} {group}", selected, out, args.image_size, args.mask_ratio)
        for row in rows:
            row["group"] = group
        all_rows.extend(rows)
        outputs.append(out)

    make_contact(outputs, args.out_dir / f"{args.domain}_hf_removed_high_contact.jpg")
    write_tsv(args.out_dir / f"{args.domain}_hf_removed_high_cases.tsv", all_rows)
    report = {
        "domain": args.domain,
        "records": len(records),
        "readable": len(scored),
        "outputs": [str(path) for path in outputs],
        "contact": str(args.out_dir / f"{args.domain}_hf_removed_high_contact.jpg"),
    }
    (args.out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

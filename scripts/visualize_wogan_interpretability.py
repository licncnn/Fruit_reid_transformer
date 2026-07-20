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
    parser = argparse.ArgumentParser(description="Build Wogan interpretability visualizations for HF reliability.")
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
        default=Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/query_case_summary.tsv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/wogan_interpretability_v2"))
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    parser.add_argument("--max-mask-cases", type=int, default=6)
    parser.add_argument("--max-retrieval-cases", type=int, default=6)
    parser.add_argument(
        "--hide-board-text",
        action="store_true",
        help="Hide the explanatory title/subtitle on component boards and keep only column labels.",
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def localize_path(path: str, repo_root: Path) -> Path:
    text = str(path).replace("\\", "/")
    marker = "/Fruit_reid_transformer/"
    if marker in text:
        rel = text.split(marker, 1)[1]
        return repo_root / rel
    return Path(path)


def load_manifest(path: Path, split: str, repo_root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    query = [dict(item) for item in eval_payload["query"]]
    gallery = [dict(item) for item in eval_payload["gallery"]]
    for record in query + gallery:
        record["path"] = str(localize_path(record["path"], repo_root))
    return query, gallery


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


def grid_mask_from_high(high: np.ndarray, grid_size: int, keep_ratio: float) -> np.ndarray:
    grid = np.asarray(
        Image.fromarray((high * 255).astype(np.uint8)).resize((grid_size, grid_size), Image.Resampling.BOX),
        dtype=np.float32,
    )
    flat = grid.reshape(-1)
    keep = max(1, min(flat.size, int(math.ceil(flat.size * keep_ratio))))
    threshold = np.partition(flat, flat.size - keep)[flat.size - keep]
    return (grid >= threshold).astype(np.uint8)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    labels = np.zeros(mask.shape, dtype=np.int32)
    sizes: list[int] = []
    visited = np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    current = 0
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


def fruit_mask(rgb: np.ndarray) -> np.ndarray:
    # Lightweight fruit/body mask for explanation only: high saturation or non-bright-background pixels.
    arr = rgb.astype(np.float32) / 255.0
    maxc = arr.max(axis=2)
    minc = arr.min(axis=2)
    saturation = (maxc - minc) / np.maximum(maxc, 1e-6)
    value = maxc
    mask = ((saturation > 0.12) & (value > 0.08)).astype(np.uint8)
    return largest_binary_component(mask)


def largest_binary_component(mask: np.ndarray) -> np.ndarray:
    labels, sizes = connected_components(mask.astype(np.uint8))
    if not sizes:
        return mask.astype(np.uint8)
    largest = int(np.argmax(sizes)) + 1
    return (labels == largest).astype(np.uint8)


def erode_binary(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), radius, mode="constant")
    out = np.zeros_like(mask, dtype=np.uint8)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            patch = padded[y : y + radius * 2 + 1, x : x + radius * 2 + 1]
            out[y, x] = 1 if np.all(patch > 0) else 0
    return out


def upsample_grid(grid: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray((grid * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)) > 0


def component_label_image(labels: np.ndarray, sizes: list[int], size: int) -> Image.Image:
    palette = [
        (224, 48, 36),
        (36, 103, 224),
        (255, 181, 43),
        (36, 170, 95),
        (156, 81, 210),
        (50, 185, 210),
        (238, 103, 45),
    ]
    small = Image.new("RGB", labels.shape[::-1], (18, 18, 18))
    pixels = small.load()
    largest_label = int(np.argmax(sizes)) + 1 if sizes else 0
    for y in range(labels.shape[0]):
        for x in range(labels.shape[1]):
            label = int(labels[y, x])
            if label == 0:
                continue
            if label == largest_label:
                color = palette[0]
            else:
                color = palette[(label - 1) % len(palette)]
            pixels[x, y] = color
    return small.resize((size, size), Image.Resampling.NEAREST)


def hf_explain_views(path: str | Path, size: int = 192, keep_ratio: float = 0.50) -> dict[str, object]:
    original = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    high = high_frequency_map(original)
    mask_grid = grid_mask_from_high(high, 21, keep_ratio)
    labels, sizes = connected_components(mask_grid)
    total = int(mask_grid.sum())
    largest = max(sizes) if sizes else 0
    connectivity = largest / float(total) if total else 0.0
    selected_ratio = float(mask_grid.mean())
    reliability = math.sqrt(selected_ratio) * connectivity

    mask = upsample_grid(mask_grid, size).astype(np.float32)
    label_img = component_label_image(labels, sizes, size)
    largest_label = int(np.argmax(sizes)) + 1 if sizes else 0
    largest_mask = upsample_grid((labels == largest_label).astype(np.uint8), size).astype(np.float32) if largest_label else mask * 0

    rgb = np.asarray(original)
    body = fruit_mask(rgb)
    body = np.asarray(Image.fromarray((body * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)) > 0
    inner = erode_binary(body.astype(np.uint8), max(2, size // 18)).astype(bool)
    edge = body & (~inner)
    outside = ~body

    selected = mask > 0
    selected_total = max(int(selected.sum()), 1)
    inner_ratio = float((selected & inner).sum() / selected_total)
    edge_ratio = float((selected & edge).sum() / selected_total)
    outside_ratio = float((selected & outside).sum() / selected_total)
    fragmentation = len(sizes)

    high_img = Image.fromarray((high * 255).astype(np.uint8)).convert("RGB")
    overlay = original.copy()
    overlay.paste(Image.new("RGB", (size, size), (235, 55, 35)), (0, 0), Image.fromarray((mask * 80).astype(np.uint8)))
    overlay.paste(Image.new("RGB", (size, size), (35, 185, 80)), (0, 0), Image.fromarray((largest_mask * 125).astype(np.uint8)))
    removed = Image.fromarray((high * (1.0 - mask) * 255).astype(np.uint8)).convert("RGB")
    masked = Image.fromarray((high * mask * 255).astype(np.uint8)).convert("RGB")

    region_img = original.copy()
    inner_alpha = Image.fromarray((inner.astype(np.uint8) * 70), mode="L")
    edge_alpha = Image.fromarray((edge.astype(np.uint8) * 95), mode="L")
    outside_selected_alpha = Image.fromarray(((selected & outside).astype(np.uint8) * 130), mode="L")
    region_img.paste(Image.new("RGB", (size, size), (40, 180, 85)), (0, 0), inner_alpha)
    region_img.paste(Image.new("RGB", (size, size), (245, 165, 35)), (0, 0), edge_alpha)
    region_img.paste(Image.new("RGB", (size, size), (220, 45, 55)), (0, 0), outside_selected_alpha)

    return {
        "original": original,
        "high": high_img,
        "component": label_img,
        "overlay": overlay,
        "masked": masked,
        "removed": removed,
        "region": region_img,
        "reliability": reliability,
        "connectivity": connectivity,
        "selected_ratio": selected_ratio,
        "fragmentation": fragmentation,
        "inner_ratio": inner_ratio,
        "edge_ratio": edge_ratio,
        "outside_ratio": outside_ratio,
        "largest_component_cells": largest,
        "selected_cells": total,
    }


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(20, 20, 20)) -> None:
    draw.text(xy, text, fill=fill)


def bar_panel(metrics: dict[str, float], size: tuple[int, int] = (192, 192)) -> Image.Image:
    image = Image.new("RGB", size, (250, 250, 250))
    draw = ImageDraw.Draw(image)
    rows = [
        ("inner", metrics["inner_ratio"], (45, 165, 90)),
        ("edge", metrics["edge_ratio"], (232, 145, 35)),
        ("outside", metrics["outside_ratio"], (210, 45, 55)),
        ("conn", metrics["connectivity"], (65, 105, 210)),
    ]
    draw_text(draw, (8, 8), f"R={metrics['reliability']:.3f}")
    draw_text(draw, (8, 26), f"components={int(metrics['fragmentation'])}")
    y = 58
    for label, value, color in rows:
        draw_text(draw, (8, y), label)
        draw.rectangle([70, y + 3, 180, y + 15], outline=(210, 210, 210), fill=(235, 235, 235))
        draw.rectangle([70, y + 3, 70 + int(110 * value), y + 15], fill=color)
        draw_text(draw, (74, y + 18), f"{value:.2f}", fill=(70, 70, 70))
        y += 32
    return image


def mask_explanation_board(
    title: str,
    records: list[dict[str, str]],
    out_path: Path,
    keep_ratio: float,
    hide_board_text: bool = False,
) -> list[dict[str, object]]:
    columns = [
        ("original", "original"),
        ("FFT high", "high"),
        ("components", "component"),
        ("mask overlay", "overlay"),
    ]
    cell = 192
    label_h = 42
    header_h = 32 if hide_board_text else 64
    board = Image.new("RGB", (cell * len(columns), header_h + (cell + label_h) * len(records)), (246, 246, 246))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(32, 34, 42))
    if not hide_board_text:
        draw_text(draw, (10, 8), title, fill=(255, 255, 255))
        draw_text(draw, (10, 31), "component: red=largest connected domain; other colors=fragmented small domains", fill=(225, 225, 225))
    for idx, (label, _) in enumerate(columns):
        label_y = 9 if hide_board_text else 47
        draw_text(draw, (idx * cell + 8, label_y), label, fill=(235, 235, 235))

    rows: list[dict[str, object]] = []
    for row_idx, record in enumerate(records):
        y = header_h + row_idx * (cell + label_h)
        views = hf_explain_views(record["path"], size=cell, keep_ratio=keep_ratio)
        for col_idx, (_, key) in enumerate(columns):
            board.paste(views[key], (col_idx * cell, y))
        caption = (
            f"{record['pid']} | R={views['reliability']:.3f}, conn={views['connectivity']:.3f}, "
            f"inner={views['inner_ratio']:.2f}, edge={views['edge_ratio']:.2f}, "
            f"outside={views['outside_ratio']:.2f}, components={views['fragmentation']}"
        )
        draw.rectangle([0, y + cell, board.width, y + cell + label_h], fill=(255, 255, 255))
        draw_text(draw, (10, y + cell + 8), caption)
        rows.append(
            {
                "pid": record["pid"],
                "path": record["path"],
                "reliability": f"{views['reliability']:.6f}",
                "connectivity": f"{views['connectivity']:.6f}",
                "selected_ratio": f"{views['selected_ratio']:.6f}",
                "fragmentation": views["fragmentation"],
                "inner_ratio": f"{views['inner_ratio']:.6f}",
                "edge_ratio": f"{views['edge_ratio']:.6f}",
                "outside_ratio": f"{views['outside_ratio']:.6f}",
                "largest_component_cells": views["largest_component_cells"],
                "selected_cells": views["selected_cells"],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)
    return rows


def metric_for_path(path: str | Path, keep_ratio: float) -> dict[str, object]:
    views = hf_explain_views(path, size=160, keep_ratio=keep_ratio)
    return {k: views[k] for k in (
        "reliability",
        "connectivity",
        "selected_ratio",
        "fragmentation",
        "inner_ratio",
        "edge_ratio",
        "outside_ratio",
    )}


def retrieval_detail_board(
    title: str,
    cases: list[dict[str, object]],
    gallery: list[dict[str, str]],
    out_path: Path,
    keep_ratio: float,
) -> list[dict[str, object]]:
    # Each case: query/correct/wrong, with original+mask overlay+stats.
    cell = 150
    panel_w = cell * 3
    panel_h = 274
    header_h = 58
    board = Image.new("RGB", (panel_w * len(cases), header_h + panel_h * 3), (247, 247, 247))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(32, 34, 42))
    draw_text(draw, (10, 9), title, fill=(255, 255, 255))
    draw_text(draw, (10, 32), "Rows: query / correct gallery / wrong top1. Columns per item: original, mask overlay, stats.", fill=(225, 225, 225))

    rows: list[dict[str, object]] = []
    for case_idx, case in enumerate(cases):
        x0 = case_idx * panel_w
        items = [
            ("query", case["query"]),
            ("correct", case["correct"]),
            ("wrong", case["wrong"]),
        ]
        draw.rectangle([x0, header_h, x0 + panel_w - 1, header_h + panel_h * 3], outline=(210, 210, 210))
        draw_text(draw, (x0 + 8, header_h + 6), f"case {case_idx + 1}: {case['pid']}", fill=(15, 15, 15))
        for row_idx, (kind, record) in enumerate(items):
            y0 = header_h + row_idx * panel_h + 28
            views = hf_explain_views(record["path"], size=cell, keep_ratio=keep_ratio)
            board.paste(views["original"], (x0, y0))
            board.paste(views["overlay"], (x0 + cell, y0))
            board.paste(bar_panel(views, (cell, cell)), (x0 + cell * 2, y0))
            draw_text(draw, (x0 + 8, y0 + cell + 4), f"{kind}: {record['pid']}", fill=(10, 10, 10))
            draw_text(
                draw,
                (x0 + 8, y0 + cell + 20),
                f"R={views['reliability']:.3f}, conn={views['connectivity']:.2f}, in={views['inner_ratio']:.2f}, edge={views['edge_ratio']:.2f}",
                fill=(55, 55, 55),
            )
            rows.append(
                {
                    "case": case_idx + 1,
                    "kind": kind,
                    "pid": record["pid"],
                    "path": record["path"],
                    "query_pid": case["pid"],
                    "hf_no_region_rank": case.get("hf_no_region_rank", ""),
                    "hf_reliability_rank": case.get("hf_reliability_rank", ""),
                    "reliability": f"{views['reliability']:.6f}",
                    "connectivity": f"{views['connectivity']:.6f}",
                    "inner_ratio": f"{views['inner_ratio']:.6f}",
                    "edge_ratio": f"{views['edge_ratio']:.6f}",
                    "outside_ratio": f"{views['outside_ratio']:.6f}",
                    "fragmentation": views["fragmentation"],
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)
    return rows


def retrieval_detail_board_vertical(
    title: str,
    cases: list[dict[str, object]],
    out_path: Path,
    keep_ratio: float,
) -> list[dict[str, object]]:
    cell = 178
    stats_w = 178
    row_h = cell + 42
    case_h = row_h * 3 + 44
    width = cell * 2 + stats_w + 28
    header_h = 62
    board = Image.new("RGB", (width, header_h + case_h * len(cases)), (247, 247, 247))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, width, header_h], fill=(32, 34, 42))
    draw_text(draw, (10, 9), title, fill=(255, 255, 255))
    draw_text(draw, (10, 32), "Each case: query / correct gallery / wrong top1; columns: original, mask overlay, stats.", fill=(225, 225, 225))

    rows: list[dict[str, object]] = []
    for case_idx, case in enumerate(cases):
        base_y = header_h + case_idx * case_h
        draw.rectangle([0, base_y, width - 1, base_y + case_h - 1], outline=(205, 205, 205), fill=(255, 255, 255))
        draw_text(
            draw,
            (10, base_y + 10),
            f"case {case_idx + 1}: {case['pid']} | HFA-NoRW rank={case.get('hf_no_region_rank')} -> HFA-RW rank={case.get('hf_reliability_rank')}",
            fill=(15, 15, 15),
        )
        items = [("query", case["query"]), ("correct gallery", case["correct"]), ("wrong top1", case["wrong"])]
        for row_idx, (kind, record) in enumerate(items):
            y0 = base_y + 38 + row_idx * row_h
            views = hf_explain_views(record["path"], size=cell, keep_ratio=keep_ratio)
            board.paste(views["original"], (10, y0))
            board.paste(views["overlay"], (10 + cell + 8, y0))
            board.paste(bar_panel(views, (stats_w, cell)), (10 + cell * 2 + 16, y0))
            draw_text(draw, (10, y0 + cell + 5), f"{kind}: {record['pid']}", fill=(20, 20, 20))
            draw_text(
                draw,
                (10 + cell + 8, y0 + cell + 5),
                f"R={views['reliability']:.3f}, conn={views['connectivity']:.2f}, inner={views['inner_ratio']:.2f}, edge={views['edge_ratio']:.2f}, outside={views['outside_ratio']:.2f}",
                fill=(55, 55, 55),
            )
            rows.append(
                {
                    "case": case_idx + 1,
                    "kind": kind,
                    "pid": record["pid"],
                    "path": record["path"],
                    "query_pid": case["pid"],
                    "hf_no_region_rank": case.get("hf_no_region_rank", ""),
                    "hf_reliability_rank": case.get("hf_reliability_rank", ""),
                    "reliability": f"{views['reliability']:.6f}",
                    "connectivity": f"{views['connectivity']:.6f}",
                    "inner_ratio": f"{views['inner_ratio']:.6f}",
                    "edge_ratio": f"{views['edge_ratio']:.6f}",
                    "outside_ratio": f"{views['outside_ratio']:.6f}",
                    "fragmentation": views["fragmentation"],
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)
    return rows


def gallery_by_pid(gallery: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for record in gallery:
        grouped.setdefault(str(record["pid"]), []).append(record)
    return grouped


def pick_correct_gallery(pid: str, gallery_grouped: dict[str, list[dict[str, str]]]) -> dict[str, str] | None:
    records = gallery_grouped.get(pid, [])
    return records[0] if records else None


def case_explanation_score(case: dict[str, object], keep_ratio: float) -> float:
    correct = metric_for_path(case["correct"]["path"], keep_ratio)
    wrong = metric_for_path(case["wrong"]["path"], keep_ratio)
    return (
        (float(correct["inner_ratio"]) - float(wrong["inner_ratio"]))
        + (float(wrong["edge_ratio"]) + float(wrong["outside_ratio"]) - float(correct["edge_ratio"]) - float(correct["outside_ratio"]))
        + (float(correct["connectivity"]) - float(wrong["connectivity"]))
    )


def make_scatter(rows: list[dict[str, object]], out_path: Path) -> None:
    width, height = 760, 560
    margin_l, margin_r, margin_t, margin_b = 70, 30, 50, 70
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    image = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(image)
    draw.rectangle([margin_l, margin_t, margin_l + plot_w, margin_t + plot_h], outline=(185, 185, 185), fill=(248, 248, 248))
    draw_text(draw, (margin_l, 16), "Wogan HF reliability: connectivity vs internal coverage")
    draw_text(draw, (margin_l, height - 32), "x = connectivity")
    draw_text(draw, (8, margin_t + plot_h // 2), "y = inner coverage")

    for tick in range(6):
        v = tick / 5.0
        x = margin_l + int(v * plot_w)
        y = margin_t + plot_h - int(v * plot_h)
        draw.line([x, margin_t, x, margin_t + plot_h], fill=(228, 228, 228))
        draw.line([margin_l, y, margin_l + plot_w, y], fill=(228, 228, 228))
        draw_text(draw, (x - 8, margin_t + plot_h + 8), f"{v:.1f}", fill=(85, 85, 85))
        draw_text(draw, (margin_l - 42, y - 7), f"{v:.1f}", fill=(85, 85, 85))

    for row in rows:
        conn = float(row["connectivity"])
        inner = float(row["inner_ratio"])
        outside = float(row["outside_ratio"])
        reliability = float(row["reliability"])
        x = margin_l + int(conn * plot_w)
        y = margin_t + plot_h - int(inner * plot_h)
        if reliability >= 0.65:
            color = (34, 155, 75)
            radius = 5
        elif reliability <= 0.35:
            color = (208, 55, 55)
            radius = 5
        else:
            color = (92, 126, 210)
            radius = 3
        if outside > 0.15:
            color = (220, 125, 35)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=(255, 255, 255))

    legend = [
        ("high reliability", (34, 155, 75)),
        ("low reliability", (208, 55, 55)),
        ("outside-heavy", (220, 125, 35)),
        ("middle", (92, 126, 210)),
    ]
    lx, ly = width - 190, 70
    for idx, (label, color) in enumerate(legend):
        y = ly + idx * 24
        draw.ellipse([lx, y, lx + 12, y + 12], fill=color)
        draw_text(draw, (lx + 20, y - 2), label, fill=(60, 60, 60))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, quality=94)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    case_summary = args.case_summary if args.case_summary.is_absolute() else repo_root / args.case_summary
    out_dir = args.out_dir if args.out_dir.is_absolute() else repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    query, gallery = load_manifest(manifest, args.split, repo_root)
    case_rows = read_tsv(case_summary)
    for row in case_rows:
        row["path"] = str(localize_path(row["path"], repo_root))

    scored: list[dict[str, object]] = []
    for row in case_rows:
        metrics = metric_for_path(row["path"], args.mask_ratio)
        scored.append({**row, **metrics})
    write_tsv(out_dir / "wogan_query_reliability_region_stats.tsv", scored)
    make_scatter(scored, out_dir / "wogan_connectivity_inner_coverage_scatter.jpg")

    high_records = sorted(scored, key=lambda r: float(r["reliability"]), reverse=True)[: args.max_mask_cases]
    clean_high_records = sorted(
        scored,
        key=lambda r: (
            float(r["inner_ratio"]) - float(r["outside_ratio"]),
            float(r["reliability"]),
            float(r["connectivity"]),
        ),
        reverse=True,
    )[: args.max_mask_cases]
    low_records = sorted(
        scored,
        key=lambda r: (
            float(r["connectivity"]),
            -float(r["outside_ratio"]),
            float(r["reliability"]),
        ),
    )[: args.max_mask_cases]
    outside_records = sorted(scored, key=lambda r: float(r["outside_ratio"]), reverse=True)[: args.max_mask_cases]
    high_rows = mask_explanation_board(
        "High reliability: larger connected high-frequency domains, mostly inside fruit body",
        high_records,
        out_dir / "wogan_high_reliability_component_explain.jpg",
        args.mask_ratio,
        args.hide_board_text,
    )
    clean_high_rows = mask_explanation_board(
        "Clean high reliability: selected high-frequency regions are more internal and less background-leaking",
        clean_high_records,
        out_dir / "wogan_clean_high_reliability_component_explain.jpg",
        args.mask_ratio,
        args.hide_board_text,
    )
    low_rows = mask_explanation_board(
        "Low reliability: fragmented high-frequency domains and weaker spatial organization",
        low_records,
        out_dir / "wogan_low_reliability_component_explain.jpg",
        args.mask_ratio,
        args.hide_board_text,
    )
    outside_rows = mask_explanation_board(
        "Outside/edge-heavy examples: selected high-frequency response leaks to boundary or background",
        outside_records,
        out_dir / "wogan_edge_background_component_explain.jpg",
        args.mask_ratio,
        args.hide_board_text,
    )
    write_tsv(
        out_dir / "wogan_selected_component_cases.tsv",
        [{"group": "high", **row} for row in high_rows]
        + [{"group": "clean_high", **row} for row in clean_high_rows]
        + [{"group": "low", **row} for row in low_rows]
        + [{"group": "edge_background", **row} for row in outside_rows],
    )

    grouped_gallery = gallery_by_pid(gallery)
    q_by_index = {int(row["q_idx"]): row for row in case_rows}
    success = [
        row
        for row in case_rows
        if row.get("hf_no_region_top1_ok") == "False" and row.get("hf_reliability_top1_ok") == "True"
    ]
    success.sort(key=lambda r: int(r["hf_no_region_rank"]) - int(r["hf_reliability_rank"]), reverse=True)
    cases = []
    for row in success:
        correct = pick_correct_gallery(str(row["pid"]), grouped_gallery)
        wrong_pid = str(row["hf_no_region_top1_pid"])
        wrong = pick_correct_gallery(wrong_pid, grouped_gallery)
        if correct is None or wrong is None:
            continue
        cases.append(
            {
                "pid": row["pid"],
                "query": {"pid": row["pid"], "path": row["path"]},
                "correct": correct,
                "wrong": wrong,
                "hf_no_region_rank": row["hf_no_region_rank"],
                "hf_reliability_rank": row["hf_reliability_rank"],
            }
        )
        if len(cases) >= args.max_retrieval_cases:
            break
    retrieval_rows = retrieval_detail_board(
        "Cases where HFA-RW fixes HFA-NoRW: query / correct / wrong top1",
        cases,
        gallery,
        out_dir / "wogan_query_correct_wrong_hf_detail.jpg",
        args.mask_ratio,
    )
    retrieval_rows_vertical = retrieval_detail_board_vertical(
        "HFA-RW correction cases with HF reliability explanations",
        cases[:3],
        out_dir / "wogan_query_correct_wrong_hf_detail_vertical.jpg",
        args.mask_ratio,
    )
    curated_cases = sorted(cases, key=lambda case: case_explanation_score(case, args.mask_ratio), reverse=True)[:3]
    curated_retrieval_rows_vertical = retrieval_detail_board_vertical(
        "Curated correction cases: correct gallery has more organized/internal HF response than wrong top1",
        curated_cases,
        out_dir / "wogan_query_correct_wrong_hf_detail_curated.jpg",
        args.mask_ratio,
    )
    write_tsv(out_dir / "wogan_query_correct_wrong_hf_detail.tsv", retrieval_rows)
    write_tsv(out_dir / "wogan_query_correct_wrong_hf_detail_vertical.tsv", retrieval_rows_vertical)
    write_tsv(out_dir / "wogan_query_correct_wrong_hf_detail_curated.tsv", curated_retrieval_rows_vertical)

    report = {
        "manifest": str(manifest),
        "case_summary": str(case_summary),
        "num_query": len(query),
        "num_gallery": len(gallery),
        "outputs": {
            "high_component": str(out_dir / "wogan_high_reliability_component_explain.jpg"),
            "clean_high_component": str(out_dir / "wogan_clean_high_reliability_component_explain.jpg"),
            "low_component": str(out_dir / "wogan_low_reliability_component_explain.jpg"),
            "edge_background_component": str(out_dir / "wogan_edge_background_component_explain.jpg"),
            "scatter": str(out_dir / "wogan_connectivity_inner_coverage_scatter.jpg"),
            "retrieval_detail": str(out_dir / "wogan_query_correct_wrong_hf_detail.jpg"),
            "retrieval_detail_vertical": str(out_dir / "wogan_query_correct_wrong_hf_detail_vertical.jpg"),
            "retrieval_detail_curated": str(out_dir / "wogan_query_correct_wrong_hf_detail_curated.jpg"),
        },
    }
    (out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

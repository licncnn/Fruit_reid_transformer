from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from posthoc_ccr_fusion_self_removal import (  # noqa: E402
    compute_self_removal_metrics,
    extract_model_features,
    mask_for_record,
    records_for_split,
    row_normalize_dist,
    write_tsv,
)
from posthoc_ccr_region_fusion_self_removal import (  # noqa: E402
    candidate_refine_fusion,
    ccr_regions_for_record,
    component_dist_matrix,
    cosine_dist,
    dataset_gates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize queries most improved by CCR region fusion.")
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
    parser.add_argument("--scheme", choices=("masked_hist", "region_stats", "component_match"), default="masked_hist")
    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--gate-percentile", type=float, default=0.0)
    parser.add_argument("--candidate-topk", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--rank-topk", type=int, default=5)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def per_query_map(per_query: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    return {int(item["index"]): item for item in per_query}


def first_positive_rank(item: dict[str, object]) -> int:
    value = item.get("first_positive_rank")
    return int(value) if value is not None else 9999


def read_rgb(path: str, size: int = 150) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def mask_overlay(record: dict[str, str], mask_root: Path | None, size: int = 150) -> Image.Image:
    image = Image.open(record["path"]).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    mask = mask_for_record(record, mask_root, (size, size), size)
    arr = np.asarray(image).astype(np.float32)
    overlay = arr.copy()
    overlay[mask] = 0.65 * overlay[mask] + 0.35 * np.asarray([0, 180, 255], dtype=np.float32)
    edge = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150) > 0
    overlay[edge] = np.asarray([255, 80, 0], dtype=np.float32)
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def hist_panel(record: dict[str, str], mask_root: Path | None, width: int = 330, height: int = 150) -> Image.Image:
    image = Image.open(record["path"]).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    mask = mask_for_record(record, mask_root, (224, 224), 224)
    if mask.sum() < 32:
        mask = np.ones((224, 224), dtype=bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    channels = [
        ("L", lab[:, :, 0] / 100.0, (65, 105, 225)),
        ("a", (lab[:, :, 1] + 128.0) / 255.0, (220, 20, 60)),
        ("b", (lab[:, :, 2] + 128.0) / 255.0, (255, 170, 0)),
        ("S", hsv[:, :, 1], (46, 139, 87)),
        ("H", hsv[:, :, 0] / 360.0, (138, 43, 226)),
    ]
    panel = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    font = load_font(11)
    bins = 24
    cell_w = width // len(channels)
    for ci, (label, values, color) in enumerate(channels):
        x0 = ci * cell_w + 6
        y0 = 20
        w = cell_w - 12
        h = height - 34
        draw.text((x0, 4), label, fill=(20, 20, 20), font=font)
        hist, _ = np.histogram(values[mask], bins=bins, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        hist /= max(1.0, float(hist.max()))
        for bi, v in enumerate(hist):
            bx0 = x0 + int(bi * w / bins)
            bx1 = x0 + int((bi + 1) * w / bins) - 1
            by1 = y0 + h
            by0 = by1 - int(v * h)
            draw.rectangle([bx0, by0, bx1, by1], fill=color)
        draw.rectangle([x0, y0, x0 + w, y0 + h], outline=(180, 180, 180))
    return panel


def draw_thumb(draw: ImageDraw.ImageDraw, canvas: Image.Image, record: dict[str, str], xy: tuple[int, int], title: str, match: bool, dist: float) -> None:
    font = load_font(12)
    small = load_font(10)
    thumb = read_rgb(record["path"], 130)
    x, y = xy
    border = (30, 170, 70) if match else (210, 60, 50)
    canvas.paste(thumb, (x + 4, y + 22))
    draw.rectangle([x + 2, y + 20, x + 136, y + 154], outline=border, width=4)
    draw.text((x + 2, y + 2), title[:22], fill=(20, 20, 20), font=font)
    draw.text((x + 4, y + 158), f"{record['pid']} d={dist:.3f}", fill=(40, 40, 40), font=small)


def make_board(
    query_index: int,
    records: list[dict[str, str]],
    hfa_item: dict[str, object],
    fused_item: dict[str, object],
    color_item: dict[str, object],
    mask_root: Path | None,
    out_path: Path,
    alpha: float,
    scheme: str,
) -> None:
    font = load_font(16)
    small = load_font(12)
    query = records[query_index]
    board = Image.new("RGB", (1180, 640), (250, 250, 250))
    draw = ImageDraw.Draw(board)
    title = (
        f"Query {query_index} pid={query['pid']} | {scheme} alpha={alpha} | "
        f"AP {float(hfa_item['ap']):.3f}->{float(fused_item['ap']):.3f} "
        f"INP {float(hfa_item['inp']):.3f}->{float(fused_item['inp']):.3f} "
        f"first+ {first_positive_rank(hfa_item)}->{first_positive_rank(fused_item)}"
    )
    draw.text((18, 12), title, fill=(10, 10, 10), font=font)
    draw.text((24, 52), "Query", fill=(30, 30, 30), font=font)
    board.paste(read_rgb(query["path"], 150), (24, 80))
    draw.text((24, 238), str(Path(query["path"]).name)[:34], fill=(40, 40, 40), font=small)
    draw.text((190, 52), "Foreground mask", fill=(30, 30, 30), font=font)
    board.paste(mask_overlay(query, mask_root, 150), (190, 80))
    draw.text((360, 52), "Lab/HSV foreground hist", fill=(30, 30, 30), font=font)
    board.paste(hist_panel(query, mask_root, 330, 150), (360, 80))

    draw.text((24, 280), "HFA top-5", fill=(30, 30, 30), font=font)
    draw.text((24, 462), "HFA + color top-5", fill=(30, 30, 30), font=font)
    for row_y, item in [(300, hfa_item), (482, fused_item)]:
        for idx, top in enumerate(item["topk"][:5]):
            record = records[int(top["index"])]
            draw_thumb(
                draw,
                board,
                record,
                (24 + idx * 225, row_y),
                f"R{int(top['rank'])}",
                bool(top["match"]),
                float(top["distance"]),
            )
    draw.text((720, 88), "Color-only top-5", fill=(30, 30, 30), font=font)
    for idx, top in enumerate(color_item["topk"][:3]):
        record = records[int(top["index"])]
        draw_thumb(
            draw,
            board,
            record,
            (720 + idx * 145, 108),
            f"C{int(top['rank'])}",
            bool(top["match"]),
            float(top["distance"]),
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=95)


def make_contact_sheet(paths: list[Path], out_path: Path, cols: int = 2) -> None:
    if not paths:
        return
    images = [Image.open(path).convert("RGB") for path in paths]
    thumb_w = 590
    scaled = []
    for image in images:
        ratio = thumb_w / image.width
        scaled.append(image.resize((thumb_w, int(image.height * ratio)), Image.Resampling.LANCZOS))
    rows = (len(scaled) + cols - 1) // cols
    cell_h = max(image.height for image in scaled)
    sheet = Image.new("RGB", (cols * thumb_w, rows * cell_h), (245, 245, 245))
    for idx, image in enumerate(scaled):
        x = (idx % cols) * thumb_w
        y = (idx // cols) * cell_h
        sheet.paste(image, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload, records = records_for_split(args.manifest, args.split)
    hfa_dist, pids = extract_model_features(args, payload, records)
    hfa_norm = row_normalize_dist(hfa_dist)
    _hfa_metrics, hfa_per_query = compute_self_removal_metrics(hfa_dist, pids, records=records, topk=max(args.rank_topk, 10))

    region_payloads = [ccr_regions_for_record(record, args) for record in records]
    if args.scheme == "masked_hist":
        color_features = np.stack([item["masked_hist"] for item in region_payloads], axis=0)
        color_dist = cosine_dist(color_features)
    elif args.scheme == "region_stats":
        color_features = np.stack([item["region_stats"] for item in region_payloads], axis=0)
        color_dist = cosine_dist(color_features)
    else:
        color_dist = component_dist_matrix(region_payloads)
    color_norm = row_normalize_dist(color_dist)
    metas = [item["meta"] for item in region_payloads]
    gates = dataset_gates(metas, args.gate_percentile)
    fused = candidate_refine_fusion(hfa_norm, color_norm, gates, args.alpha, args.candidate_topk)
    _fused_metrics, fused_per_query = compute_self_removal_metrics(fused, pids, records=records, topk=max(args.rank_topk, 10))
    _color_metrics, color_per_query = compute_self_removal_metrics(color_dist, pids, records=records, topk=max(args.rank_topk, 10))

    hfa_by = per_query_map(hfa_per_query)
    fused_by = per_query_map(fused_per_query)
    color_by = per_query_map(color_per_query)
    rows = []
    for index in sorted(hfa_by):
        before = hfa_by[index]
        after = fused_by[index]
        row = {
            "index": index,
            "pid": records[index]["pid"],
            "path": records[index]["path"],
            "ap_before": float(before["ap"]),
            "ap_after": float(after["ap"]),
            "delta_ap": float(after["ap"]) - float(before["ap"]),
            "inp_before": float(before["inp"]),
            "inp_after": float(after["inp"]),
            "delta_inp": float(after["inp"]) - float(before["inp"]),
            "rank1_before": bool(before["rank1"]),
            "rank1_after": bool(after["rank1"]),
            "first_pos_before": first_positive_rank(before),
            "first_pos_after": first_positive_rank(after),
            "hardest_pos_before": int(before["hardest_positive_rank"]),
            "hardest_pos_after": int(after["hardest_positive_rank"]),
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["delta_ap"], row["delta_inp"]), reverse=True)
    write_tsv(args.out_dir / "top_query_improvements.tsv", rows)

    board_paths = []
    for rank, row in enumerate(rows[: args.top_n], start=1):
        index = int(row["index"])
        out_path = args.out_dir / "boards" / f"improve_{rank:02d}_idx{index}_pid{row['pid']}.jpg"
        make_board(
            index,
            records,
            hfa_by[index],
            fused_by[index],
            color_by[index],
            args.mask_root,
            out_path,
            args.alpha,
            args.scheme,
        )
        board_paths.append(out_path)
    make_contact_sheet(board_paths[: min(len(board_paths), 8)], args.out_dir / "top_improvements_contact_sheet.jpg", cols=2)

    report = {
        "scheme": args.scheme,
        "alpha": args.alpha,
        "gate_percentile": args.gate_percentile,
        "candidate_topk": args.candidate_topk,
        "top_rows": rows[: args.top_n],
        "contact_sheet": str(args.out_dir / "top_improvements_contact_sheet.jpg"),
        "boards": [str(path) for path in board_paths],
    }
    (args.out_dir / "visual_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

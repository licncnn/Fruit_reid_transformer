from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visualize_corn_cdeltae_stage import (
    build_maps,
    heatmap,
    mask_path_for,
    normalize_map,
    overlay,
    read_mask,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RecordShim:
    def __init__(self, path: Path, image_root: Path) -> None:
        self.path = path
        self.rel = path.resolve().relative_to(image_root.resolve())
        self.pid = self.rel.parts[0]


def load_font(size: int) -> ImageFont.ImageFont:
    for raw in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"):
        path = Path(raw)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def resolve_image_path(raw: str, image_root: Path) -> Path:
    text = str(raw)
    parsed = PureWindowsPath(text) if "\\" in text else PurePosixPath(text)
    parts = parsed.parts
    if len(parts) >= 2:
        candidate = image_root / parts[-2] / parts[-1]
        if candidate.exists():
            return candidate
    candidate = Path(text)
    if candidate.exists():
        return candidate
    matches = list(image_root.rglob(parsed.name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Cannot resolve image path: {raw}")


def top_positive(query: dict[str, object]) -> dict[str, object] | None:
    for item in query.get("topk", []):
        if item.get("match"):
            return item
    return None


def top_negative(query: dict[str, object]) -> dict[str, object] | None:
    for item in query.get("topk", []):
        if not item.get("match"):
            return item
    return None


def to_square(image: Image.Image, fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def fit_text(text: str, width: int, font: ImageFont.ImageFont) -> str:
    dummy = Image.new("RGB", (8, 8))
    draw = ImageDraw.Draw(dummy)
    if draw.textbbox((0, 0), text, font=font)[2] <= width:
        return text
    for length in range(len(text), 4, -1):
        candidate = text[:length] + "..."
        if draw.textbbox((0, 0), candidate, font=font)[2] <= width:
            return candidate
    return text[:4] + "..."


def cdeltae_panels(path: Path, image_root: Path, mask_root: Path) -> tuple[Image.Image, Image.Image]:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image)
    record = RecordShim(path, image_root)
    mask = read_mask(mask_path_for(record, mask_root), image.size)
    maps = build_maps(rgb, mask, kernel=33, nonhf_mode="weak", inner_radius=6)
    return overlay(image, maps["HF"]), overlay(image, maps["C_deltaE"])


def plain_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def make_case_row(
    row_label: str,
    base_query: dict[str, object],
    color_query: dict[str, object],
    image_root: Path,
    mask_root: Path,
) -> tuple[str, list[tuple[str, Image.Image]]]:
    query_path = resolve_image_path(str(color_query["path"]), image_root)
    color_pos = top_positive(color_query)
    base_pos = top_positive(base_query)
    color_neg = top_negative(color_query)
    base_neg = top_negative(base_query)
    positive_item = color_pos or base_pos
    negative_before = base_neg or color_neg
    negative_after = color_neg or base_neg

    panels: list[tuple[str, Image.Image]] = [("Query", plain_image(query_path))]
    hf_panel, cdeltae_panel = cdeltae_panels(query_path, image_root, mask_root)
    panels.extend([("HF", hf_panel), ("C_deltaE", cdeltae_panel)])

    if positive_item is not None:
        panels.append(("Positive", plain_image(resolve_image_path(str(positive_item["path"]), image_root))))
    if negative_before is not None:
        panels.append(("Top neg HFA", plain_image(resolve_image_path(str(negative_before["path"]), image_root))))
    if negative_after is not None:
        panels.append(("Top neg C", plain_image(resolve_image_path(str(negative_after["path"]), image_root))))
    return row_label, panels


def make_grid(rows: list[tuple[str, list[tuple[str, Image.Image]]]], out_path: Path, thumb: int = 178) -> None:
    if not rows:
        return
    title_h = 34
    row_label_w = 250
    columns = max(len(panels) for _label, panels in rows)
    width = row_label_w + columns * thumb
    height = title_h + len(rows) * (thumb + title_h)
    board = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(board)
    font = load_font(15)
    small = load_font(12)

    for col, (title, _image) in enumerate(rows[0][1]):
        x = row_label_w + col * thumb
        draw.rectangle((x, 0, x + thumb, title_h), fill=(242, 242, 242), outline=(220, 220, 220))
        draw.text((x + 7, 8), fit_text(title, thumb - 14, font), fill=(0, 0, 0), font=font)

    for row_idx, (label, panels) in enumerate(rows):
        y = title_h + row_idx * (thumb + title_h)
        draw.rectangle((0, y, row_label_w, y + thumb + title_h), fill=(248, 248, 248), outline=(225, 225, 225))
        for line_idx, line in enumerate(label.splitlines()[:7]):
            draw.text((8, y + 8 + line_idx * 16), fit_text(line, row_label_w - 16, small), fill=(0, 0, 0), font=small)
        for col, (title, image) in enumerate(panels):
            x = row_label_w + col * thumb
            draw.rectangle((x, y, x + thumb, y + title_h), fill=(250, 250, 250), outline=(230, 230, 230))
            draw.text((x + 7, y + 8), fit_text(title, thumb - 14, small), fill=(60, 60, 60), font=small)
            panel = to_square(image).resize((thumb, thumb), Image.Resampling.BILINEAR)
            board.paste(panel, (x, y + title_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)


def query_lookup(payload: dict[str, object]) -> dict[int, dict[str, object]]:
    return {int(item["index"]): item for item in payload.get("per_query", [])}


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(field, "")) for field in fields) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize improved/degraded corn self-removal cases.")
    parser.add_argument("--baseline-json", type=Path, required=True)
    parser.add_argument("--color-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=12)
    args = parser.parse_args()

    base = json.loads(args.baseline_json.read_text(encoding="utf-8"))
    color = json.loads(args.color_json.read_text(encoding="utf-8"))
    base_queries = query_lookup(base)
    color_queries = query_lookup(color)

    rows: list[dict[str, object]] = []
    for index, color_query in color_queries.items():
        base_query = base_queries.get(index)
        if base_query is None:
            continue
        delta_ap = float(color_query["ap"]) - float(base_query["ap"])
        delta_inp = float(color_query["inp"]) - float(base_query["inp"])
        rows.append(
            {
                "index": index,
                "pid": color_query["pid"],
                "path": color_query["path"],
                "base_ap": float(base_query["ap"]),
                "color_ap": float(color_query["ap"]),
                "delta_ap": delta_ap,
                "base_inp": float(base_query["inp"]),
                "color_inp": float(color_query["inp"]),
                "delta_inp": delta_inp,
                "base_first_positive_rank": base_query.get("first_positive_rank"),
                "color_first_positive_rank": color_query.get("first_positive_rank"),
                "base_rank1": base_query.get("rank1"),
                "color_rank1": color_query.get("rank1"),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "corn_stage55_paired_query_delta.tsv", rows)

    improved = sorted(rows, key=lambda row: (float(row["delta_inp"]), float(row["delta_ap"])), reverse=True)[
        : args.max_rows
    ]
    degraded = sorted(rows, key=lambda row: (float(row["delta_inp"]), float(row["delta_ap"])))[: args.max_rows]
    rank1_fixed = [
        row
        for row in sorted(rows, key=lambda item: float(item["delta_ap"]), reverse=True)
        if str(row_bool(row["base_rank1"])) == "False" and str(row_bool(row["color_rank1"])) == "True"
    ][: args.max_rows]

    def board_rows(items: list[dict[str, object]], kind: str) -> list[tuple[str, list[tuple[str, Image.Image]]]]:
        out: list[tuple[str, list[tuple[str, Image.Image]]]] = []
        for item in items:
            index = int(item["index"])
            label = (
                f"{kind} idx={index} pid={item['pid']}\n"
                f"dAP={float(item['delta_ap']):+.3f} dINP={float(item['delta_inp']):+.3f}\n"
                f"AP {float(item['base_ap']):.3f}->{float(item['color_ap']):.3f}\n"
                f"INP {float(item['base_inp']):.3f}->{float(item['color_inp']):.3f}\n"
                f"FP rank {item['base_first_positive_rank']}->{item['color_first_positive_rank']}"
            )
            out.append(make_case_row(label, base_queries[index], color_queries[index], args.image_root, args.mask_root))
        return out

    make_grid(board_rows(improved, "improved"), args.out_dir / "corn_stage55_improved_cases.jpg")
    make_grid(board_rows(degraded, "degraded"), args.out_dir / "corn_stage55_degraded_cases.jpg")
    make_grid(board_rows(rank1_fixed, "rank1-fixed"), args.out_dir / "corn_stage55_rank1_fixed_cases.jpg")

    summary = {
        "baseline_json": str(args.baseline_json),
        "color_json": str(args.color_json),
        "queries": len(rows),
        "mean_delta_ap": float(np.mean([float(row["delta_ap"]) for row in rows])) if rows else 0.0,
        "mean_delta_inp": float(np.mean([float(row["delta_inp"]) for row in rows])) if rows else 0.0,
        "ap_win": int(sum(float(row["delta_ap"]) > 1e-9 for row in rows)),
        "ap_loss": int(sum(float(row["delta_ap"]) < -1e-9 for row in rows)),
        "inp_win": int(sum(float(row["delta_inp"]) > 1e-9 for row in rows)),
        "inp_loss": int(sum(float(row["delta_inp"]) < -1e-9 for row in rows)),
    }
    (args.out_dir / "corn_stage55_visual_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def row_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("true", "1", "yes")


if __name__ == "__main__":
    main()

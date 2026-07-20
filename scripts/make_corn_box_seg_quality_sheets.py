from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def load_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def build_pair_sheet(rows: list[dict], out_path: Path, title: str, limit: int, columns: int = 3) -> None:
    selected = rows[:limit]
    thumb = (210, 300)
    pair_w = thumb[0] * 2
    label_h = 58
    header_h = 36
    sheet_rows = max(1, int(math.ceil(len(selected) / columns)))
    sheet = Image.new("RGB", (columns * pair_w, header_h + sheet_rows * (thumb[1] + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(0, 0, 0))
    for index, row in enumerate(selected):
        col = index % columns
        rr = index // columns
        x = col * pair_w
        y = header_h + rr * (thumb[1] + label_h)
        box = make_thumb(Path(row["box_overlay"]), thumb)
        seg = make_thumb(Path(row["overlay"]), thumb)
        sheet.paste(box, (x, y))
        sheet.paste(seg, (x + thumb[0], y))
        label = (
            f"{row.get('pid', '')} score={float(row.get('box_score', 0.0)):.2f} "
            f"cand={int(row.get('box_candidates', 0))} mask={float(row.get('mask_coverage', 0.0)):.2f}"
        )
        draw.text((x + 4, y + thumb[1] + 4), label, fill=(0, 0, 0))
        draw.text((x + 4, y + thumb[1] + 24), Path(row["source"]).name[:50], fill=(0, 0, 0))
        draw.text((x + 4, y + thumb[1] + 42), "left: YOLO-box   right: YOLO-seg mask", fill=(80, 80, 80))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def one_per_pid(rows: list[dict]) -> list[dict]:
    selected: list[dict] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: (str(item.get("pid", "")), str(item.get("source", "")))):
        pid = str(row.get("pid", ""))
        if pid in seen:
            continue
        selected.append(row)
        seen.add(pid)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build corn YOLO-box + YOLO-seg paired quality sheets.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    by_source = sorted(rows, key=lambda item: str(item.get("source", "")))
    build_pair_sheet(by_source, args.out_dir / "box_seg_pair_sheet_first.jpg", "YOLO-box + YOLO-seg first samples", args.limit)
    build_pair_sheet(one_per_pid(rows), args.out_dir / "box_seg_pair_sheet_each_id.jpg", "YOLO-box + YOLO-seg one sample per ID", min(args.limit, len(rows)))

    low_box = sorted(rows, key=lambda item: float(item.get("box_score", 0.0)))
    high_mask = sorted(rows, key=lambda item: float(item.get("mask_coverage", 0.0)), reverse=True)
    low_mask = sorted(rows, key=lambda item: float(item.get("mask_coverage", 0.0)))
    multi = sorted(rows, key=lambda item: (int(item.get("box_candidates", 0)), float(item.get("mask_coverage", 0.0))), reverse=True)
    build_pair_sheet(low_box, args.out_dir / "box_seg_pair_sheet_low_box_score.jpg", "Risk cases: low YOLO-box score", min(args.limit, len(low_box)))
    build_pair_sheet(high_mask, args.out_dir / "box_seg_pair_sheet_high_mask.jpg", "Risk cases: high mask coverage", min(args.limit, len(high_mask)))
    build_pair_sheet(low_mask, args.out_dir / "box_seg_pair_sheet_low_mask.jpg", "Risk cases: low mask coverage", min(args.limit, len(low_mask)))
    build_pair_sheet(multi, args.out_dir / "box_seg_pair_sheet_multi_candidate.jpg", "Risk cases: many YOLO-box candidates", min(args.limit, len(multi)))
    print(f"Wrote pair sheets to {args.out_dir}")


if __name__ == "__main__":
    main()

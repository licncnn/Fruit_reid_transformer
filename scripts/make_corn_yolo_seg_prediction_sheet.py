from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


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
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def build_sheet(rows: list[dict], out_path: Path, title: str, limit: int, columns: int = 5) -> None:
    selected = rows[:limit]
    thumb_size = (220, 320)
    label_h = 42
    rows_count = int(math.ceil(len(selected) / columns))
    sheet = Image.new("RGB", (columns * thumb_size[0], rows_count * (thumb_size[1] + label_h) + 36), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(0, 0, 0))
    for index, row in enumerate(selected):
        col = index % columns
        rr = index // columns
        x = col * thumb_size[0]
        y = 36 + rr * (thumb_size[1] + label_h)
        overlay = make_thumb(Path(row["overlay"]), thumb_size)
        sheet.paste(overlay, (x, y))
        label = f'{row.get("pid", "")}  {Path(row["source"]).name[:24]}'
        draw.text((x + 4, y + thumb_size[1] + 4), label, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a contact sheet for corn YOLO-seg prediction overlays.")
    parser.add_argument("--manifest", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v1/manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_yolo_visible_seg_pred_v1"))
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    rows_by_pid = sorted(rows, key=lambda item: (item.get("pid", ""), item.get("source", "")))
    every_pid: list[dict] = []
    seen: set[str] = set()
    for row in rows_by_pid:
        pid = row.get("pid", "")
        if pid not in seen:
            every_pid.append(row)
            seen.add(pid)
    build_sheet(rows_by_pid, args.out_dir / "corn_visible_pred_overlay_sheet_first60.jpg", "corn_visible YOLO-seg predictions: first 60", args.limit)
    build_sheet(every_pid, args.out_dir / "corn_visible_pred_overlay_sheet_each_id.jpg", "corn_visible YOLO-seg predictions: one sample per ID", min(len(every_pid), args.limit))
    print(f"Wrote sheets to {args.out_dir}")


if __name__ == "__main__":
    main()

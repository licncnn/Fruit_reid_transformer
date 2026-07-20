from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_rows(root: Path) -> dict[str, dict]:
    rows = {}
    with (root / "manifest.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["source"]] = row
    return rows


def thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Make side-by-side v1/v2 overlay comparison for selected sources.")
    parser.add_argument("--v1-root", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v1"))
    parser.add_argument("--v2-root", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v2"))
    parser.add_argument("--paired", type=Path, default=Path("outputs/analysis/corn_yolo_visible_seg_pred_v2/corn_visible_v1_v2_area_paired.tsv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/analysis/corn_yolo_visible_seg_pred_v2/corn_visible_v1_v2_compare_low_area_fixed.jpg"))
    args = parser.parse_args()

    v1 = load_rows(args.v1_root)
    v2 = load_rows(args.v2_root)
    selected: list[tuple[str, float, float]] = []
    with args.paired.open("r", encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            source, _pid, a1, a2, _delta = line.rstrip("\n").split("\t")
            a1f = float(a1)
            a2f = float(a2)
            if a1f <= 0 or (0 < a1f < 0.15):
                selected.append((source, a1f, a2f))
    selected = selected[:12]
    cell = (220, 320)
    label_h = 58
    cols = 2
    row_w = cols * cell[0]
    sheet = Image.new("RGB", (row_w, len(selected) * (cell[1] + label_h) + 36), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), "v1 vs v2: low/empty mask cases fixed by round2 labels", fill=(0, 0, 0))
    for i, (source, a1, a2) in enumerate(selected):
        y = 36 + i * (cell[1] + label_h)
        row1 = v1[source]
        row2 = v2[source]
        sheet.paste(thumb(Path(row1["overlay"]), cell), (0, y))
        sheet.paste(thumb(Path(row2["overlay"]), cell), (cell[0], y))
        draw.text((4, y + cell[1] + 4), f"v1 area={a1:.3f}", fill=(0, 0, 0))
        draw.text((cell[0] + 4, y + cell[1] + 4), f"v2 area={a2:.3f}", fill=(0, 0, 0))
        draw.text((4, y + cell[1] + 24), Path(source).name[:34], fill=(0, 0, 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=92)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

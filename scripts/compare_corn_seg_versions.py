from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw


def load_manifest(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["source_rel"])] = row
    return rows


def make_thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def summarize(rows: list[dict], prefix: str) -> dict[str, float]:
    coverages = [float(row.get(f"{prefix}_coverage", 0.0)) for row in rows]
    deltas = [float(row.get("delta_coverage", 0.0)) for row in rows]
    return {
        f"{prefix}_mean": mean(coverages) if coverages else 0.0,
        f"{prefix}_median": median(coverages) if coverages else 0.0,
        f"{prefix}_min": min(coverages) if coverages else 0.0,
        f"{prefix}_max": max(coverages) if coverages else 0.0,
        f"{prefix}_low_lt015": sum(value < 0.15 for value in coverages),
        f"{prefix}_high_gt085": sum(value > 0.85 for value in coverages),
        "delta_mean": mean(deltas) if deltas else 0.0,
        "delta_median": median(deltas) if deltas else 0.0,
    }


def write_stats(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "corn_seg_v4_v5_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "source_rel",
            "pid",
            "v4_coverage",
            "v5_coverage",
            "delta_coverage",
            "v4_box_score",
            "v5_box_score",
            "v4_seg_imgsz",
            "v5_seg_imgsz",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    summary = summarize(rows, "v4")
    summary.update(summarize(rows, "v5"))
    summary["count"] = len(rows)
    summary["improved_coverage_gt002"] = sum(float(row["delta_coverage"]) > 0.02 for row in rows)
    summary["reduced_coverage_lt_neg002"] = sum(float(row["delta_coverage"]) < -0.02 for row in rows)
    (out_dir / "corn_seg_v4_v5_comparison.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_sheet(rows: list[dict], out_path: Path, title: str, limit: int) -> None:
    selected = rows[:limit]
    columns = 2
    thumb = (190, 280)
    block_w = thumb[0] * 3
    label_h = 70
    header_h = 42
    sheet_rows = max(1, math.ceil(len(selected) / columns))
    sheet = Image.new("RGB", (columns * block_w, header_h + sheet_rows * (thumb[1] + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 12), title, fill=(0, 0, 0))
    for index, row in enumerate(selected):
        col = index % columns
        rr = index // columns
        x = col * block_w
        y = header_h + rr * (thumb[1] + label_h)
        for offset, key in enumerate(["box_overlay", "v4_overlay", "v5_overlay"]):
            sheet.paste(make_thumb(Path(row[key]), thumb), (x + offset * thumb[0], y))
        label1 = (
            f"{row['pid']}  v4={float(row['v4_coverage']):.3f} "
            f"v5={float(row['v5_coverage']):.3f} d={float(row['delta_coverage']):+.3f}"
        )
        label2 = Path(str(row["source_rel"])).name[:72]
        draw.text((x + 4, y + thumb[1] + 4), label1, fill=(0, 0, 0))
        draw.text((x + 4, y + thumb[1] + 24), "left: YOLO-box  mid: v4 mask  right: v5 mask", fill=(80, 80, 80))
        draw.text((x + 4, y + thumb[1] + 44), label2, fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare corn YOLO-seg manifests and build v4/v5 visual sheets.")
    parser.add_argument("--old-manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    old_rows = load_manifest(args.old_manifest)
    new_rows = load_manifest(args.new_manifest)
    joined: list[dict] = []
    for source_rel in sorted(set(old_rows) & set(new_rows)):
        old = old_rows[source_rel]
        new = new_rows[source_rel]
        joined.append(
            {
                "source_rel": source_rel,
                "pid": str(new.get("pid", "")),
                "box_overlay": str(new["box_overlay"]),
                "v4_overlay": str(old["overlay"]),
                "v5_overlay": str(new["overlay"]),
                "v4_coverage": float(old.get("mask_coverage", 0.0)),
                "v5_coverage": float(new.get("mask_coverage", 0.0)),
                "delta_coverage": float(new.get("mask_coverage", 0.0)) - float(old.get("mask_coverage", 0.0)),
                "v4_box_score": float(old.get("box_score", 0.0)),
                "v5_box_score": float(new.get("box_score", 0.0)),
                "v4_seg_imgsz": int(old.get("seg_selected_imgsz", 0)),
                "v5_seg_imgsz": int(new.get("seg_selected_imgsz", 0)),
            }
        )

    write_stats(joined, args.out_dir)
    build_sheet(
        sorted(joined, key=lambda row: float(row["delta_coverage"]), reverse=True),
        args.out_dir / "corn_seg_v4_v5_compare_largest_gain.jpg",
        "Corn visible segmentation: v4 vs v5 largest coverage gains",
        args.limit,
    )
    build_sheet(
        sorted(joined, key=lambda row: float(row["delta_coverage"])),
        args.out_dir / "corn_seg_v4_v5_compare_largest_drop.jpg",
        "Corn visible segmentation: v4 vs v5 largest coverage drops",
        args.limit,
    )
    build_sheet(
        sorted(joined, key=lambda row: float(row["v5_coverage"])),
        args.out_dir / "corn_seg_v4_v5_compare_low_v5_mask.jpg",
        "Corn visible segmentation: v5 low mask coverage cases",
        args.limit,
    )
    print(f"Compared {len(joined)} shared samples. Wrote sheets to {args.out_dir}")


if __name__ == "__main__":
    main()

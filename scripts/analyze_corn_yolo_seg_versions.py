from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_manifest(root: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with (root / "manifest.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["source"]] = row
    return rows


def mask_metrics(root: Path, row: dict) -> dict[str, float]:
    source = Path(row["source"])
    pid = row["pid"]
    mask_path = root / "masks" / "corn_visible" / pid / f"{source.stem}.png"
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    height, width = mask.shape
    area = float(mask.mean())
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return {
            "area": 0.0,
            "bbox_w": 0.0,
            "bbox_h": 0.0,
            "long_axis_coverage": 0.0,
            "center_y": 0.0,
        }
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bbox_w = (x2 - x1 + 1) / max(1, width)
    bbox_h = (y2 - y1 + 1) / max(1, height)
    return {
        "area": area,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "long_axis_coverage": max(bbox_w, bbox_h),
        "center_y": ((y1 + y2) / 2.0) / max(1, height),
    }


def risk_reasons(metrics: dict[str, float], prev_area: float | None = None) -> list[str]:
    reasons: list[str] = []
    area = metrics["area"]
    if area < 0.23:
        reasons.append("small_mask_area_lt_0.23")
    if metrics["long_axis_coverage"] < 0.58:
        reasons.append("short_long_axis_coverage")
    if metrics["bbox_h"] > metrics["bbox_w"] and metrics["center_y"] < 0.46 and area < 0.30:
        reasons.append("upper_half_bias_possible_missing_end")
    if area > 0.74:
        reasons.append("large_mask_area_possible_bag_or_label")
    if prev_area is not None and area - prev_area < -0.12:
        reasons.append("new_area_drop_gt_0.12")
    return reasons


def thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def build_compare_sheet(rows: list[dict], out_path: Path, title: str, limit: int) -> None:
    selected = rows[:limit]
    cell = (220, 300)
    label_h = 66
    title_h = 42
    cols = 2
    row_h = cell[1] + label_h
    sheet = Image.new("RGB", (cols * cell[0], title_h + len(selected) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(0, 0, 0))
    for index, row in enumerate(selected):
        y = title_h + index * row_h
        sheet.paste(thumb(Path(row["v2_overlay"]), cell), (0, y))
        sheet.paste(thumb(Path(row["v3_overlay"]), cell), (cell[0], y))
        draw.text((4, y + cell[1] + 4), f"v2 {row['pid']} area={row['v2_area']:.3f}", fill=(0, 0, 0))
        draw.text((cell[0] + 4, y + cell[1] + 4), f"v3 area={row['v3_area']:.3f} d={row['delta']:+.3f}", fill=(0, 0, 0))
        draw.text((4, y + cell[1] + 24), Path(row["source"]).name[:34], fill=(0, 0, 0))
        draw.text((cell[0] + 4, y + cell[1] + 24), row["v3_reason"][:34], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare corn_visible YOLO-seg prediction versions.")
    parser.add_argument("--v2-root", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v2"))
    parser.add_argument("--v3-root", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v3"))
    parser.add_argument("--round3-candidates", type=Path, default=Path("outputs/analysis/corn_yolo_visible_seg_pred_v2/corn_visible_round3_hard_candidates.tsv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_yolo_visible_seg_pred_v3"))
    args = parser.parse_args()

    v2 = load_manifest(args.v2_root)
    v3 = load_manifest(args.v3_root)
    hard_sources: set[str] = set()
    if args.round3_candidates.exists():
        with args.round3_candidates.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                hard_sources.add(row["source"])

    rows: list[dict] = []
    for source, row2 in sorted(v2.items()):
        if source not in v3:
            continue
        row3 = v3[source]
        m2 = mask_metrics(args.v2_root, row2)
        m3 = mask_metrics(args.v3_root, row3)
        r2 = risk_reasons(m2)
        r3 = risk_reasons(m3, prev_area=m2["area"])
        rows.append(
            {
                "source": source,
                "pid": row2["pid"],
                "is_round3_hard": source in hard_sources,
                "v2_area": m2["area"],
                "v3_area": m3["area"],
                "delta": m3["area"] - m2["area"],
                "v2_long_axis": m2["long_axis_coverage"],
                "v3_long_axis": m3["long_axis_coverage"],
                "v2_reason": ";".join(r2),
                "v3_reason": ";".join(r3),
                "v2_overlay": row2["overlay"],
                "v3_overlay": row3["overlay"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "pid",
        "source",
        "is_round3_hard",
        "v2_area",
        "v3_area",
        "delta",
        "v2_long_axis",
        "v3_long_axis",
        "v2_reason",
        "v3_reason",
        "v2_overlay",
        "v3_overlay",
    ]
    with (args.out_dir / "corn_visible_v2_v3_area_paired.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(str(row[field]) for field in fields) + "\n")

    summary = {
        "n": len(rows),
        "v2_risk": sum(1 for row in rows if row["v2_reason"]),
        "v3_risk": sum(1 for row in rows if row["v3_reason"]),
        "round3_hard_n": sum(1 for row in rows if row["is_round3_hard"]),
        "round3_v2_risk": sum(1 for row in rows if row["is_round3_hard"] and row["v2_reason"]),
        "round3_v3_risk": sum(1 for row in rows if row["is_round3_hard"] and row["v3_reason"]),
        "mean_v2_area": float(np.mean([row["v2_area"] for row in rows])),
        "mean_v3_area": float(np.mean([row["v3_area"] for row in rows])),
        "mean_delta": float(np.mean([row["delta"] for row in rows])),
        "mean_round3_delta": float(np.mean([row["delta"] for row in rows if row["is_round3_hard"]])),
    }
    (args.out_dir / "corn_visible_v2_v3_area_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    hard = [row for row in rows if row["is_round3_hard"]]
    hard = sorted(hard, key=lambda row: (-row["delta"], row["pid"], row["source"]))
    build_compare_sheet(hard, args.out_dir / "corn_visible_v2_v3_compare_round3_hard_improved.jpg", "v2 vs v3 on round3 hard cases: largest area gains", limit=32)
    still_risky = sorted([row for row in rows if row["v3_reason"]], key=lambda row: (row["v3_area"], row["pid"], row["source"]))
    build_compare_sheet(still_risky, args.out_dir / "corn_visible_v2_v3_compare_still_risky.jpg", "v2 vs v3: still risky after round3", limit=32)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(args.out_dir / "corn_visible_v2_v3_area_paired.tsv")


if __name__ == "__main__":
    main()

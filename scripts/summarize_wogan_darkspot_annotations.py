from __future__ import annotations

import argparse
import csv
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Wogan darkspot annotation masks.")
    parser.add_argument("--annotation-tsv", type=Path, default=Path("outputs/annotations/wogan_darkspot_stage50/annotations.tsv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/annotations/wogan_darkspot_stage50/annotation_summary.tsv"))
    parser.add_argument("--valid-min-area-ratio", type=float, default=1e-5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    with args.annotation_tsv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(row)

    latest: OrderedDict[str, dict[str, str]] = OrderedDict()
    for row in rows:
        latest[row["image_path"]] = row

    summary_rows = []
    for image_path, row in latest.items():
        status = row["status"]
        mask_path = row.get("mask_path", "")
        positive = 0
        total = 0
        area_ratio = 0.0
        effective_status = status
        if status == "annotated" and mask_path and mask_path != ".":
            mask = Image.open(mask_path).convert("L")
            arr = np.asarray(mask)
            positive = int((arr > 0).sum())
            total = int(arr.size)
            area_ratio = float(positive / max(total, 1))
            if area_ratio < args.valid_min_area_ratio:
                effective_status = "empty_annotated"
        summary_rows.append(
            {
                "effective_status": effective_status,
                "status": status,
                "pid": row["pid"],
                "image_path": image_path,
                "mask_path": mask_path,
                "positive_pixels": positive,
                "total_pixels": total,
                "mask_area_ratio": f"{area_ratio:.8f}",
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"raw_rows={len(rows)}")
    print(f"unique_images={len(summary_rows)}")
    print("raw_status", dict(Counter(row["status"] for row in rows)))
    print("latest_status", dict(Counter(row["status"] for row in latest.values())))
    print("effective_status", dict(Counter(row["effective_status"] for row in summary_rows)))
    valid = [float(row["mask_area_ratio"]) for row in summary_rows if row["effective_status"] == "annotated"]
    if valid:
        arr = np.asarray(valid, dtype=np.float32)
        print(f"valid_mask_area_mean={float(arr.mean()):.6f}")
        print(f"valid_mask_area_median={float(np.median(arr)):.6f}")
        print(f"valid_mask_area_min={float(arr.min()):.6f}")
        print(f"valid_mask_area_max={float(arr.max()):.6f}")
    print(args.out)


if __name__ == "__main__":
    main()

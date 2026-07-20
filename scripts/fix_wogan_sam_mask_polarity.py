from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def choose_fruit_foreground(mask: np.ndarray) -> tuple[np.ndarray, str, dict[str, float]]:
    """Return a boolean mask where True means fruit foreground.

    Some SAM box-prompt masks select the background component when the full
    YOLO crop is used as the prompt. Wogan fruit crops place the target object
    near the center, so the foreground polarity should have high center
    occupancy and low border occupancy.
    """
    white = mask > 127
    height, width = white.shape
    y0, y1 = int(height * 0.30), int(height * 0.70)
    x0, x1 = int(width * 0.30), int(width * 0.70)
    border_width = max(2, int(min(height, width) * 0.04))
    border = np.zeros_like(white, dtype=bool)
    border[:border_width, :] = True
    border[-border_width:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True

    candidates = [
        (white, "white_is_fruit"),
        (~white, "black_is_fruit_inverted"),
    ]
    best = None
    for candidate, polarity in candidates:
        center_occupancy = float(candidate[y0:y1, x0:x1].mean())
        border_occupancy = float(candidate[border].mean())
        coverage = float(candidate.mean())
        coverage_penalty = 0.0
        if coverage < 0.20:
            coverage_penalty = (0.20 - coverage) * 1.5
        elif coverage > 0.90:
            coverage_penalty = (coverage - 0.90) * 1.5
        score = 3.0 * (1.0 - center_occupancy) + 2.0 * border_occupancy + coverage_penalty
        item = (
            score,
            candidate,
            polarity,
            {
                "center_occupancy": center_occupancy,
                "border_occupancy": border_occupancy,
                "coverage": coverage,
                "score": score,
            },
        )
        if best is None or item[0] < best[0]:
            best = item

    assert best is not None
    return best[1], best[2], best[3]


def iter_mask_files(mask_root: Path):
    for path in sorted(mask_root.rglob("*.png")):
        if path.name == "mask_manifest.json":
            continue
        yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fix Wogan SAM mask polarity to white=fruit foreground.")
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--dst-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = args.src_dir.resolve()
    dst_dir = args.dst_dir.resolve()
    if not src_dir.exists():
        raise FileNotFoundError(src_dir)
    if dst_dir.exists() and args.force:
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    polarity_counts: dict[str, int] = {}
    for src_path in iter_mask_files(src_dir):
        rel = src_path.relative_to(src_dir)
        dst_path = dst_dir / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        raw = np.asarray(Image.open(src_path).convert("L"))
        fruit, polarity, meta = choose_fruit_foreground(raw)
        Image.fromarray((fruit.astype(np.uint8) * 255)).save(dst_path)
        polarity_counts[polarity] = polarity_counts.get(polarity, 0) + 1
        rows.append(
            {
                "src_mask_path": str(src_path),
                "mask_path": str(dst_path),
                "method": "sam_box_prompt_centerfix",
                "polarity": polarity,
                "coverage": float(fruit.mean()),
                **meta,
            }
        )

    coverages = [float(row["coverage"]) for row in rows]
    manifest = {
        "mask_root": str(dst_dir),
        "source_mask_root": str(src_dir),
        "image_root": str(args.image_root.resolve()) if args.image_root else "",
        "method": "sam_box_prompt_centerfix",
        "foreground_convention": "white_is_fruit_foreground",
        "count": len(rows),
        "coverage_mean": float(np.mean(coverages)) if coverages else 0.0,
        "coverage_min": float(np.min(coverages)) if coverages else 0.0,
        "coverage_max": float(np.max(coverages)) if coverages else 0.0,
        "polarity_counts": polarity_counts,
        "rows": rows,
    }
    (dst_dir / "mask_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "src_dir": str(src_dir),
                "dst_dir": str(dst_dir),
                "count": len(rows),
                "coverage_mean": manifest["coverage_mean"],
                "coverage_min": manifest["coverage_min"],
                "coverage_max": manifest["coverage_max"],
                "polarity_counts": polarity_counts,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

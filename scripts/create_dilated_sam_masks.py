from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create dilated copies of binary SAM masks.")
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--dst-dir", type=Path, required=True)
    parser.add_argument("--radius", type=int, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.radius < 0:
        raise ValueError("--radius must be non-negative")
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    kernel = np.ones((2 * args.radius + 1, 2 * args.radius + 1), np.uint8)
    count = 0
    for src in sorted(args.src_dir.rglob("*.png")):
        rel = src.relative_to(args.src_dir)
        dst = args.dst_dir / rel
        if dst.exists() and not args.force:
            count += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(Image.open(src).convert("L"))
        binary = (arr > 127).astype(np.uint8)
        if args.radius > 0:
            binary = cv2.dilate(binary, kernel, iterations=1)
        Image.fromarray((binary * 255).astype(np.uint8), mode="L").save(dst)
        count += 1

    manifest = {
        "method": "sam_mask_dilation",
        "source_dir": str(args.src_dir),
        "radius": args.radius,
        "foreground_convention": "white_is_fruit_foreground",
        "count": count,
    }
    (args.dst_dir / "mask_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

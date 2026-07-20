from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.corn_yolo_seg_utils import export_yolo_seg_dataset, load_seg_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description="Export corn kernel/husk JSONL annotations to Ultralytics YOLO-seg format.")
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_seg_annotations/corn_seg_annotations.jsonl"))
    parser.add_argument("--export-root", type=Path, default=Path("data/corn_yolo_seg_dataset"))
    parser.add_argument("--classes", nargs="+", default=["kernel", "husk"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    records = load_seg_annotations(args.annotation_path)
    export_yolo_seg_dataset(records, args.export_root, val_ratio=args.val_ratio, class_names=args.classes)
    print(f"Exported {len(records)} annotation records to {args.export_root}")


if __name__ == "__main__":
    main()

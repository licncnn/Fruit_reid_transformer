from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO


def find_sources(manifest: Path, patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = row["source"]
            if any(pattern in source for pattern in patterns):
                found.append(Path(source))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug YOLO-seg confidence behavior on selected corn samples.")
    parser.add_argument("--weights", type=Path, default=Path("runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v3/weights/best.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/corn_yolo_visible_seg_pred_yumi_dataset_v3/manifest.jsonl"))
    parser.add_argument("--patterns", nargs="+", default=["20260630003823_360", "20260630003855_372", "20260630003856_373"])
    parser.add_argument("--device", default=0)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    for sample in find_sources(args.manifest, args.patterns):
        print(f"\nSAMPLE {sample}")
        with Image.open(sample) as image:
            width, height = image.size
        for conf in [0.25, 0.15, 0.05, 0.01, 0.001]:
            result = model.predict(str(sample), imgsz=640, conf=conf, device=args.device, verbose=False)[0]
            count = 0 if result.boxes is None else len(result.boxes)
            scores = [] if result.boxes is None else [float(value) for value in result.boxes.conf.cpu().numpy()]
            areas: list[float] = []
            if result.masks is not None:
                for mask in result.masks.data.cpu().numpy():
                    resized = cv2.resize(mask.astype("float32"), (width, height), interpolation=cv2.INTER_LINEAR)
                    areas.append(float((resized > 0.5).mean()))
            print(
                " conf",
                conf,
                "n",
                count,
                "scores",
                [round(value, 4) for value in scores[:5]],
                "areas",
                [round(value, 4) for value in areas[:5]],
            )


if __name__ == "__main__":
    main()

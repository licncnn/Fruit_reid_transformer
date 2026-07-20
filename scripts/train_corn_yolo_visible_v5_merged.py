from __future__ import annotations

import csv

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer


def _read_results_csv_without_polars(self):
    try:
        with open(self.csv, "r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return {}
        columns = {key: [] for key in rows[0].keys()}
        for row in rows:
            for key, value in row.items():
                try:
                    columns[key].append(float(value))
                except (TypeError, ValueError):
                    columns[key].append(value)
        return columns
    except Exception:
        return {}


def main() -> None:
    BaseTrainer.read_results_csv = _read_results_csv_without_polars
    model = YOLO("runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v4_yolocrop/weights/best.pt")
    model.train(
        data="data/corn_yolo_visible_merged_v5_dataset/data.yaml",
        epochs=80,
        imgsz=960,
        batch=4,
        device=0,
        project="runs/segment/runs/corn_yolo_seg",
        name="visible_yolo11n_seg_v5_merged_img960",
        patience=25,
        workers=0,
        seed=2027,
        pretrained=True,
        exist_ok=True,
        plots=False,
    )


if __name__ == "__main__":
    main()

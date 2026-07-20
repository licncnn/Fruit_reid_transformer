import csv

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer


def _read_results_csv_without_polars(self):
    """Avoid importing base-env polars when training from the CUDA py38 env."""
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
    try:
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    model = YOLO("runs/detect/runs/detect/corn_yolo_v1/weights/best.pt")
    model.train(
        data="data/corn_yolo_box_from_visible_v3_dataset/data.yaml",
        epochs=80,
        imgsz=960,
        batch=4,
        workers=0,
        project="runs/detect/runs/corn_yolo_box",
        name="corn_yolo_box_from_visible_v3_cuda",
        exist_ok=True,
        patience=25,
        seed=2027,
        device=device,
        plots=False,
    )


if __name__ == "__main__":
    main()

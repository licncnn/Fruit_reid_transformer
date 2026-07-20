from __future__ import annotations

from ultralytics import YOLO


def main() -> None:
    model = YOLO("runs/segment/runs/segment/runs/corn_yolo_seg/visible_yolo11n_seg_v3/weights/best.pt")
    model.train(
        data="data/corn_yolo_visible_v4_yolocrop_dataset/data.yaml",
        epochs=60,
        imgsz=640,
        batch=8,
        device=0,
        project="runs/segment/runs/corn_yolo_seg",
        name="visible_yolo11n_seg_v4_yolocrop",
        patience=20,
        workers=0,
        seed=2027,
        pretrained=True,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()

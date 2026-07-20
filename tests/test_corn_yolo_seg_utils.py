from pathlib import Path

import numpy as np
from PIL import Image

from scripts.corn_yolo_seg_utils import (
    SegAnnotationRecord,
    SegPolygon,
    apply_masks_to_image,
    draw_annotation_preview,
    export_yolo_seg_dataset,
    imread_rgb,
    load_seg_annotations,
    normalize_polygon_yolo,
    polygon_to_mask,
    save_seg_annotations,
    select_primary_polygon,
)
from scripts.build_corn_yolo_seg_reid_dataset import primary_mask_score


def test_normalize_polygon_yolo_clips_and_scales_points():
    polygon = SegPolygon(label="kernel", points=[(-5, 10), (50, 20), (120, 200)])

    line = normalize_polygon_yolo(polygon, width=100, height=200)

    assert line == "0 0.000000 0.050000 0.500000 0.100000 1.000000 1.000000"


def test_save_and_load_seg_annotations_round_trip(tmp_path):
    image_path = tmp_path / "corn13.jpg"
    Image.new("RGB", (64, 128), (220, 180, 70)).save(image_path)
    annotation_path = tmp_path / "annotations.jsonl"
    records = {
        str(image_path.resolve()): SegAnnotationRecord(
            image_path=image_path.resolve(),
            width=64,
            height=128,
            pid="corn13",
            polygons=[
                SegPolygon(label="kernel", points=[(10, 10), (40, 10), (40, 60), (10, 60)]),
                SegPolygon(label="husk", points=[(5, 70), (50, 70), (50, 110), (5, 110)]),
            ],
            skipped=False,
        )
    }

    save_seg_annotations(annotation_path, records)
    loaded = load_seg_annotations(annotation_path)

    assert list(loaded) == [str(image_path.resolve())]
    record = loaded[str(image_path.resolve())]
    assert record.pid == "corn13"
    assert [polygon.label for polygon in record.polygons] == ["kernel", "husk"]
    assert record.polygons[0].points[2] == (40.0, 60.0)


def test_export_yolo_seg_dataset_writes_labels_yaml_and_metadata(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    image_path = image_root / "sample__corn13.jpg"
    Image.new("RGB", (100, 200), (210, 170, 80)).save(image_path)
    records = {
        str(image_path.resolve()): SegAnnotationRecord(
            image_path=image_path.resolve(),
            width=100,
            height=200,
            pid="corn13",
            polygons=[
                SegPolygon(label="kernel", points=[(10, 20), (50, 20), (50, 80), (10, 80)]),
                SegPolygon(label="husk", points=[(55, 30), (95, 30), (95, 160), (55, 160)]),
            ],
        )
    }

    export_yolo_seg_dataset(records, tmp_path / "dataset", val_ratio=0.0)

    label_path = tmp_path / "dataset" / "labels" / "train" / "sample__corn13.txt"
    assert label_path.read_text(encoding="utf-8").splitlines() == [
        "0 0.100000 0.100000 0.500000 0.100000 0.500000 0.400000 0.100000 0.400000",
        "1 0.550000 0.150000 0.950000 0.150000 0.950000 0.800000 0.550000 0.800000",
    ]
    assert (tmp_path / "dataset" / "images" / "train" / "sample__corn13.jpg").exists()
    assert "kernel" in (tmp_path / "dataset" / "data.yaml").read_text(encoding="utf-8")
    assert (tmp_path / "dataset" / "corn_seg_annotations.jsonl").exists()


def test_export_yolo_seg_dataset_can_use_single_corn_visible_class(tmp_path):
    image_path = tmp_path / "sample__corn13.jpg"
    Image.new("RGB", (100, 200), (210, 170, 80)).save(image_path)
    records = {
        str(image_path.resolve()): SegAnnotationRecord(
            image_path=image_path.resolve(),
            width=100,
            height=200,
            pid="corn13",
            polygons=[
                SegPolygon(label="corn_visible", points=[(10, 20), (80, 20), (80, 180), (10, 180)]),
            ],
        )
    }

    export_yolo_seg_dataset(records, tmp_path / "visible_dataset", val_ratio=0.0, class_names=["corn_visible"])

    label_path = tmp_path / "visible_dataset" / "labels" / "train" / "sample__corn13.txt"
    assert label_path.read_text(encoding="utf-8").splitlines() == [
        "0 0.100000 0.100000 0.800000 0.100000 0.800000 0.900000 0.100000 0.900000",
    ]
    data_yaml = (tmp_path / "visible_dataset" / "data.yaml").read_text(encoding="utf-8")
    assert "corn_visible" in data_yaml
    assert "kernel" not in data_yaml


def test_polygon_to_mask_and_apply_masks_to_image_use_white_background():
    image = Image.new("RGB", (20, 20), (100, 80, 50))
    polygon = SegPolygon(label="kernel", points=[(2, 2), (10, 2), (10, 10), (2, 10)])

    mask = polygon_to_mask([polygon], (20, 20))
    output = apply_masks_to_image(image, kernel_mask=mask, husk_mask=None, mode="kernel-only")

    array = np.asarray(output)
    assert tuple(array[5, 5]) == (100, 80, 50)
    assert tuple(array[15, 15]) == (255, 255, 255)


def test_imread_rgb_handles_non_ascii_paths(tmp_path):
    image_path = tmp_path / "微信图片_玉米13.png"
    Image.new("RGB", (13, 17), (40, 90, 140)).save(image_path)

    image = imread_rgb(image_path)

    assert image.shape == (17, 13, 3)
    assert tuple(image[0, 0]) == (40, 90, 140)


def test_draw_annotation_preview_keeps_crisp_polygon_boundary():
    image = Image.new("RGB", (40, 40), (120, 100, 80))
    polygon = SegPolygon(label="kernel", points=[(5, 5), (30, 5), (30, 30), (5, 30)])

    preview = draw_annotation_preview(image, [polygon], alpha=0.25)
    array = np.asarray(preview)

    assert tuple(array[5, 12]) == (255, 190, 30)


def test_select_primary_polygon_prefers_large_centered_visible_corn():
    centered = SegPolygon(label="corn_visible", points=[(20, 20), (80, 20), (80, 180), (20, 180)])
    edge = SegPolygon(label="corn_visible", points=[(0, 10), (35, 10), (35, 190), (0, 190)])
    tiny = SegPolygon(label="corn_visible", points=[(90, 90), (99, 90), (99, 110), (90, 110)])

    selected = select_primary_polygon([edge, tiny, centered], width=100, height=200, class_name="corn_visible")

    assert selected == centered


def test_primary_mask_score_penalizes_disconnected_edge_corn():
    centered = np.zeros((200, 120), dtype=np.uint8)
    centered[20:185, 30:92] = 255
    edge = np.zeros((200, 120), dtype=np.uint8)
    edge[25:170, 0:34] = 255

    assert primary_mask_score(centered, score=0.2) > primary_mask_score(edge, score=0.95)

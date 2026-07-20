from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.annotate_corn_yolo_boxes import (
    Box,
    AnnotationRecord,
    choose_initial_rotation_degrees,
    export_yolo_dataset,
    estimate_upright_rotation_degrees,
    normalize_box_yolo,
    rotate_image_keep_bounds,
    should_reuse_saved_boxes,
)


def test_normalize_box_yolo_uses_center_width_height():
    line = normalize_box_yolo(Box(10, 20, 50, 80), width=100, height=200, class_id=0)

    assert line == "0 0.300000 0.250000 0.400000 0.300000"


def test_export_yolo_dataset_writes_images_labels_metadata_and_yaml(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    image_path = image_root / "sample.jpg"
    Image.new("RGB", (100, 200), (220, 210, 120)).save(image_path)
    records = [
        AnnotationRecord(
            image_path=image_path,
            pair_folder="corn13-14",
            corn_ids=("corn13", "corn14"),
            boxes=(Box(10, 20, 50, 80), Box(55, 30, 95, 160)),
        )
    ]
    out_root = tmp_path / "dataset"

    export_yolo_dataset(records, out_root, val_ratio=0.0)

    label_path = out_root / "labels" / "train" / "sample.txt"
    assert label_path.exists()
    assert label_path.read_text(encoding="utf-8").splitlines() == [
        "0 0.300000 0.250000 0.400000 0.300000",
        "0 0.750000 0.475000 0.400000 0.650000",
    ]
    assert (out_root / "images" / "train" / "sample.jpg").exists()
    assert (out_root / "corn_box_annotations.jsonl").exists()
    data_yaml = (out_root / "data.yaml").read_text(encoding="utf-8")
    assert "names:" in data_yaml
    assert "corn" in data_yaml


def test_rotate_image_keep_bounds_expands_canvas_for_vertical_annotation():
    image = np.zeros((20, 40, 3), dtype=np.uint8)

    rotated, _matrix, _inverse_matrix = rotate_image_keep_bounds(image, 90.0)

    assert rotated.shape[:2] == (40, 20)


def test_estimate_upright_rotation_degrees_rotates_diagonal_corn_axis_toward_vertical():
    image = np.full((220, 260, 3), 255, dtype=np.uint8)
    rect = ((130, 110), (190, 34), 32.0)
    points = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(image, [points], (90, 150, 80))

    degrees = estimate_upright_rotation_degrees(image)
    rotated, _matrix, _inverse_matrix = rotate_image_keep_bounds(image, degrees)

    assert -70.0 < degrees < -35.0
    assert abs(estimate_upright_rotation_degrees(rotated)) < 10.0


def test_choose_initial_rotation_can_force_auto_recompute_stale_zero_degree_default_record():
    image = np.full((220, 260, 3), 255, dtype=np.uint8)
    rect = ((130, 110), (190, 34), 32.0)
    points = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(image, [points], (90, 150, 80))
    stale = AnnotationRecord(
        image_path=Path("sample.jpg"),
        pair_folder="corn13-14",
        corn_ids=("corn13", "corn14"),
        boxes=(Box(10, 10, 120, 200), Box(120, 10, 250, 200)),
        rotation_degrees=0.0,
        rotated_boxes=None,
    )

    degrees = choose_initial_rotation_degrees(stale, image, force_auto_rotate=True)

    assert abs(degrees) > 1.0


def test_choose_initial_rotation_keeps_stale_zero_degree_without_override():
    image = np.full((220, 260, 3), 255, dtype=np.uint8)
    rect = ((130, 110), (190, 34), 32.0)
    points = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(image, [points], (90, 150, 80))
    stale = AnnotationRecord(
        image_path=Path("sample.jpg"),
        pair_folder="corn13-14",
        corn_ids=("corn13", "corn14"),
        boxes=(Box(10, 9, 130, 211), Box(130, 9, 250, 211)),
        rotation_degrees=0.0,
        rotated_boxes=(Box(10, 9, 130, 211), Box(130, 9, 250, 211)),
    )

    degrees = choose_initial_rotation_degrees(stale, image, force_auto_rotate=False)

    assert degrees == 0.0


def test_choose_initial_rotation_accepts_manual_default_for_new_image():
    image = np.full((220, 260, 3), 255, dtype=np.uint8)

    degrees = choose_initial_rotation_degrees(None, image, default_rotation=35.0)

    assert degrees == 35.0


def test_choose_initial_rotation_preserves_existing_saved_record_when_default_override_is_set():
    image = np.full((220, 260, 3), 255, dtype=np.uint8)
    current = AnnotationRecord(
        image_path=Path("sample.jpg"),
        pair_folder="corn13-14",
        corn_ids=("corn13", "corn14"),
        boxes=(Box(10, 9, 130, 211), Box(130, 9, 250, 211)),
        rotation_degrees=41.0,
        rotated_boxes=(Box(20, 30, 140, 230), Box(150, 30, 250, 230)),
    )

    degrees = choose_initial_rotation_degrees(current, image, default_rotation=35.0)

    assert degrees == 41.0


def test_saved_boxes_are_reused_when_returning_to_previous_image_with_default_rotation():
    current = AnnotationRecord(
        image_path=Path("sample.jpg"),
        pair_folder="corn13-14",
        corn_ids=("corn13", "corn14"),
        boxes=(Box(10, 9, 130, 211), Box(130, 9, 250, 211)),
        rotation_degrees=41.0,
        rotated_boxes=(Box(20, 30, 140, 230), Box(150, 30, 250, 230)),
    )

    assert should_reuse_saved_boxes(current, initial_rotation=41.0, width=260, height=220)


def test_export_yolo_dataset_can_write_rotated_annotation_view(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    image_path = image_root / "sample.jpg"
    Image.new("RGB", (40, 20), (220, 210, 120)).save(image_path)
    records = [
        AnnotationRecord(
            image_path=image_path,
            pair_folder="corn13-14",
            corn_ids=("corn13", "corn14"),
            boxes=(Box(5, 0, 20, 20), Box(20, 0, 35, 20)),
            rotation_degrees=90.0,
            rotated_boxes=(Box(0, 0, 10, 20), Box(10, 0, 20, 20)),
        )
    ]
    out_root = tmp_path / "dataset"

    export_yolo_dataset(records, out_root, val_ratio=0.0, export_mode="rotated")

    exported_image = Image.open(out_root / "images" / "train" / "sample.jpg")
    assert exported_image.size == (20, 40)
    label_path = out_root / "labels" / "train" / "sample.txt"
    assert label_path.read_text(encoding="utf-8").splitlines() == [
        "0 0.250000 0.250000 0.500000 0.500000",
        "0 0.750000 0.250000 0.500000 0.500000",
    ]

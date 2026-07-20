from scripts.export_corn_yolo_box_from_visible_seg import (
    bbox_from_visible_polygons,
    normalize_box_yolo,
)


def test_bbox_from_visible_polygons_uses_all_visible_points_with_padding():
    polygons = [
        {
            "label": "corn_visible",
            "points": [[10.2, 20.8], [80.0, 22.0], [70.0, 140.4], [12.0, 130.0]],
        },
        {
            "label": "ignore",
            "points": [[0.0, 0.0], [99.0, 0.0], [99.0, 99.0]],
        },
    ]

    box = bbox_from_visible_polygons(polygons, width=100, height=160, pad_ratio=0.02)

    assert box == (7, 18, 83, 144)


def test_normalize_box_yolo_outputs_class_center_width_height():
    line = normalize_box_yolo((10, 20, 90, 180), width=100, height=200, class_id=0)

    assert line == "0 0.500000 0.500000 0.800000 0.800000"

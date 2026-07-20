from pathlib import Path

import numpy as np

from scripts.annotate_corn_yolo_seg import SegAnnotator


def test_display_coordinate_mapping_respects_scale_and_pan(tmp_path):
    annotator = SegAnnotator(
        image_paths=[Path("dummy.jpg")],
        annotation_path=tmp_path / "ann.jsonl",
        preview_dir=tmp_path / "previews",
        classes=["corn_visible"],
        viewport_width=500,
        viewport_height=700,
    )
    annotator.base_rgb = np.zeros((1200, 400, 3), dtype=np.uint8)
    annotator.display_scale = 1.25
    annotator.pan_x = 0.0
    annotator.pan_y = 100.0

    point = annotator.image_coords_from_display(x=250, y=342)

    assert point == (200.0, 290.4)


def test_fit_window_scale_shows_full_tall_crop_without_stretching(tmp_path):
    annotator = SegAnnotator(
        image_paths=[Path("dummy.jpg")],
        annotation_path=tmp_path / "ann.jsonl",
        preview_dir=tmp_path / "previews",
        classes=["corn_visible"],
        viewport_width=1000,
        viewport_height=1100,
        initial_view="fit-window",
    )
    annotator.base_rgb = np.zeros((1569, 424, 3), dtype=np.uint8)

    annotator.reset_view()

    assert round(annotator.display_scale, 3) == round((1100 - 104) / 1569, 3)
    assert annotator.pan_x == 0.0
    assert annotator.pan_y == 0.0
    assert annotator.render_width() < 1000

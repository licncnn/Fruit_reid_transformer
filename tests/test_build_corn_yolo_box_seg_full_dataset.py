from scripts.build_corn_yolo_box_seg_full_dataset import BoxCandidate, choose_primary_box, fallback_center_box


def test_choose_primary_box_prefers_centered_main_corn_over_edge_fragment():
    centered = BoxCandidate((35, 20, 165, 280), score=0.62, label="corn")
    edge_fragment = BoxCandidate((0, 40, 45, 250), score=0.98, label="corn")

    selected = choose_primary_box([edge_fragment, centered], width=200, height=300)

    assert selected == centered


def test_fallback_center_box_keeps_margin_inside_image():
    candidate = fallback_center_box(width=200, height=300, pad_ratio=0.05)

    assert candidate.xyxy == (10, 15, 190, 285)
    assert candidate.score == 0.0
    assert candidate.label == "fallback_full_image"

import importlib
import sys
from pathlib import Path

import torch


def _load_processor_module():
    rottrans_root = Path(__file__).resolve().parents[1] / "third_party" / "RotTrans"
    sys.path.insert(0, str(rottrans_root))
    try:
        return importlib.import_module("processor.processor")
    finally:
        sys.path.remove(str(rottrans_root))


def test_object_region_factor_rewards_inner_selected_high_frequency():
    processor = _load_processor_module()
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    regions = {
        "inner": torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]]),
        "edge": torch.zeros(1, 1, 2, 2),
        "outside": torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]]),
    }

    factor = processor._object_region_factor(mask, regions)

    assert torch.allclose(factor, torch.tensor([1.0]))


def test_object_region_factor_penalizes_outside_selected_high_frequency():
    processor = _load_processor_module()
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    regions = {
        "inner": torch.zeros(1, 1, 2, 2),
        "edge": torch.zeros(1, 1, 2, 2),
        "outside": torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]]),
    }

    factor = processor._object_region_factor(mask, regions)

    assert torch.allclose(factor, torch.tensor([0.0]))


def test_object_region_aware_reliability_keeps_old_score_for_inner_mask():
    processor = _load_processor_module()
    mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    regions = {
        "inner": torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]]),
        "edge": torch.zeros(1, 1, 2, 2),
        "outside": torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]]),
    }

    old_score = processor._frequency_reliability_weights(mask, grid_size=(2, 2))
    region_score = processor._frequency_reliability_weights(
        mask,
        grid_size=(2, 2),
        score_mode="object_region_aware",
        object_regions=regions,
    )

    assert torch.allclose(old_score, torch.tensor([0.5 ** 0.5]))
    assert torch.allclose(region_score, old_score)


def test_object_region_aware_reliability_penalizes_connected_outside_mask():
    processor = _load_processor_module()
    mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    regions = {
        "inner": torch.zeros(1, 1, 2, 2),
        "edge": torch.zeros(1, 1, 2, 2),
        "outside": torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]]),
    }

    old_score = processor._frequency_reliability_weights(mask, grid_size=(2, 2))
    region_score = processor._frequency_reliability_weights(
        mask,
        grid_size=(2, 2),
        score_mode="object_region_aware",
        object_regions=regions,
    )

    assert old_score.item() > 0.7
    assert torch.allclose(region_score, torch.tensor([0.0]))

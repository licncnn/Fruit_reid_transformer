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


def test_multiscale_connectivity_uses_weighted_grid_connectivity():
    processor = _load_processor_module()
    mask = torch.zeros(1, 1, 21, 21)
    mask[:, :, ::2, ::2] = 1.0

    score = processor._frequency_reliability_weights(
        mask,
        grid_size=(21, 21),
        score_mode="multiscale_connectivity",
    )

    area = processor._frequency_reliability_weights(mask, grid_size=(21, 21), score_mode="area")
    c7 = processor._largest_component_ratios(processor._mask_to_grid(mask, 1, (7, 7), mask.device, mask.dtype))
    c14 = processor._largest_component_ratios(processor._mask_to_grid(mask, 1, (14, 14), mask.device, mask.dtype))
    c21 = processor._largest_component_ratios(processor._mask_to_grid(mask, 1, (21, 21), mask.device, mask.dtype))
    expected = area.sqrt() * (0.5 * c7 + 0.3 * c14 + 0.2 * c21)
    single_scale = processor._frequency_reliability_weights(
        mask,
        grid_size=(21, 21),
        score_mode="sqrt_area_x_connectivity",
    )
    assert torch.allclose(score, expected, atol=1e-5)
    assert score.item() < single_scale.item()


def test_shape_reliability_penalizes_thin_high_frequency_shapes():
    processor = _load_processor_module()
    compact = torch.zeros(2, 1, 5, 5)
    compact[0, :, 1:4, 1:4] = 1.0
    compact[1, :, 2, :] = 1.0
    compact[1, :, :, 2] = 1.0

    scores = processor._frequency_reliability_weights(
        compact,
        grid_size=(5, 5),
        score_mode="shape_reliability",
    )

    assert scores[0] > scores[1]


def test_persistent_reliability_product_rewards_stable_masks():
    processor = _load_processor_module()
    base = torch.tensor([0.8, 0.8])
    stable = torch.tensor([1.0, 0.25])

    score = processor._combine_persistence_hf_reliability(
        base,
        stable,
        combine_mode="product",
    )

    assert torch.allclose(score, torch.tensor([0.8, 0.2]))


def test_persistent_reliability_residual_is_a_mild_correction():
    processor = _load_processor_module()
    base = torch.tensor([0.5, 0.8])
    persistence = torch.tensor([0.2, 0.5])

    score = processor._combine_persistence_hf_reliability(
        base,
        persistence,
        combine_mode="residual",
        gamma=0.2,
    )

    assert torch.allclose(score, torch.tensor([0.52, 0.88]))

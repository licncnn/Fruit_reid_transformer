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


def test_highlight_suppression_penalizes_bright_low_saturation_regions():
    processor = _load_processor_module()
    images = torch.zeros(2, 3, 4, 4)
    images[0] = 1.0
    images[1, 0] = 1.0
    images[1, 1] = 0.45
    images[1, 2] = 0.20

    weights = processor._highlight_reliability_weights(
        images,
        grid_size=(2, 2),
        value_threshold=0.9,
        saturation_threshold=0.12,
    )

    assert torch.allclose(weights, torch.tensor([0.0, 1.0]))


def test_mask_consistency_rewards_stable_high_frequency_regions():
    processor = _load_processor_module()
    mask = torch.tensor(
        [
            [[[1.0, 1.0], [0.0, 0.0]]],
            [[[1.0, 0.0], [0.0, 1.0]]],
        ]
    )
    stable = mask.clone()
    unstable = torch.tensor(
        [
            [[[0.0, 0.0], [1.0, 1.0]]],
            [[[1.0, 0.0], [0.0, 1.0]]],
        ]
    )

    stable_weights = processor._mask_consistency_weights(mask, stable, grid_size=(2, 2))
    unstable_weights = processor._mask_consistency_weights(mask, unstable, grid_size=(2, 2))

    assert torch.allclose(stable_weights, torch.ones(2))
    assert unstable_weights[0].item() == 0.0
    assert unstable_weights[1].item() == 1.0


def test_identity_reliability_rewards_same_id_separation_from_negatives():
    processor = _load_processor_module()
    feat = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    labels = torch.tensor([0, 0, 1, 1])

    weights = processor._identity_reliability_weights(feat, labels)

    assert torch.all(weights > 0.70)


def test_identity_reliability_downweights_samples_without_positive_pair():
    processor = _load_processor_module()
    feat = torch.eye(3)
    labels = torch.tensor([0, 1, 2])

    weights = processor._identity_reliability_weights(feat, labels, fallback=0.25)

    assert torch.allclose(weights, torch.full((3,), 0.25))


def test_combined_identity_high_frequency_reliability_multiplies_enabled_terms():
    processor = _load_processor_module()
    base = torch.tensor([0.8, 0.8])
    highlight = torch.tensor([0.5, 1.0])
    consistency = torch.tensor([1.0, 0.25])
    identity = torch.tensor([0.5, 0.5])

    weights = processor._combine_identity_hf_reliability(
        base,
        highlight_weights=highlight,
        consistency_weights=consistency,
        identity_weights=identity,
    )

    assert torch.allclose(weights, torch.tensor([0.2, 0.1]))


def test_combined_identity_high_frequency_reliability_supports_residual_correction():
    processor = _load_processor_module()
    base = torch.tensor([0.5, 0.8])
    identity = torch.tensor([0.2, 0.5])
    consistency = torch.tensor([0.4, 0.0])

    weights = processor._combine_identity_hf_reliability(
        base,
        consistency_weights=consistency,
        identity_weights=identity,
        combine_mode="residual",
        identity_gamma=0.2,
        consistency_gamma=0.1,
    )

    assert torch.allclose(weights, torch.tensor([0.54, 0.88]))


def test_combined_identity_high_frequency_reliability_supports_interpolation():
    processor = _load_processor_module()
    base = torch.tensor([0.5, 0.8])
    identity = torch.tensor([1.0, 0.0])

    weights = processor._combine_identity_hf_reliability(
        base,
        identity_weights=identity,
        combine_mode="interpolate_identity",
        identity_gamma=0.2,
    )

    assert torch.allclose(weights, torch.tensor([0.6, 0.64]))


def test_combined_identity_high_frequency_reliability_supports_weak_highlight_penalty():
    processor = _load_processor_module()
    base = torch.tensor([0.8, 0.8])
    highlight = torch.tensor([0.5, 1.0])

    weights = processor._combine_identity_hf_reliability(
        base,
        highlight_weights=highlight,
        combine_mode="highlight_penalty",
        highlight_eta=0.1,
    )

    assert torch.allclose(weights, torch.tensor([0.76, 0.8]))

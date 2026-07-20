import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_processor_module():
    rottrans_root = Path(__file__).resolve().parents[1] / "third_party" / "RotTrans"
    sys.path.insert(0, str(rottrans_root))
    try:
        return importlib.import_module("processor.processor")
    finally:
        sys.path.remove(str(rottrans_root))


def _load_loss_module():
    rottrans_root = Path(__file__).resolve().parents[1] / "third_party" / "RotTrans"
    sys.path.insert(0, str(rottrans_root))
    try:
        return importlib.import_module("loss.make_loss")
    finally:
        sys.path.remove(str(rottrans_root))


class DummyLoss:
    def __call__(self, score, feat, target, target_cam):
        return torch.tensor(99.0)

    def components(self, score, feat, target, target_cam):
        return {
            "id": torch.tensor(10.0),
            "triplet": torch.tensor(20.0),
            "extra": torch.tensor(30.0),
        }


def test_high_frequency_auxiliary_loss_uses_split_weights():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=0.2,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.1,
        )
    )

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
    )

    assert loss.item() == 5.0


def test_high_frequency_auxiliary_loss_preserves_old_weight_when_split_weights_are_negative():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=0.05,
            HF_TRIPLET_WEIGHT=-1.0,
            HF_EXTRA_WEIGHT=-1.0,
        )
    )

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
    )

    assert loss.item() == 3.0


def test_region_rotation_consistency_uses_rotated_high_frequency_features():
    processor = _load_processor_module()
    feat = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    ]

    loss = processor._region_rotation_consistency_loss(feat, detach_target=True)

    assert loss.item() > 0.9


def test_region_rotation_consistency_is_zero_without_rotated_branches():
    processor = _load_processor_module()
    feat = [torch.randn(2, 4)]

    loss = processor._region_rotation_consistency_loss(feat, detach_target=True)

    assert loss.item() == 0.0


def test_region_rotation_consistency_ignores_tokens_outside_valid_mask():
    processor = _load_processor_module()
    target_tokens = torch.tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ]
    )
    inverse_rotated_tokens = target_tokens.clone()
    inverse_rotated_tokens[:, 3] = torch.tensor([1.0, 0.0])
    region_payload = {
        "target_tokens": target_tokens,
        "inverse_rotated_tokens": [inverse_rotated_tokens],
        "valid_masks": [torch.tensor([[1.0, 1.0, 1.0, 0.0]])],
    }

    loss = processor._region_rotation_consistency_loss(
        [torch.randn(1, 2), torch.randn(1, 2)],
        detach_target=True,
        region_payload=region_payload,
    )

    assert loss.item() == 0.0


def test_adaptive_region_rotation_weight_clamps_attention_frequency_correlation():
    processor = _load_processor_module()
    attention = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ]
    )
    frequency = torch.tensor(
        [
            [[0.0, 0.0], [2.0, 2.0]],
            [[0.0, 0.0], [2.0, 2.0]],
        ]
    )

    weights = processor._adaptive_region_rotation_weights(
        attention,
        frequency,
        grid_size=(2, 2),
    )

    assert torch.allclose(weights, torch.tensor([1.0, 0.0]), atol=1e-5)


def test_texture_region_rotation_switch_uses_valid_retention_threshold():
    processor = _load_processor_module()
    region_payload = {
        "selected_mask": torch.ones(2, 4),
        "valid_masks": [
            torch.tensor(
                [
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0],
                ]
            )
        ],
        "grid_size": (2, 2),
    }

    weights = processor._texture_region_rotation_weights(
        region_payload,
        mode="switch",
        retention_threshold=0.75,
        use_connectivity=False,
    )

    assert torch.equal(weights, torch.tensor([1.0, 0.0]))


def test_texture_region_rotation_connectivity_penalizes_fragmented_masks():
    processor = _load_processor_module()
    contiguous = torch.tensor([[[1.0, 1.0], [1.0, 0.0]]])
    fragmented = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])

    ratios = processor._largest_component_ratios(
        torch.cat([contiguous, fragmented], dim=0)
    )

    assert torch.allclose(ratios, torch.tensor([1.0, 0.5]))


def test_texture_region_rotation_soft_weight_combines_retention_and_connectivity():
    processor = _load_processor_module()
    region_payload = {
        "selected_mask": torch.ones(2, 1, 2, 2),
        "valid_masks": [
            torch.tensor(
                [
                    [1.0, 1.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                ]
            )
        ],
        "grid_size": (2, 2),
    }

    weights = processor._texture_region_rotation_weights(
        region_payload,
        mode="soft",
        use_connectivity=True,
    )

    assert torch.allclose(weights, torch.tensor([0.75, 0.25]))


def test_frequency_reliability_scales_high_frequency_auxiliary_loss():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=True,
            HF_RELIABILITY_MIN_SCALE=0.0,
            HF_RELIABILITY_GATE_MODE="off",
        )
    )
    reliability = torch.tensor([1.0, 0.0])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
        reliability_weights=reliability,
    )

    assert loss.item() == 5.0


def test_frequency_reliability_score_mode_preserves_default_formula():
    processor = _load_processor_module()
    mask = torch.tensor(
        [
            [[1.0, 1.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )

    weights = processor._frequency_reliability_weights(mask, grid_size=(2, 2))

    assert torch.allclose(weights, torch.tensor([0.5 ** 0.5, (0.5 ** 0.5) * 0.5]))


def test_frequency_reliability_score_mode_can_isolate_area_and_connectivity():
    processor = _load_processor_module()
    mask = torch.tensor(
        [
            [[1.0, 1.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )

    area = processor._frequency_reliability_weights(mask, grid_size=(2, 2), score_mode="area")
    connectivity = processor._frequency_reliability_weights(
        mask,
        grid_size=(2, 2),
        score_mode="connectivity",
    )
    product = processor._frequency_reliability_weights(
        mask,
        grid_size=(2, 2),
        score_mode="area_x_connectivity",
    )

    assert torch.allclose(area, torch.tensor([0.5, 0.5]))
    assert torch.allclose(connectivity, torch.tensor([1.0, 0.5]))
    assert torch.allclose(product, torch.tensor([0.5, 0.25]))


def test_frequency_reliability_gate_disables_scaling_for_unreliable_batch():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=True,
            HF_RELIABILITY_MIN_SCALE=0.0,
            HF_RELIABILITY_GATE_MODE="batch_threshold",
            HF_RELIABILITY_GATE_THRESHOLD=0.30,
        )
    )
    reliability = torch.tensor([0.10, 0.20])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
        reliability_weights=reliability,
    )

    assert loss.item() == 10.0


def test_frequency_reliability_gate_keeps_scaling_for_reliable_batch():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=True,
            HF_RELIABILITY_MIN_SCALE=0.0,
            HF_RELIABILITY_GATE_MODE="batch_threshold",
            HF_RELIABILITY_GATE_THRESHOLD=0.30,
        )
    )
    reliability = torch.tensor([0.40, 0.60])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
        reliability_weights=reliability,
    )

    assert loss.item() == 5.0


def test_frequency_reliability_quantile_gate_blocks_unstable_batch():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=True,
            HF_RELIABILITY_MIN_SCALE=0.0,
            HF_RELIABILITY_GATE_MODE="batch_quantile_threshold",
            HF_RELIABILITY_GATE_THRESHOLD=0.44,
            HF_RELIABILITY_GATE_QUANTILE=0.25,
        )
    )
    reliability = torch.tensor([0.20, 0.30, 0.70, 0.80])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
        reliability_weights=reliability,
    )

    assert loss.item() == 10.0


def test_frequency_reliability_quantile_gate_scales_stable_batch():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=True,
            HF_RELIABILITY_MIN_SCALE=0.0,
            HF_RELIABILITY_GATE_MODE="batch_quantile_threshold",
            HF_RELIABILITY_GATE_THRESHOLD=0.44,
            HF_RELIABILITY_GATE_QUANTILE=0.25,
        )
    )
    reliability = torch.tensor([0.50, 0.50, 0.50, 0.50])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=None,
        feat=None,
        target=None,
        target_cam=None,
        cfg=cfg,
        reliability_weights=reliability,
    )

    assert loss.item() == 5.0


def test_difficulty_weights_from_main_score_rank_harder_samples_higher():
    processor = _load_processor_module()
    score = torch.tensor(
        [
            [5.0, 0.0],
            [0.0, 5.0],
            [0.0, 5.0],
            [5.0, 0.0],
        ]
    )
    target = torch.tensor([0, 0, 1, 1])

    weights = processor._difficulty_weights_from_main_score(
        score,
        target,
        mode="ce_soft",
    )

    assert weights[1] > weights[0]
    assert weights[3] > weights[2]
    assert not weights.requires_grad


def test_high_frequency_auxiliary_loss_uses_sample_difficulty_weights_for_id_loss():
    processor = _load_processor_module()
    cfg = SimpleNamespace(
        MODEL=SimpleNamespace(
            HF_ID_WEIGHT=1.0,
            HF_TRIPLET_WEIGHT=0.0,
            HF_EXTRA_WEIGHT=0.0,
            HF_RELIABILITY_WEIGHTING=False,
            IF_LABELSMOOTH="off",
        )
    )
    score = torch.tensor(
        [
            [5.0, 0.0],
            [0.0, 5.0],
        ]
    )
    target = torch.tensor([0, 0])
    sample_weights = torch.tensor([0.0, 1.0])

    loss = processor._high_frequency_auxiliary_loss(
        DummyLoss(),
        score=score,
        feat=None,
        target=target,
        target_cam=None,
        cfg=cfg,
        sample_weights=sample_weights,
    )
    expected = torch.nn.functional.cross_entropy(score, target, reduction="none")[1] / 2.0

    assert torch.allclose(loss, expected)


def test_hard_sample_region_rotation_weights_select_above_mean_ce_loss():
    processor = _load_processor_module()
    score = torch.tensor(
        [
            [5.0, 0.0],
            [0.0, 5.0],
            [0.0, 5.0],
            [0.0, 5.0],
        ]
    )
    target = torch.tensor([0, 0, 0, 1])

    weights = processor._hard_sample_region_rotation_weights(
        score,
        target,
        mode="ce_above_mean",
    )

    assert torch.equal(weights, torch.tensor([0.0, 1.0, 1.0, 0.0]))


def test_easy_sample_weights_select_below_mean_ce_loss():
    processor = _load_processor_module()
    score = torch.tensor(
        [
            [5.0, 0.0],
            [0.0, 5.0],
            [0.0, 5.0],
            [5.0, 0.0],
        ]
    )
    target = torch.tensor([0, 0, 1, 1])

    weights = processor._easy_sample_weights_from_main_score(
        score,
        target,
        mode="ce_below_mean",
    )

    assert torch.equal(weights, torch.tensor([1.0, 0.0, 1.0, 0.0]))


def test_easy_teacher_distillation_loss_uses_only_easy_sample_weights():
    processor = _load_processor_module()
    student = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    weights = torch.tensor([1.0, 0.0])

    loss = processor._easy_teacher_distillation_loss(
        student,
        teacher,
        sample_weights=weights,
    )

    assert torch.allclose(loss, torch.tensor(0.25))


def test_combined_sample_weights_multiply_reliability_sources():
    processor = _load_processor_module()

    weights = processor._combine_sample_weights(
        torch.tensor([1.0, 0.5, 0.0]),
        torch.tensor([0.5, 0.5, 1.0]),
    )

    assert torch.allclose(weights, torch.tensor([0.5, 0.25, 0.0]))


def test_region_rotation_weight_schedule_supports_step_and_linear_warmup():
    processor = _load_processor_module()

    assert processor._region_rotation_weight_for_epoch(0.01, 1, "constant", 0, 0) == 0.01
    assert processor._region_rotation_weight_for_epoch(0.01, 5, "step", 6, 0) == 0.0
    assert processor._region_rotation_weight_for_epoch(0.01, 6, "step", 6, 0) == 0.01
    assert processor._region_rotation_weight_for_epoch(0.01, 10, "linear", 11, 20) == 0.0
    assert processor._region_rotation_weight_for_epoch(0.01, 11, "linear", 11, 20) == 0.001
    assert processor._region_rotation_weight_for_epoch(0.01, 20, "linear", 11, 20) == 0.01


def test_rottrans_loss_function_exposes_split_components():
    make_loss = _load_loss_module().make_loss
    cfg = SimpleNamespace(
        DATALOADER=SimpleNamespace(SAMPLER="softmax_triplet"),
        MODEL=SimpleNamespace(
            METRIC_LOSS_TYPE="triplet",
            NO_MARGIN=True,
            IF_LABELSMOOTH="off",
            ID_LOSS_WEIGHT=1.0,
            TRIPLET_LOSS_WEIGHT=1.0,
        ),
        SOLVER=SimpleNamespace(MARGIN=0.3),
    )
    loss_fn, _ = make_loss(cfg, num_classes=3)
    target = torch.tensor([0, 0, 1, 1, 2, 2])
    score = [torch.randn(6, 3), torch.randn(6, 3)]
    feat = [torch.randn(6, 4), torch.randn(6, 4)]

    components = loss_fn.components(score, feat, target, None)

    assert set(components) == {"id", "triplet", "extra"}
    assert components["id"].ndim == 0
    assert components["triplet"].ndim == 0
    assert components["extra"].ndim == 0

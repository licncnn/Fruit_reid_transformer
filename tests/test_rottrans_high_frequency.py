import importlib.util
from pathlib import Path

import torch


def _load_high_frequency_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "RotTrans"
        / "processor"
        / "high_frequency.py"
    )
    spec = importlib.util.spec_from_file_location("rottrans_high_frequency", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_energy_mask_keeps_highest_energy_patch():
    high_frequency = _load_high_frequency_module()
    energy = torch.zeros(1, 4, 4)
    energy[:, :2, :2] = 10.0

    mask = high_frequency.build_patch_energy_mask(
        energy,
        grid_size=(2, 2),
        keep_ratio=0.25,
    )

    expected = torch.zeros(1, 1, 4, 4)
    expected[:, :, :2, :2] = 1.0
    assert torch.equal(mask, expected)


def test_masked_high_frequency_batch_suppresses_unselected_regions():
    high_frequency = _load_high_frequency_module()
    images = torch.zeros(1, 3, 8, 8)
    images[:, :, :4, :4] = 1.0

    full = high_frequency.build_high_frequency_batch(
        images,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        filter_d=2.0,
    )
    masked = high_frequency.build_high_frequency_batch(
        images,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        filter_d=2.0,
        mask_ratio=0.25,
        mask_grid=(2, 2),
    )

    assert masked.shape == full.shape
    assert (masked == 0).sum() > (full == 0).sum()


def test_attention_frequency_mask_filters_attention_first_then_frequency():
    high_frequency = _load_high_frequency_module()
    energy = torch.tensor(
        [
            [
                [1.0, 9.0],
                [8.0, 7.0],
            ]
        ]
    )
    attention = torch.tensor([[0.90, 0.10, 0.80, 0.70]])

    mask = high_frequency.build_attention_frequency_mask(
        energy,
        attention,
        grid_size=(2, 2),
        attention_keep_ratio=0.75,
        keep_ratio=0.25,
    )

    expected = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]])
    assert torch.equal(mask, expected)


def test_high_frequency_batch_accepts_attention_guided_mask():
    high_frequency = _load_high_frequency_module()
    images = torch.zeros(1, 3, 8, 8)
    images[:, :, :4, :4] = 1.0
    attention = torch.tensor([[1.0, 0.2, 0.9, 0.8]])

    masked = high_frequency.build_high_frequency_batch(
        images,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        filter_d=2.0,
        mask_ratio=0.25,
        mask_grid=(2, 2),
        attention_map=attention,
        attention_keep_ratio=0.75,
        mask_strategy="attention_first",
    )

    assert masked.shape == images.shape
    assert (masked == 0).sum() > 0


def test_soft_attention_frequency_mask_uses_attention_as_weak_boost():
    high_frequency = _load_high_frequency_module()
    energy = torch.tensor(
        [
            [
                [8.0, 7.9],
                [7.8, 7.7],
            ]
        ]
    )
    attention = torch.tensor([[0.0, 0.0, 10.0, 0.0]])

    mask = high_frequency.build_soft_attention_frequency_mask(
        energy,
        attention,
        grid_size=(2, 2),
        keep_ratio=0.25,
        attention_gamma=0.2,
    )

    expected = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]])
    assert torch.equal(mask, expected)


def test_union_attention_frequency_mask_keeps_frequency_and_attention_regions():
    high_frequency = _load_high_frequency_module()
    energy = torch.tensor(
        [
            [
                [9.0, 1.0],
                [1.0, 1.0],
            ]
        ]
    )
    attention = torch.tensor([[0.0, 0.0, 0.0, 10.0]])

    mask = high_frequency.build_union_attention_frequency_mask(
        energy,
        attention,
        grid_size=(2, 2),
        keep_ratio=0.25,
        attention_keep_ratio=0.25,
    )

    expected = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    assert torch.equal(mask, expected)


def test_pigment_residual_map_highlights_soft_dark_defect():
    high_frequency = _load_high_frequency_module()
    rgb = torch.full((1, 3, 32, 32), 0.75)
    rgb[:, :, 12:20, 12:20] = 0.35

    pigment = high_frequency.build_pigment_residual_map(
        rgb,
        blur_kernel=15,
        dark_weight=1.0,
        color_weight=0.0,
    )

    center_score = pigment[:, 14:18, 14:18].mean()
    corner_score = pigment[:, :4, :4].mean()
    assert center_score > corner_score + 0.5


def test_high_frequency_batch_accepts_pigment_aux_map_mode():
    high_frequency = _load_high_frequency_module()
    images = torch.full((1, 3, 32, 32), 0.75)
    images[:, :, 12:20, 12:20] = 0.35

    pigment_img, pigment_mask = high_frequency.build_high_frequency_batch(
        images,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        filter_d=2.0,
        mask_ratio=0.25,
        mask_grid=(4, 4),
        aux_map_mode="pigment",
        pigment_blur_kernel=15,
        return_mask=True,
    )

    assert pigment_img.shape == images.shape
    assert pigment_mask.shape == (1, 1, 32, 32)
    assert pigment_mask.sum() > 0


def test_pigment_blackhat_map_highlights_dark_spot():
    high_frequency = _load_high_frequency_module()
    rgb = torch.full((1, 3, 40, 40), 0.72)
    rgb[:, :, 15:25, 15:25] = 0.32

    pigment = high_frequency.build_pigment_blackhat_map(rgb, blackhat_kernel=15)

    spot_score = pigment[:, 17:23, 17:23].mean()
    background_score = pigment[:, :6, :6].mean()
    assert spot_score > background_score + 0.5


def test_color_light_pigment_map_highlights_pale_spot():
    high_frequency = _load_high_frequency_module()
    image = torch.ones(1, 3, 32, 32) * 0.45
    image[:, :, 12:20, 12:20] = 0.85
    object_mask = torch.ones(1, 1, 32, 32)

    pigment = high_frequency.build_pigment_map_batch(
        image,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        pigment_map_mode="color_light_nonhf_clean",
        pigment_blur_kernel=15,
        pigment_dark_weight=0.20,
        pigment_light_weight=0.35,
        pigment_color_weight=0.30,
        object_mask=object_mask,
    )

    spot_score = pigment[:, 14:18, 14:18].mean()
    background_score = pigment[:, :6, :6].mean()
    assert spot_score > background_score + 0.4


def test_sam_mask_clean_pigment_map_uses_only_object_mask():
    high_frequency = _load_high_frequency_module()
    image = torch.ones(1, 3, 16, 16) * 0.5
    object_mask = torch.zeros(1, 1, 16, 16)
    object_mask[:, :, 4:12, 5:13] = 1.0

    pigment = high_frequency.build_pigment_map_batch(
        image,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        pigment_map_mode="sam_mask_clean",
        object_mask=object_mask,
    )

    assert pigment[0, 6, 6] > 0.9
    assert pigment[0, 2, 2] == 0.0


def test_batch_shuffle_pigment_map_rotates_maps_between_samples():
    high_frequency = _load_high_frequency_module()
    image = torch.ones(3, 3, 16, 16) * 0.8
    image[0, :, 3:5, 3:5] = 0.1
    image[1, :, 7:9, 7:9] = 0.1
    image[2, :, 11:13, 11:13] = 0.1
    object_mask = torch.ones(3, 1, 16, 16)

    clean = high_frequency.build_pigment_map_batch(
        image,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        pigment_map_mode="dark_nonhf_clean",
        object_mask=object_mask,
    )
    shuffled = high_frequency.build_pigment_map_batch(
        image,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        pigment_map_mode="dark_nonhf_clean_batch_shuffle",
        object_mask=object_mask,
    )

    assert torch.allclose(shuffled[0], clean[1])
    assert torch.allclose(shuffled[1], clean[2])
    assert torch.allclose(shuffled[2], clean[0])


def test_high_frequency_batch_accepts_blackhat_pigment_mix():
    high_frequency = _load_high_frequency_module()
    images = torch.full((1, 3, 40, 40), 0.72)
    images[:, :, 15:25, 15:25] = 0.32

    mixed_img, mixed_mask = high_frequency.build_high_frequency_batch(
        images,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        filter_d=4.0,
        mask_ratio=0.25,
        mask_grid=(4, 4),
        aux_map_mode="high_plus_pigment_blackhat",
        pigment_mix_weight=0.10,
        return_mask=True,
    )

    assert mixed_img.shape == images.shape
    assert mixed_mask.shape == (1, 1, 40, 40)
    assert mixed_mask.sum() > 0

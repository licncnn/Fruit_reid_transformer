import torch
import torch.nn.functional as F


# 将单个网格边长或二元尺寸统一转换为 (高度, 宽度)，供块级高频筛选使用。
def _normalize_grid_size(grid_size):
    if grid_size is None:
        return (21, 21)
    if isinstance(grid_size, int):
        return (grid_size, grid_size)
    if len(grid_size) != 2:
        raise ValueError("grid_size must be an int or a pair of ints")
    return (int(grid_size[0]), int(grid_size[1]))


# 将像素级高频能量汇聚到 Transformer 图像块网格，并固定保留能量最高的 Top-r 图像块。
# 返回值会上采样回原图尺寸，可直接用于构造高频分支输入或计算块级空间连通性。
def build_patch_energy_mask(energy, grid_size=(21, 21), keep_ratio=0.25):
    if energy.dim() == 4:
        energy = energy.mean(dim=1)
    if energy.dim() != 3:
        raise ValueError("energy must have shape [B, H, W] or [B, C, H, W]")

    grid_h, grid_w = _normalize_grid_size(grid_size)
    batch_size, height, width = energy.shape
    pooled = F.adaptive_avg_pool2d(energy.unsqueeze(1), (grid_h, grid_w))

    ratio = float(keep_ratio)
    if ratio >= 1.0:
        return torch.ones(batch_size, 1, height, width, device=energy.device, dtype=energy.dtype)
    if ratio <= 0.0:
        return torch.zeros(batch_size, 1, height, width, device=energy.device, dtype=energy.dtype)

    flat = pooled.flatten(1)
    keep_count = max(1, min(flat.size(1), int(flat.size(1) * ratio + 0.999999)))
    top_indices = torch.topk(flat, k=keep_count, dim=1).indices
    grid_mask = torch.zeros_like(flat)
    grid_mask.scatter_(1, top_indices, 1.0)
    grid_mask = grid_mask.view(batch_size, 1, grid_h, grid_w)
    return F.interpolate(grid_mask, size=(height, width), mode="nearest")


def _topk_grid_mask(scores, keep_ratio, grid_h, grid_w, height, width):
    batch_size = scores.size(0)
    ratio = float(keep_ratio)
    if ratio >= 1.0:
        return torch.ones(batch_size, 1, height, width, device=scores.device, dtype=scores.dtype)
    if ratio <= 0.0:
        return torch.zeros(batch_size, 1, height, width, device=scores.device, dtype=scores.dtype)

    keep_count = max(1, min(scores.size(1), int(scores.size(1) * ratio + 0.999999)))
    top_indices = torch.topk(scores, k=keep_count, dim=1).indices
    grid_mask = torch.zeros_like(scores)
    grid_mask.scatter_(1, top_indices, 1.0)
    grid_mask = grid_mask.view(batch_size, 1, grid_h, grid_w)
    return F.interpolate(grid_mask, size=(height, width), mode="nearest")


def _attention_to_grid(attention_map, batch_size, grid_h, grid_w, dtype, device):
    attention = attention_map.detach().to(device=device, dtype=dtype)
    if attention.dim() == 4:
        attention = F.adaptive_avg_pool2d(attention, (grid_h, grid_w)).flatten(1)
    elif attention.dim() == 3:
        attention = F.adaptive_avg_pool2d(attention.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    elif attention.dim() == 2:
        if attention.size(1) != grid_h * grid_w:
            attention = attention.view(batch_size, 1, -1)
            attention = F.interpolate(attention, size=grid_h * grid_w, mode="linear", align_corners=False)
            attention = attention.squeeze(1)
    else:
        raise ValueError("attention_map must have shape [B, N], [B, H, W], or [B, C, H, W]")

    if attention.size(0) != batch_size:
        raise ValueError("attention_map batch size must match energy batch size")
    if attention.size(1) != grid_h * grid_w:
        raise ValueError("attention_map cannot be aligned to the requested grid size")
    return attention


def _normalize_scores(scores):
    min_values = scores.min(dim=1, keepdim=True).values
    max_values = scores.max(dim=1, keepdim=True).values
    return (scores - min_values) / (max_values - min_values + 1e-6)


def _normalize_map_per_image(values):
    batch_size = values.size(0)
    flat = values.view(batch_size, -1)
    min_values = flat.min(dim=1).values.view(batch_size, 1, 1)
    max_values = flat.max(dim=1).values.view(batch_size, 1, 1)
    return (values - min_values) / (max_values - min_values + 1e-6)


def _odd_kernel(kernel_size, height, width):
    kernel = int(kernel_size)
    kernel = max(3, kernel)
    limit = max(3, min(int(height), int(width)) - 1)
    if limit % 2 == 0:
        limit -= 1
    kernel = min(kernel, limit)
    if kernel % 2 == 0:
        kernel += 1
    return max(3, kernel)


def _box_blur(image, kernel_size):
    _batch, _channels, height, width = image.shape
    kernel = _odd_kernel(kernel_size, height, width)
    pad = kernel // 2
    padded = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1)


def build_pigment_residual_map(
    rgb,
    blur_kernel=31,
    dark_weight=0.70,
    color_weight=0.30,
):
    """Return a normalized map for dark/chromatic defects missed by pure high-pass filtering."""
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError("rgb must have shape [B, 3, H, W]")

    blurred_rgb = _box_blur(rgb, blur_kernel)
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    blurred_gray = 0.299 * blurred_rgb[:, 0] + 0.587 * blurred_rgb[:, 1] + 0.114 * blurred_rgb[:, 2]
    dark_residual = torch.relu(blurred_gray - gray)
    color_residual = (rgb - blurred_rgb).abs().mean(dim=1)
    pigment = float(dark_weight) * dark_residual + float(color_weight) * color_residual
    return _normalize_map_per_image(pigment)


def _morphological_close_gray(gray, kernel_size):
    if gray.dim() != 3:
        raise ValueError("gray must have shape [B, H, W]")
    _batch, height, width = gray.shape
    kernel = _odd_kernel(kernel_size, height, width)
    pad = kernel // 2
    gray4 = gray.unsqueeze(1)
    dilated = F.max_pool2d(gray4, kernel_size=kernel, stride=1, padding=pad)
    eroded = -F.max_pool2d(-dilated, kernel_size=kernel, stride=1, padding=pad)
    return eroded.squeeze(1)


def build_pigment_blackhat_map(rgb, blackhat_kernel=15):
    """Return a dark-spot map based on morphological black-hat filtering."""
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError("rgb must have shape [B, 3, H, W]")
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    closed = _morphological_close_gray(gray, blackhat_kernel)
    return _normalize_map_per_image(torch.relu(closed - gray))


def _non_hf_weight_from_high(high, low_percentile=85.0, high_percentile=98.0):
    if high is None:
        return None
    if high.dim() != 3:
        raise ValueError("high must have shape [B, H, W]")
    flat = high.view(high.size(0), -1)
    low = torch.quantile(flat, float(low_percentile) / 100.0, dim=1).view(-1, 1, 1)
    high_q = torch.quantile(flat, float(high_percentile) / 100.0, dim=1).view(-1, 1, 1)
    ramp = ((high - low) / (high_q - low + 1e-6)).clamp(0.0, 1.0)
    return 1.0 - ramp


def build_pigment_dark_nonhf_map(rgb, dark_kernel=33, high=None):
    """Return local dark residuals, with the strongest HF pixels weakly downweighted."""
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError("rgb must have shape [B, 3, H, W]")
    blurred_rgb = _box_blur(rgb, dark_kernel)
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    blurred_gray = 0.299 * blurred_rgb[:, 0] + 0.587 * blurred_rgb[:, 1] + 0.114 * blurred_rgb[:, 2]
    dark = _normalize_map_per_image(torch.relu(blurred_gray - gray))
    non_hf = _non_hf_weight_from_high(high.detach().float() if high is not None else None)
    if non_hf is not None:
        dark = _normalize_map_per_image(dark * non_hf.to(device=dark.device, dtype=dark.dtype))
    return dark


def _rgb_to_lab_proxy(rgb):
    """Return perceptual-ish L/a/b channels without depending on external color libraries."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lightness = 0.299 * r + 0.587 * g + 0.114 * b
    a = r - g
    b_channel = 0.5 * (r + g) - b
    return lightness, a, b_channel


def _rgb_saturation_hue_proxy(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    max_values = rgb.max(dim=1).values
    min_values = rgb.min(dim=1).values
    chroma = max_values - min_values
    saturation = chroma / max_values.clamp_min(1e-6)
    hue_x = 2.0 * r - g - b
    hue_y = 1.7320508075688772 * (g - b)
    return saturation, hue_x, hue_y


def _apply_weak_nonhf(pigment, high):
    non_hf = _non_hf_weight_from_high(high.detach().float() if high is not None else None)
    if non_hf is None:
        return _normalize_map_per_image(pigment)
    weighted = pigment * (0.25 + 0.75 * non_hf.to(device=pigment.device, dtype=pigment.dtype))
    return _normalize_map_per_image(weighted)


def build_pigment_chromatic_map(
    rgb,
    blur_kernel=33,
    high=None,
    mode="ccr",
    dark_weight=0.40,
    light_weight=0.00,
    ab_weight=0.40,
    saturation_weight=0.20,
):
    """Return SAM-constrained color-change cues for CCR-style reliability.

    The maps target low/mid-frequency color variation rather than only dark spots:
    dark captures local darkening, light captures pale/bright local marks, ab
    captures red/green/yellow/blue shifts, and saturation captures color purity
    changes. A weak non-HF weight keeps this cue complementary to HFA without
    deleting useful color boundaries.
    """
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError("rgb must have shape [B, 3, H, W]")
    blurred_rgb = _box_blur(rgb, blur_kernel)
    lightness, a, b_channel = _rgb_to_lab_proxy(rgb)
    base_l, base_a, base_b = _rgb_to_lab_proxy(blurred_rgb)
    saturation, hue_x, hue_y = _rgb_saturation_hue_proxy(rgb)
    base_saturation, base_hue_x, base_hue_y = _rgb_saturation_hue_proxy(blurred_rgb)

    dark = _normalize_map_per_image(torch.relu(base_l - lightness))
    light = _normalize_map_per_image(torch.relu(lightness - base_l))
    ab = _normalize_map_per_image(torch.sqrt((a - base_a).pow(2) + (b_channel - base_b).pow(2) + 1e-8))
    saturation_delta = _normalize_map_per_image((saturation - base_saturation).abs())
    hue_delta = _normalize_map_per_image(torch.sqrt((hue_x - base_hue_x).pow(2) + (hue_y - base_hue_y).pow(2) + 1e-8))
    deltae = _normalize_map_per_image(
        torch.sqrt(
            0.30 * (lightness - base_l).pow(2)
            + (a - base_a).pow(2)
            + (b_channel - base_b).pow(2)
            + 1e-8
        )
    )
    hs = _normalize_map_per_image(0.50 * saturation_delta + 0.50 * hue_delta)

    mode = str(mode or "ccr").lower()
    if mode in ("ab", "c_ab", "chromatic_ab"):
        pigment = ab
    elif mode in ("s", "sat", "saturation", "c_s", "hs", "hsv"):
        pigment = hs
    elif mode in ("deltae", "de", "c_deltae", "lab_deltae"):
        pigment = deltae
    elif mode in ("color_light", "c_color_light", "ccr_light", "balanced_color", "color_balanced"):
        pigment = _normalize_map_per_image(
            float(dark_weight) * dark
            + float(light_weight) * light
            + float(ab_weight) * ab
            + float(saturation_weight) * hs
        )
    elif mode in ("ccr", "c_color", "color", "chromatic_complementary"):
        pigment = _normalize_map_per_image(
            float(dark_weight) * dark
            + float(ab_weight) * ab
            + float(saturation_weight) * hs
        )
    else:
        raise ValueError("chromatic map mode must be one of ab, saturation, deltae, or ccr")
    return _apply_weak_nonhf(pigment, high)


def _erode_binary_mask(mask, radius):
    radius = int(radius)
    binary = (mask > 0.5).to(dtype=mask.dtype)
    if radius <= 0:
        return binary
    kernel = 2 * radius + 1
    inverted = 1.0 - binary
    dilated_background = F.max_pool2d(inverted, kernel_size=kernel, stride=1, padding=radius)
    return (1.0 - dilated_background).clamp(0.0, 1.0)


def _rgb_saturation_value(rgb):
    max_values = rgb.max(dim=1).values
    min_values = rgb.min(dim=1).values
    saturation = (max_values - min_values) / max_values.clamp_min(1e-6)
    return saturation, max_values


def _clean_pigment_map(
    pigment,
    rgb,
    object_mask=None,
    inner_erode=0,
    suppress_highlight=False,
    highlight_value_threshold=0.92,
    highlight_saturation_threshold=0.30,
):
    valid = torch.ones_like(pigment)
    if object_mask is not None:
        mask = object_mask.to(device=pigment.device, dtype=pigment.dtype)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if mask.shape[-2:] != pigment.shape[-2:]:
            mask = F.interpolate(mask, size=pigment.shape[-2:], mode="nearest")
        valid = valid * _erode_binary_mask(mask, inner_erode).squeeze(1)
    if suppress_highlight:
        saturation, value = _rgb_saturation_value(rgb)
        highlight = (value > float(highlight_value_threshold)) & (
            saturation < float(highlight_saturation_threshold)
        )
        valid = valid * (~highlight).to(dtype=pigment.dtype)

    cleaned = pigment * valid
    batch_size = cleaned.size(0)
    flat = cleaned.view(batch_size, -1)
    valid_flat = valid.view(batch_size, -1) > 0.5
    out = torch.zeros_like(flat)
    for index in range(batch_size):
        selected = valid_flat[index]
        if not bool(selected.any()):
            continue
        vals = flat[index, selected]
        lo = vals.min()
        hi = vals.max()
        out[index, selected] = (vals - lo) / (hi - lo + 1e-6)
    return out.view_as(cleaned)


def _object_mask_as_pigment_map(rgb, object_mask):
    if object_mask is None:
        raise ValueError("sam_mask_clean pigment mode requires object_mask")
    mask = object_mask.to(device=rgb.device, dtype=rgb.dtype)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[-2:] != rgb.shape[-2:]:
        mask = F.interpolate(mask, size=rgb.shape[-2:], mode="nearest")
    return (mask.squeeze(1) > 0.5).to(dtype=rgb.dtype)


def _batch_shuffle_map(values):
    if values.size(0) <= 1:
        return values
    return torch.roll(values, shifts=-1, dims=0)


def build_pigment_map_batch(
    images,
    mean,
    std,
    pigment_map_mode="residual",
    pigment_blur_kernel=31,
    pigment_dark_weight=0.70,
    pigment_light_weight=0.00,
    pigment_color_weight=0.30,
    pigment_blackhat_kernel=15,
    high=None,
    object_mask=None,
    pigment_clean_inner_erode=0,
    pigment_clean_highlight_suppress=False,
    pigment_highlight_value_threshold=0.92,
    pigment_highlight_saturation_threshold=0.30,
):
    device = images.device
    dtype = images.dtype
    mean_tensor = torch.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    rgb = (images * std_tensor + mean_tensor).clamp(0.0, 1.0).float()
    return _build_pigment_aux_map(
        rgb,
        pigment_map_mode=pigment_map_mode,
        pigment_blur_kernel=pigment_blur_kernel,
        pigment_dark_weight=pigment_dark_weight,
        pigment_light_weight=pigment_light_weight,
        pigment_color_weight=pigment_color_weight,
        pigment_blackhat_kernel=pigment_blackhat_kernel,
        high=high,
        object_mask=object_mask,
        pigment_clean_inner_erode=pigment_clean_inner_erode,
        pigment_clean_highlight_suppress=pigment_clean_highlight_suppress,
        pigment_highlight_value_threshold=pigment_highlight_value_threshold,
        pigment_highlight_saturation_threshold=pigment_highlight_saturation_threshold,
    )


def _build_pigment_aux_map(
    rgb,
    pigment_map_mode="residual",
    pigment_blur_kernel=31,
    pigment_dark_weight=0.70,
    pigment_light_weight=0.00,
    pigment_color_weight=0.30,
    pigment_blackhat_kernel=15,
    high=None,
    object_mask=None,
    pigment_clean_inner_erode=0,
    pigment_clean_highlight_suppress=False,
    pigment_highlight_value_threshold=0.92,
    pigment_highlight_saturation_threshold=0.30,
):
    mode = str(pigment_map_mode or "residual").lower()
    batch_shuffle = mode.endswith("_batch_shuffle")
    if batch_shuffle:
        mode = mode[: -len("_batch_shuffle")]
    clean = mode.endswith("_clean") or mode in ("clean", "blackhatclean", "p5", "sam_mask")
    base_mode = mode[:-6] if mode.endswith("_clean") else mode
    if base_mode in ("residual", "current", "p0", "clean"):
        pigment = build_pigment_residual_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            dark_weight=pigment_dark_weight,
            color_weight=pigment_color_weight,
        )
    elif base_mode in ("sam_mask", "sam", "object_mask", "foreground_mask"):
        pigment = _object_mask_as_pigment_map(rgb, object_mask)
        clean = False
    elif base_mode in ("dark_nonhf", "darkl_nonhf", "c_dark", "c_dark_nonhf"):
        pigment = build_pigment_dark_nonhf_map(
            rgb,
            dark_kernel=pigment_blur_kernel,
            high=high,
        )
    elif base_mode in ("ab_nonhf", "c_ab", "c_ab_nonhf", "chromatic_ab", "lab_ab"):
        pigment = build_pigment_chromatic_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            high=high,
            mode="ab",
            dark_weight=pigment_dark_weight,
            light_weight=pigment_light_weight,
            ab_weight=pigment_color_weight,
        )
    elif base_mode in ("sat_nonhf", "s_nonhf", "c_s", "c_s_nonhf", "hsv_s", "hs_nonhf"):
        pigment = build_pigment_chromatic_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            high=high,
            mode="saturation",
            dark_weight=pigment_dark_weight,
            light_weight=pigment_light_weight,
            ab_weight=pigment_color_weight,
        )
    elif base_mode in ("deltae_nonhf", "c_deltae", "c_deltae_nonhf", "lab_deltae"):
        pigment = build_pigment_chromatic_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            high=high,
            mode="deltae",
            dark_weight=pigment_dark_weight,
            light_weight=pigment_light_weight,
            ab_weight=pigment_color_weight,
        )
    elif base_mode in (
        "color_light_nonhf",
        "c_color_light",
        "c_color_light_nonhf",
        "ccr_light",
        "ccr_light_nonhf",
        "balanced_color",
        "balanced_color_nonhf",
    ):
        pigment = build_pigment_chromatic_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            high=high,
            mode="color_light",
            dark_weight=pigment_dark_weight,
            light_weight=pigment_light_weight,
            ab_weight=pigment_color_weight,
            saturation_weight=max(
                0.0,
                1.0
                - float(pigment_dark_weight)
                - float(pigment_light_weight)
                - float(pigment_color_weight),
            ),
        )
    elif base_mode in ("ccr_nonhf", "c_ccr", "c_ccr_nonhf", "ccr", "c_color"):
        pigment = build_pigment_chromatic_map(
            rgb,
            blur_kernel=pigment_blur_kernel,
            high=high,
            mode="ccr",
            dark_weight=pigment_dark_weight,
            light_weight=pigment_light_weight,
            ab_weight=pigment_color_weight,
            saturation_weight=max(
                0.0,
                1.0
                - float(pigment_dark_weight)
                - float(pigment_light_weight)
                - float(pigment_color_weight),
            ),
        )
    elif base_mode in (
        "blackhat",
        "black_hat",
        "dark_blackhat",
        "blackhat_clean",
        "black_hat_clean",
        "p4",
        "p5",
        "blackhatclean",
    ):
        pigment = build_pigment_blackhat_map(rgb, pigment_blackhat_kernel)
    else:
        raise ValueError(
            "HF_PIGMENT_MAP_MODE must be residual, dark_nonhf, ab_nonhf, "
            "sat_nonhf, deltae_nonhf, color_light_nonhf, ccr_nonhf, "
            "blackhat, or blackhat_clean"
        )

    if clean:
        pigment = _clean_pigment_map(
            pigment,
            rgb,
            object_mask=object_mask,
            inner_erode=pigment_clean_inner_erode,
            suppress_highlight=pigment_clean_highlight_suppress,
            highlight_value_threshold=pigment_highlight_value_threshold,
            highlight_saturation_threshold=pigment_highlight_saturation_threshold,
        )
    if batch_shuffle:
        pigment = _batch_shuffle_map(pigment)
    return pigment


def build_attention_frequency_mask(
    energy,
    attention_map,
    grid_size=(21, 21),
    attention_keep_ratio=0.70,
    keep_ratio=0.25,
):
    if energy.dim() == 4:
        energy = energy.mean(dim=1)
    if energy.dim() != 3:
        raise ValueError("energy must have shape [B, H, W] or [B, C, H, W]")

    grid_h, grid_w = _normalize_grid_size(grid_size)
    batch_size, height, width = energy.shape
    pooled_energy = F.adaptive_avg_pool2d(energy.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    attention = _attention_to_grid(attention_map, batch_size, grid_h, grid_w, energy.dtype, energy.device)

    total_patches = grid_h * grid_w
    freq_ratio = float(keep_ratio)
    attn_ratio = float(attention_keep_ratio)
    if freq_ratio <= 0.0 or attn_ratio <= 0.0:
        return torch.zeros(batch_size, 1, height, width, device=energy.device, dtype=energy.dtype)
    if freq_ratio >= 1.0 and attn_ratio >= 1.0:
        return torch.ones(batch_size, 1, height, width, device=energy.device, dtype=energy.dtype)

    attention_keep_count = max(1, min(total_patches, int(total_patches * attn_ratio + 0.999999)))
    frequency_keep_count = max(1, min(attention_keep_count, int(total_patches * freq_ratio + 0.999999)))

    attention_indices = torch.topk(attention, k=attention_keep_count, dim=1).indices
    candidate_mask = torch.zeros_like(pooled_energy, dtype=torch.bool)
    candidate_mask.scatter_(1, attention_indices, True)

    candidate_energy = pooled_energy.masked_fill(~candidate_mask, torch.finfo(pooled_energy.dtype).min)
    frequency_indices = torch.topk(candidate_energy, k=frequency_keep_count, dim=1).indices

    grid_mask = torch.zeros_like(pooled_energy)
    grid_mask.scatter_(1, frequency_indices, 1.0)
    grid_mask = grid_mask.view(batch_size, 1, grid_h, grid_w)
    return F.interpolate(grid_mask, size=(height, width), mode="nearest")


def build_soft_attention_frequency_mask(
    energy,
    attention_map,
    grid_size=(21, 21),
    keep_ratio=0.25,
    attention_gamma=0.2,
):
    if energy.dim() == 4:
        energy = energy.mean(dim=1)
    if energy.dim() != 3:
        raise ValueError("energy must have shape [B, H, W] or [B, C, H, W]")

    grid_h, grid_w = _normalize_grid_size(grid_size)
    batch_size, height, width = energy.shape
    pooled_energy = F.adaptive_avg_pool2d(energy.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    attention = _attention_to_grid(attention_map, batch_size, grid_h, grid_w, energy.dtype, energy.device)
    attention = _normalize_scores(attention)
    scores = pooled_energy * (1.0 + float(attention_gamma) * attention)
    return _topk_grid_mask(scores, keep_ratio, grid_h, grid_w, height, width)


def build_union_attention_frequency_mask(
    energy,
    attention_map,
    grid_size=(21, 21),
    keep_ratio=0.25,
    attention_keep_ratio=0.10,
):
    if energy.dim() == 4:
        energy = energy.mean(dim=1)
    if energy.dim() != 3:
        raise ValueError("energy must have shape [B, H, W] or [B, C, H, W]")

    grid_h, grid_w = _normalize_grid_size(grid_size)
    batch_size, height, width = energy.shape
    pooled_energy = F.adaptive_avg_pool2d(energy.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    attention = _attention_to_grid(attention_map, batch_size, grid_h, grid_w, energy.dtype, energy.device)

    frequency_mask = _topk_grid_mask(pooled_energy, keep_ratio, grid_h, grid_w, grid_h, grid_w)
    attention_mask = _topk_grid_mask(attention, attention_keep_ratio, grid_h, grid_w, grid_h, grid_w)
    grid_mask = torch.maximum(frequency_mask, attention_mask)
    return F.interpolate(grid_mask, size=(height, width), mode="nearest")


# 批量构造 HFA-RW 的高频辅助分支输入。
# 主要流程为：反归一化 RGB 图像、灰度化、FFT 频域高斯高通、逆变换得到高频响应，
# 再按配置执行 Top-r/注意力筛选并返回高频图像、响应能量和选中区域掩码。
def build_high_frequency_batch(
    images,
    mean,
    std,
    filter_d=70.0,
    mask_ratio=None,
    mask_grid=None,
    attention_map=None,
    attention_keep_ratio=None,
    mask_strategy="frequency",
    attention_gamma=0.2,
    aux_map_mode="high_frequency",
    pigment_blur_kernel=31,
    pigment_dark_weight=0.70,
    pigment_light_weight=0.00,
    pigment_color_weight=0.30,
    pigment_mix_weight=0.30,
    pigment_map_mode="residual",
    pigment_blackhat_kernel=15,
    object_mask=None,
    pigment_clean_inner_erode=0,
    pigment_clean_highlight_suppress=False,
    pigment_highlight_value_threshold=0.92,
    pigment_highlight_saturation_threshold=0.30,
    return_mask=False,
    return_energy=False,
):
    device = images.device
    dtype = images.dtype
    mean_tensor = torch.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)

    rgb = (images * std_tensor + mean_tensor).clamp(0.0, 1.0).float()
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    batch_size, height, width = gray.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=gray.dtype),
        torch.arange(width, device=device, dtype=gray.dtype),
        indexing="ij",
    )
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    distance_square = (yy - center_y).pow(2) + (xx - center_x).pow(2)
    high_pass = 1.0 - torch.exp(-distance_square / (2.0 * float(filter_d) ** 2))

    spectrum = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
    filtered = spectrum * high_pass.view(1, height, width)
    high = torch.fft.ifft2(torch.fft.ifftshift(filtered, dim=(-2, -1))).abs()

    flat = high.view(batch_size, -1)
    min_values = flat.min(dim=1).values.view(batch_size, 1, 1)
    max_values = flat.max(dim=1).values.view(batch_size, 1, 1)
    high = (high - min_values) / (max_values - min_values + 1e-6)

    aux_mode = str(aux_map_mode or "high_frequency").lower()
    if aux_mode in ("high_frequency", "hf", "frequency"):
        aux_map = high
    elif aux_mode in (
        "pigment",
        "pigment_only",
        "chromatic",
        "chromatic_defect",
        "pigment_residual_only",
        "pigment_blackhat",
        "pigment_blackhat_clean",
        "blackhat",
        "blackhat_clean",
    ):
        if aux_mode in ("pigment_blackhat", "blackhat"):
            pigment_map_mode = "blackhat"
        elif aux_mode in ("pigment_blackhat_clean", "blackhat_clean"):
            pigment_map_mode = "blackhat_clean"
        aux_map = _build_pigment_aux_map(
            rgb,
            pigment_map_mode=pigment_map_mode,
            pigment_blur_kernel=pigment_blur_kernel,
            pigment_dark_weight=pigment_dark_weight,
            pigment_light_weight=pigment_light_weight,
            pigment_color_weight=pigment_color_weight,
            pigment_blackhat_kernel=pigment_blackhat_kernel,
            high=high,
            object_mask=object_mask,
            pigment_clean_inner_erode=pigment_clean_inner_erode,
            pigment_clean_highlight_suppress=pigment_clean_highlight_suppress,
            pigment_highlight_value_threshold=pigment_highlight_value_threshold,
            pigment_highlight_saturation_threshold=pigment_highlight_saturation_threshold,
        )
    elif aux_mode in (
        "high_plus_pigment",
        "hf_plus_pigment",
        "pigment_residual",
        "hf_pigment",
        "high_plus_pigment_blackhat",
        "hf_plus_blackhat",
        "high_plus_pigment_blackhat_clean",
        "hf_plus_blackhat_clean",
    ):
        if aux_mode in ("high_plus_pigment_blackhat", "hf_plus_blackhat"):
            pigment_map_mode = "blackhat"
        elif aux_mode in ("high_plus_pigment_blackhat_clean", "hf_plus_blackhat_clean"):
            pigment_map_mode = "blackhat_clean"
        pigment = _build_pigment_aux_map(
            rgb,
            pigment_map_mode=pigment_map_mode,
            pigment_blur_kernel=pigment_blur_kernel,
            pigment_dark_weight=pigment_dark_weight,
            pigment_light_weight=pigment_light_weight,
            pigment_color_weight=pigment_color_weight,
            pigment_blackhat_kernel=pigment_blackhat_kernel,
            high=high,
            object_mask=object_mask,
            pigment_clean_inner_erode=pigment_clean_inner_erode,
            pigment_clean_highlight_suppress=pigment_clean_highlight_suppress,
            pigment_highlight_value_threshold=pigment_highlight_value_threshold,
            pigment_highlight_saturation_threshold=pigment_highlight_saturation_threshold,
        )
        aux_map = _normalize_map_per_image(high + float(pigment_mix_weight) * pigment)
    else:
        raise ValueError(
            "aux_map_mode must be one of high_frequency, pigment, high_plus_pigment, "
            "pigment_blackhat, or high_plus_pigment_blackhat"
        )
    high = aux_map
    high_energy = high.detach()

    mask = None
    if mask_ratio is not None:
        grid_size = _normalize_grid_size(mask_grid)
        strategy = str(mask_strategy or "frequency").lower()
        if attention_map is not None and strategy == "attention_first":
            mask = build_attention_frequency_mask(
                high,
                attention_map,
                grid_size,
                attention_keep_ratio=attention_keep_ratio if attention_keep_ratio is not None else 1.0,
                keep_ratio=mask_ratio,
            )
        elif attention_map is not None and strategy == "soft_attention":
            mask = build_soft_attention_frequency_mask(
                high,
                attention_map,
                grid_size,
                keep_ratio=mask_ratio,
                attention_gamma=attention_gamma,
            )
        elif attention_map is not None and strategy == "union":
            mask = build_union_attention_frequency_mask(
                high,
                attention_map,
                grid_size,
                keep_ratio=mask_ratio,
                attention_keep_ratio=attention_keep_ratio if attention_keep_ratio is not None else 0.10,
            )
        elif strategy not in ("frequency", "attention_first", "soft_attention", "union"):
            raise ValueError("mask_strategy must be one of frequency, attention_first, soft_attention, or union")
        else:
            mask = build_patch_energy_mask(high, grid_size, mask_ratio)
        high = high * mask.squeeze(1)

    high = high.unsqueeze(1).repeat(1, 3, 1, 1).to(dtype=dtype)

    normalized = (high - mean_tensor) / std_tensor
    if return_mask:
        if mask is None:
            mask = torch.ones(batch_size, 1, height, width, device=device, dtype=dtype)
        if return_energy:
            return normalized, mask.detach(), high_energy
        return normalized, mask.detach()
    if return_energy:
        return normalized, high_energy
    return normalized

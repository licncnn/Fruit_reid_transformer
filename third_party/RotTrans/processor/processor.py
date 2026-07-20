import logging
import os
import time
import copy
from pathlib import Path, PurePosixPath, PureWindowsPath
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from PIL import Image
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
from .high_frequency import build_high_frequency_batch, build_pigment_map_batch


def _primary_feature(feat):
    if isinstance(feat, list):
        return feat[0]
    return feat


# 约束主分支特征与高频辅助分支特征在归一化嵌入空间中保持一致。
# 默认停止主分支目标的梯度，使高频分支向主分支表示靠近，而不是相互牵制。
def _consistency_loss(feat, high_feat, detach_target=True):
    target = F.normalize(_primary_feature(feat), dim=1)
    high = F.normalize(_primary_feature(high_feat), dim=1)
    if detach_target:
        target = target.detach()
    return F.mse_loss(high, target)


def _tokens_to_map(tokens, grid_size):
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    batch_size, num_tokens, dim = tokens.shape
    if num_tokens != grid_h * grid_w:
        raise ValueError("region rotation token count does not match grid size")
    return tokens.transpose(1, 2).contiguous().view(batch_size, dim, grid_h, grid_w)


def _map_to_tokens(token_map):
    return token_map.flatten(2).transpose(1, 2).contiguous()


def _selected_mask_to_grid(selected_mask, target_tokens, grid_size):
    batch_size = target_tokens.size(0)
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    if selected_mask is None:
        return target_tokens.new_ones(batch_size, 1, grid_h, grid_w)

    mask = selected_mask.to(device=target_tokens.device, dtype=target_tokens.dtype)
    if mask.dim() == 2:
        mask = mask.view(batch_size, 1, grid_h, grid_w)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError("selected_mask must have shape [B, N], [B, H, W], or [B, 1, H, W]")

    if mask.size(0) != batch_size:
        raise ValueError("selected_mask batch size must match token batch size")
    if mask.shape[-2:] != (grid_h, grid_w):
        mask = F.adaptive_avg_pool2d(mask, (grid_h, grid_w))
    return (mask > 0.5).to(dtype=target_tokens.dtype)


def _masked_region_rotation_token_loss(region_payload, detach_target=True, sample_weights=None):
    target_tokens = region_payload["target_tokens"]
    grid_size = region_payload.get("grid_size")
    if grid_size is None:
        num_tokens = target_tokens.size(1)
        side = int(num_tokens ** 0.5)
        if side * side != num_tokens:
            raise ValueError("grid_size is required for non-square token maps")
        grid_size = (side, side)

    target = F.normalize(target_tokens, dim=-1)
    if detach_target:
        target = target.detach()

    inverse_rotated_tokens = region_payload.get("inverse_rotated_tokens")
    valid_masks = region_payload.get("valid_masks")
    if inverse_rotated_tokens is None or valid_masks is None:
        selected_mask = _selected_mask_to_grid(region_payload.get("selected_mask"), target_tokens, grid_size)
        inverse_rotated_tokens = []
        valid_masks = []
        for rotated_tokens, degree in zip(region_payload["rotated_tokens"], region_payload["degrees"]):
            rotated_map = _tokens_to_map(rotated_tokens, grid_size)
            inverse_map = TF.rotate(
                rotated_map,
                angle=-float(degree),
                interpolation=InterpolationMode.NEAREST,
            )
            inverse_rotated_tokens.append(_map_to_tokens(inverse_map))

            rotated_mask = TF.rotate(
                selected_mask,
                angle=float(degree),
                interpolation=InterpolationMode.NEAREST,
            )
            inverse_mask = TF.rotate(
                rotated_mask,
                angle=-float(degree),
                interpolation=InterpolationMode.NEAREST,
            )
            valid_masks.append(((selected_mask > 0.5) & (inverse_mask > 0.5)).flatten(1))

    branch_losses = []
    for inverse_tokens, valid_mask in zip(inverse_rotated_tokens, valid_masks):
        inverse = F.normalize(inverse_tokens.to(device=target.device, dtype=target.dtype), dim=-1)
        mask = valid_mask.to(device=target.device, dtype=target.dtype)
        if mask.dim() == 4:
            mask = mask.flatten(1)
        elif mask.dim() == 3:
            mask = mask.view(mask.size(0), -1)
        if mask.size(1) != target.size(1):
            raise ValueError("valid_mask token count must match target token count")

        element_loss = F.smooth_l1_loss(inverse, target, reduction="none").mean(dim=-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        branch_losses.append((element_loss * mask).sum(dim=1) / denom)

    if not branch_losses:
        return target_tokens.sum() * 0.0
    per_sample = torch.stack(branch_losses, dim=0).mean(dim=0)
    if sample_weights is not None:
        weights = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype).view(-1)
        if weights.numel() != per_sample.numel():
            raise ValueError("sample_weights batch size must match region rotation loss batch size")
        return (per_sample * weights).mean()
    return per_sample.mean()


def _region_rotation_consistency_loss(feat, detach_target=True, region_payload=None, sample_weights=None):
    if region_payload is not None:
        return _masked_region_rotation_token_loss(region_payload, detach_target, sample_weights)

    if not isinstance(feat, (list, tuple)) or len(feat) <= 1:
        return _primary_feature(feat).sum() * 0.0

    target = F.normalize(feat[0], dim=1)
    rotated = torch.stack([F.normalize(branch_feat, dim=1) for branch_feat in feat[1:]], dim=0).mean(dim=0)
    if detach_target:
        target = target.detach()
    per_sample = F.mse_loss(rotated, target, reduction="none").mean(dim=1)
    if sample_weights is not None:
        weights = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype).view(-1)
        if weights.numel() != per_sample.numel():
            raise ValueError("sample_weights batch size must match region rotation loss batch size")
        return (per_sample * weights).mean()
    return per_sample.mean()


def _adaptive_region_rotation_weights(attention_map, frequency_energy, grid_size=(21, 21)):
    if attention_map is None:
        return None

    if frequency_energy.dim() == 4:
        frequency_energy = frequency_energy.mean(dim=1)
    if frequency_energy.dim() != 3:
        raise ValueError("frequency_energy must have shape [B, H, W] or [B, C, H, W]")

    batch_size = frequency_energy.size(0)
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    frequency = F.adaptive_avg_pool2d(frequency_energy.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    attention = attention_map.detach().to(device=frequency.device, dtype=frequency.dtype)

    if attention.dim() == 4:
        attention = F.adaptive_avg_pool2d(attention, (grid_h, grid_w)).flatten(1)
    elif attention.dim() == 3:
        attention = F.adaptive_avg_pool2d(attention.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    elif attention.dim() == 2:
        if attention.size(1) != grid_h * grid_w:
            attention = F.interpolate(
                attention.view(batch_size, 1, -1),
                size=grid_h * grid_w,
                mode="linear",
                align_corners=False,
            ).squeeze(1)
    else:
        raise ValueError("attention_map must have shape [B, N], [B, H, W], or [B, C, H, W]")

    if attention.size(0) != batch_size or attention.size(1) != frequency.size(1):
        raise ValueError("attention_map cannot be aligned with frequency_energy")

    attention = attention - attention.mean(dim=1, keepdim=True)
    frequency = frequency - frequency.mean(dim=1, keepdim=True)
    numerator = (attention * frequency).sum(dim=1)
    denominator = attention.pow(2).sum(dim=1).sqrt() * frequency.pow(2).sum(dim=1).sqrt()
    corr = numerator / denominator.clamp_min(1e-6)
    return corr.clamp(0.0, 1.0)


def _mask_to_grid(mask, batch_size, grid_size, device, dtype):
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    if mask is None:
        return torch.ones(batch_size, 1, grid_h, grid_w, device=device, dtype=dtype)

    mask = mask.to(device=device, dtype=dtype)
    if mask.dim() == 2:
        if mask.size(1) != grid_h * grid_w:
            mask = F.interpolate(
                mask.view(batch_size, 1, -1),
                size=grid_h * grid_w,
                mode="linear",
                align_corners=False,
            ).squeeze(1)
        mask = mask.view(batch_size, 1, grid_h, grid_w)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError("mask must have shape [B, N], [B, H, W], or [B, 1, H, W]")

    if mask.size(0) != batch_size:
        raise ValueError("mask batch size must match region rotation batch size")
    if mask.shape[-2:] != (grid_h, grid_w):
        mask = F.adaptive_avg_pool2d(mask, (grid_h, grid_w))
    return (mask > 0.5).to(dtype=dtype)


# 在块级二值掩码中计算“最大连通区域面积 / 全部选中区域面积”。
# 该比例用于判断高频响应是否集中在连续主体纹理上，还是零散分布于背景和边缘。
def _largest_component_ratios(mask):
    if mask.dim() == 4:
        mask = mask.squeeze(1)
    if mask.dim() == 2:
        side = int(mask.size(1) ** 0.5)
        if side * side != mask.size(1):
            raise ValueError("flat mask must have square token count")
        mask = mask.view(mask.size(0), side, side)
    if mask.dim() != 3:
        raise ValueError("mask must have shape [B, H, W], [B, 1, H, W], or [B, N]")

    masks = (mask.detach() > 0.5).to("cpu")
    ratios = []
    for sample in masks:
        height, width = sample.shape
        total = int(sample.sum().item())
        if total == 0:
            ratios.append(0.0)
            continue

        visited = torch.zeros_like(sample, dtype=torch.bool)
        largest = 0
        for row in range(height):
            for col in range(width):
                if not bool(sample[row, col]) or bool(visited[row, col]):
                    continue

                component_size = 0
                stack = [(row, col)]
                visited[row, col] = True
                while stack:
                    cur_row, cur_col = stack.pop()
                    component_size += 1
                    for next_row, next_col in (
                        (cur_row - 1, cur_col),
                        (cur_row + 1, cur_col),
                        (cur_row, cur_col - 1),
                        (cur_row, cur_col + 1),
                    ):
                        if (
                            0 <= next_row < height
                            and 0 <= next_col < width
                            and bool(sample[next_row, next_col])
                            and not bool(visited[next_row, next_col])
                        ):
                            visited[next_row, next_col] = True
                            stack.append((next_row, next_col))
                largest = max(largest, component_size)
        ratios.append(largest / float(total))

    return torch.tensor(ratios, device=mask.device, dtype=mask.dtype)


def _normalize_int_list(values, default):
    if values is None:
        return list(default)
    if isinstance(values, int):
        return [int(values)]
    return [int(value) for value in values]


def _normalize_float_list(values, count, default):
    if values is None:
        weights = list(default)
    elif isinstance(values, (float, int)):
        weights = [float(values)]
    else:
        weights = [float(value) for value in values]
    if len(weights) != count:
        raise ValueError("multi-scale connectivity grids and weights must have the same length")
    total = sum(weights)
    if total <= 0:
        raise ValueError("multi-scale connectivity weights must sum to a positive value")
    return [weight / total for weight in weights]


def _multiscale_connectivity_weights(
    mask,
    grids=(7, 14, 21),
    weights=(0.5, 0.3, 0.2),
    base_grid_size=(21, 21),
):
    if mask is None:
        return None
    batch_size = mask.size(0)
    dtype = mask.dtype
    device = mask.device
    base_grid = _mask_to_grid(mask, batch_size, base_grid_size, device, dtype)
    grids = _normalize_int_list(grids, (7, 14, 21))
    weights = _normalize_float_list(weights, len(grids), (0.5, 0.3, 0.2))

    connectivity = base_grid.new_zeros(batch_size)
    for grid, weight in zip(grids, weights):
        grid_mask = _mask_to_grid(mask, batch_size, (grid, grid), device, dtype)
        connectivity = connectivity + float(weight) * _largest_component_ratios(grid_mask)
    return connectivity.clamp(0.0, 1.0)


def _shape_compactness_weights(mask, grid_size=(21, 21)):
    if mask is None:
        return None
    batch_size = mask.size(0)
    dtype = mask.dtype
    device = mask.device
    mask_grid = _mask_to_grid(mask, batch_size, grid_size, device, dtype)
    mask_bool = mask_grid > 0.5
    area = mask_bool.flatten(1).sum(dim=1).float()
    if mask_bool.shape[-2] < 2 or mask_bool.shape[-1] < 2:
        return torch.ones(batch_size, device=device, dtype=dtype)

    horizontal = mask_bool[:, :, :, 1:] != mask_bool[:, :, :, :-1]
    vertical = mask_bool[:, :, 1:, :] != mask_bool[:, :, :-1, :]
    left = mask_bool[:, :, :, 0]
    right = mask_bool[:, :, :, -1]
    top = mask_bool[:, :, 0, :]
    bottom = mask_bool[:, :, -1, :]
    perimeter = (
        horizontal.flatten(1).sum(dim=1)
        + vertical.flatten(1).sum(dim=1)
        + left.flatten(1).sum(dim=1)
        + right.flatten(1).sum(dim=1)
        + top.flatten(1).sum(dim=1)
        + bottom.flatten(1).sum(dim=1)
    ).float()

    compactness = (4.0 * torch.pi * area.clamp_min(1.0)) / perimeter.clamp_min(1.0).pow(2)
    return compactness.to(device=device, dtype=dtype).clamp(0.0, 1.0)


def _binary_erode_grid(mask_grid, radius=1):
    radius = int(radius)
    if radius <= 0:
        return (mask_grid > 0.5).to(dtype=mask_grid.dtype)
    binary = (mask_grid > 0.5).to(dtype=mask_grid.dtype)
    kernel = 2 * radius + 1
    inverted = 1.0 - binary
    dilated_background = F.max_pool2d(inverted, kernel_size=kernel, stride=1, padding=radius)
    return (1.0 - dilated_background).clamp(0.0, 1.0)


def _object_region_grids(object_mask, batch_size, grid_size, device, dtype, inner_erode=1):
    if object_mask is None:
        return None
    object_grid = _mask_to_grid(object_mask, batch_size, grid_size, device, dtype)
    inner_grid = _binary_erode_grid(object_grid, inner_erode)
    edge_grid = ((object_grid > 0.5) & (inner_grid <= 0.5)).to(dtype=dtype)
    outside_grid = (object_grid <= 0.5).to(dtype=dtype)
    return {
        "object": object_grid,
        "inner": inner_grid,
        "edge": edge_grid,
        "outside": outside_grid,
    }


def _object_region_factor(mask_grid, regions, edge_weight=0.5, outside_penalty=1.0):
    if regions is None:
        return None
    selected = (mask_grid > 0.5).to(dtype=mask_grid.dtype)
    selected_count = selected.flatten(1).sum(dim=1).clamp_min(1.0)
    inner_ratio = (selected * regions["inner"]).flatten(1).sum(dim=1) / selected_count
    edge_ratio = (selected * regions["edge"]).flatten(1).sum(dim=1) / selected_count
    outside_ratio = (selected * regions["outside"]).flatten(1).sum(dim=1) / selected_count
    object_score = (inner_ratio + float(edge_weight) * edge_ratio).clamp(0.0, 1.0)
    outside_score = (1.0 - float(outside_penalty) * outside_ratio).clamp(0.0, 1.0)
    return (object_score * outside_score).clamp(0.0, 1.0)


def _path_parts_from_any_platform(path_value):
    path_str = str(path_value)
    parsed = PureWindowsPath(path_str) if "\\" in path_str else PurePosixPath(path_str)
    return parsed.parent.name, parsed.stem


def _object_mask_path(mask_dir, image_path):
    identity, stem = _path_parts_from_any_platform(image_path)
    return Path(mask_dir) / identity / f"{stem}.png"


def _load_object_mask_batch(
    image_paths,
    mask_dir,
    image_size,
    device,
    dtype,
    missing_policy="ones",
):
    if not image_paths or not mask_dir:
        return None
    height, width = int(image_size[0]), int(image_size[1])
    masks = []
    policy = str(missing_policy or "ones").lower()
    for image_path in image_paths:
        mask_path = _object_mask_path(mask_dir, image_path)
        if not mask_path.exists():
            if policy in ("ones", "object_all", "ignore"):
                masks.append(torch.ones(1, height, width, dtype=dtype))
                continue
            if policy in ("zeros", "object_none"):
                masks.append(torch.zeros(1, height, width, dtype=dtype))
                continue
            raise FileNotFoundError(f"object mask not found for {image_path}: {mask_path}")
        mask_img = Image.open(mask_path).convert("L").resize((width, height), Image.NEAREST)
        mask_tensor = torch.as_tensor(list(mask_img.getdata()), dtype=dtype).view(1, height, width) / 255.0
        masks.append((mask_tensor > 0.5).to(dtype=dtype))
    return torch.stack(masks, dim=0).to(device=device, dtype=dtype)


def _apply_object_mask_to_normalized_image(images, object_mask, mean, std):
    if object_mask is None:
        return images
    device = images.device
    dtype = images.dtype
    mean_tensor = torch.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    mask = object_mask.to(device=device, dtype=dtype)
    if mask.shape[-2:] != images.shape[-2:]:
        mask = F.interpolate(mask, size=images.shape[-2:], mode="nearest")
    rgb = (images * std_tensor + mean_tensor).clamp(0.0, 1.0)
    rgb = rgb * (mask > 0.5).to(dtype=dtype)
    return (rgb - mean_tensor) / std_tensor


def _texture_region_rotation_weights(
    region_payload,
    mode="off",
    retention_threshold=0.75,
    connectivity_threshold=0.20,
    use_connectivity=True,
):
    mode = str(mode or "off").lower()
    if mode in ("off", "none", "false"):
        return None
    if region_payload is None:
        return None

    valid_masks = region_payload.get("valid_masks")
    selected_mask = region_payload.get("selected_mask")
    target_tokens = region_payload.get("target_tokens")

    if target_tokens is not None:
        batch_size = target_tokens.size(0)
        device = target_tokens.device
        dtype = target_tokens.dtype
        grid_size = region_payload.get("grid_size")
        if grid_size is None:
            num_tokens = target_tokens.size(1)
            side = int(num_tokens ** 0.5)
            if side * side != num_tokens:
                raise ValueError("grid_size is required for non-square token maps")
            grid_size = (side, side)
    elif valid_masks:
        first_mask = valid_masks[0]
        batch_size = first_mask.size(0)
        device = first_mask.device
        dtype = first_mask.dtype
        grid_size = region_payload.get("grid_size")
        if grid_size is None:
            num_tokens = first_mask.flatten(1).size(1)
            side = int(num_tokens ** 0.5)
            if side * side != num_tokens:
                raise ValueError("grid_size is required for non-square masks")
            grid_size = (side, side)
    else:
        return None

    selected_grid = _mask_to_grid(selected_mask, batch_size, grid_size, device, dtype)
    selected_flat = selected_grid.flatten(1)
    selected_count = selected_flat.sum(dim=1).clamp_min(1.0)

    if valid_masks is None:
        valid_masks = []
        for degree in region_payload.get("degrees", []):
            rotated_mask = TF.rotate(
                selected_grid,
                angle=float(degree),
                interpolation=InterpolationMode.NEAREST,
            )
            inverse_mask = TF.rotate(
                rotated_mask,
                angle=-float(degree),
                interpolation=InterpolationMode.NEAREST,
            )
            valid_masks.append(((selected_grid > 0.5) & (inverse_mask > 0.5)).flatten(1))

    if not valid_masks:
        return torch.ones(batch_size, device=device, dtype=dtype)

    branch_retentions = []
    branch_connectivity = []
    for valid_mask in valid_masks:
        valid_grid = _mask_to_grid(valid_mask, batch_size, grid_size, device, dtype)
        effective_grid = ((valid_grid > 0.5) & (selected_grid > 0.5)).to(dtype=dtype)
        effective_flat = effective_grid.flatten(1)
        branch_retentions.append(effective_flat.sum(dim=1) / selected_count)
        if use_connectivity:
            branch_connectivity.append(_largest_component_ratios(effective_grid))

    retention = torch.stack(branch_retentions, dim=0).mean(dim=0).clamp(0.0, 1.0)
    if use_connectivity:
        connectivity = torch.stack(branch_connectivity, dim=0).mean(dim=0).clamp(0.0, 1.0)
    else:
        connectivity = torch.ones_like(retention)

    if mode == "switch":
        keep = retention >= float(retention_threshold)
        if use_connectivity:
            keep = keep & (connectivity >= float(connectivity_threshold))
        return keep.to(dtype=dtype)
    if mode == "soft":
        return (retention * connectivity).clamp(0.0, 1.0)

    raise ValueError("HF_REGION_ROT_TEXTURE_MODE must be one of off, switch, or soft")


# 根据高频块掩码计算逐样本可靠性权重。
# 论文主线使用面积比例与最大连通域比例的组合；函数还保留多尺度、形状和目标区域等实验模式。
def _frequency_reliability_weights(
    mask,
    grid_size=(21, 21),
    score_mode="sqrt_area_x_connectivity",
    multiscale_grids=(7, 14, 21),
    multiscale_weights=(0.5, 0.3, 0.2),
    object_regions=None,
    object_edge_weight=0.5,
    object_outside_penalty=1.0,
):
    if mask is None:
        return None

    batch_size = mask.size(0)
    dtype = mask.dtype
    device = mask.device
    mask_grid = _mask_to_grid(mask, batch_size, grid_size, device, dtype)
    flat = mask_grid.flatten(1)
    selected_ratio = flat.mean(dim=1).clamp(0.0, 1.0)
    connectivity = _largest_component_ratios(mask_grid).clamp(0.0, 1.0)
    mode = str(score_mode or "sqrt_area_x_connectivity").lower()
    if mode in ("sqrt_area_x_connectivity", "sqrt_area_connectivity", "full"):
        reliability = selected_ratio.sqrt() * connectivity
    elif mode in ("area", "selected_ratio"):
        reliability = selected_ratio
    elif mode in ("connectivity", "connectedness"):
        reliability = connectivity
    elif mode in ("area_x_connectivity", "area_connectivity", "product"):
        reliability = selected_ratio * connectivity
    elif mode in ("multiscale_connectivity", "multiscale", "multi_scale_connectivity"):
        multi_connectivity = _multiscale_connectivity_weights(
            mask,
            grids=multiscale_grids,
            weights=multiscale_weights,
            base_grid_size=grid_size,
        )
        reliability = selected_ratio.sqrt() * multi_connectivity
    elif mode in ("area_x_multiscale_connectivity", "area_multiscale_connectivity"):
        multi_connectivity = _multiscale_connectivity_weights(
            mask,
            grids=multiscale_grids,
            weights=multiscale_weights,
            base_grid_size=grid_size,
        )
        reliability = selected_ratio * multi_connectivity
    elif mode in ("shape_reliability", "shape", "area_connectivity_shape"):
        shape = _shape_compactness_weights(mask, grid_size)
        reliability = selected_ratio.sqrt() * connectivity * shape
    elif mode in ("object_region_aware", "object_aware", "region_aware"):
        base = selected_ratio.sqrt() * connectivity
        region_factor = _object_region_factor(
            mask_grid,
            object_regions,
            edge_weight=object_edge_weight,
            outside_penalty=object_outside_penalty,
        )
        if region_factor is None:
            reliability = base
        else:
            reliability = base * region_factor.to(device=base.device, dtype=base.dtype)
    elif mode in ("object_outside_only", "outside_only", "outside_penalty_only"):
        base = selected_ratio.sqrt() * connectivity
        if object_regions is None:
            reliability = base
        else:
            selected = (mask_grid > 0.5).to(dtype=mask_grid.dtype)
            selected_count = selected.flatten(1).sum(dim=1).clamp_min(1.0)
            outside_ratio = (selected * object_regions["outside"]).flatten(1).sum(dim=1) / selected_count
            outside_score = (1.0 - float(object_outside_penalty) * outside_ratio).clamp(0.0, 1.0)
            reliability = base * outside_score.to(device=base.device, dtype=base.dtype)
    else:
        raise ValueError(
            "HF_RELIABILITY_SCORE_MODE must be one of "
            "sqrt_area_x_connectivity, area, connectivity, area_x_connectivity, "
            "multiscale_connectivity, shape_reliability, object_region_aware, "
            "or object_outside_only"
        )
    # Concentrated, connected high-frequency regions are treated as more reliable.
    return reliability.clamp(0.0, 1.0)


def _rgb_to_hsv_saturation_value(rgb):
    max_values = rgb.max(dim=1).values
    min_values = rgb.min(dim=1).values
    saturation = (max_values - min_values) / max_values.clamp_min(1e-6)
    return saturation, max_values


def _highlight_reliability_weights(
    images,
    grid_size=(21, 21),
    value_threshold=0.90,
    saturation_threshold=0.12,
):
    if images is None:
        return None
    if images.dim() != 4 or images.size(1) != 3:
        raise ValueError("images must have shape [B, 3, H, W]")

    saturation, value = _rgb_to_hsv_saturation_value(images.detach().float().clamp(0.0, 1.0))
    highlight = (value > float(value_threshold)) & (saturation < float(saturation_threshold))
    grid_h, grid_w = grid_size
    pooled = F.adaptive_avg_pool2d(highlight.float().unsqueeze(1), (int(grid_h), int(grid_w)))
    highlight_ratio = pooled.flatten(1).mean(dim=1)
    return (1.0 - highlight_ratio).clamp(0.0, 1.0)


def _pigment_topk_scores(pigment_map, grid_size=(21, 21), topk_ratio=0.10):
    if pigment_map is None:
        return None
    if pigment_map.dim() == 4:
        pigment_map = pigment_map.mean(dim=1)
    if pigment_map.dim() != 3:
        raise ValueError("pigment_map must have shape [B, H, W] or [B, C, H, W]")
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    pooled = F.adaptive_avg_pool2d(pigment_map.unsqueeze(1), (grid_h, grid_w)).flatten(1)
    ratio = max(0.0, min(1.0, float(topk_ratio)))
    if ratio <= 0.0:
        return pooled.mean(dim=1).clamp(0.0, 1.0)
    keep_count = max(1, min(pooled.size(1), int(pooled.size(1) * ratio + 0.999999)))
    return torch.topk(pooled, k=keep_count, dim=1).values.mean(dim=1).clamp(0.0, 1.0)


def _combine_pigment_hf_reliability(
    hf_reliability,
    pigment_scores,
    combine_mode="off",
    gamma=0.10,
):
    mode = str(combine_mode or "off").lower()
    if mode in ("off", "none", "false"):
        return hf_reliability
    if pigment_scores is None:
        return hf_reliability

    pigment = pigment_scores.detach().float().clamp(0.0, 1.0)
    if hf_reliability is None:
        return pigment
    base = hf_reliability.detach().float().clamp(0.0, 1.0)
    pigment = pigment.to(device=base.device, dtype=base.dtype)
    gamma = float(gamma)
    if mode in ("blind_spot", "blindspot", "hfa_blind_spot", "add_blind_spot"):
        return (base + gamma * pigment * (1.0 - base)).clamp(0.0, 1.0)
    if mode in ("add", "additive"):
        return (base + gamma * pigment).clamp(0.0, 1.0)
    if mode in ("replace", "pigment_only"):
        return pigment
    raise ValueError("HF_PIGMENT_RELIABILITY_MODE must be one of off, blind_spot, add, or replace")


def _mask_consistency_weights(mask, reference_mask, grid_size=(21, 21)):
    if mask is None or reference_mask is None:
        return None
    batch_size = mask.size(0)
    dtype = mask.dtype
    device = mask.device
    mask_grid = _mask_to_grid(mask, batch_size, grid_size, device, dtype)
    reference_grid = _mask_to_grid(reference_mask, batch_size, grid_size, device, dtype)
    mask_bool = mask_grid > 0.5
    reference_bool = reference_grid > 0.5
    intersection = (mask_bool & reference_bool).flatten(1).sum(dim=1).float()
    union = (mask_bool | reference_bool).flatten(1).sum(dim=1).float()
    return (intersection / union.clamp_min(1.0)).to(device=device, dtype=dtype).clamp(0.0, 1.0)


def _combine_persistence_hf_reliability(
    base_weights,
    persistence_weights,
    combine_mode="product",
    gamma=0.10,
):
    if base_weights is None:
        return None if persistence_weights is None else persistence_weights.clamp(0.0, 1.0)
    if persistence_weights is None:
        return base_weights.clamp(0.0, 1.0)

    mode = str(combine_mode or "product").lower()
    persistence = persistence_weights.to(device=base_weights.device, dtype=base_weights.dtype)
    if mode in ("product", "multiply", "persistence_product"):
        return (base_weights * persistence).clamp(0.0, 1.0)
    if mode in ("residual", "persistence_residual"):
        return (base_weights * (1.0 + float(gamma) * persistence)).clamp(0.0, 1.0)
    if mode in ("interpolate", "interpolation", "persistence_interpolate"):
        gamma = float(gamma)
        return ((1.0 - gamma) * base_weights + gamma * persistence).clamp(0.0, 1.0)
    raise ValueError("HF_RELIABILITY_PERSISTENCE_MODE must be one of off, product, residual, or interpolate")


def _persistence_augmented_image(
    rgb_img,
    mean_tensor,
    std_tensor,
    aug_mode="noise",
    noise_std=0.03,
    crop_scale=0.90,
):
    mode = str(aug_mode or "noise").lower()
    aug_rgb = rgb_img
    if mode in ("noise", "color_noise"):
        aug_rgb = (rgb_img + float(noise_std) * torch.randn_like(rgb_img)).clamp(0.0, 1.0)
    elif mode in ("flip", "hflip", "horizontal_flip"):
        aug_rgb = torch.flip(rgb_img, dims=(-1,))
    elif mode in ("center_crop", "crop"):
        scale = max(0.50, min(1.0, float(crop_scale)))
        height, width = rgb_img.shape[-2:]
        crop_h = max(1, int(height * scale))
        crop_w = max(1, int(width * scale))
        top = max(0, (height - crop_h) // 2)
        left = max(0, (width - crop_w) // 2)
        cropped = rgb_img[:, :, top : top + crop_h, left : left + crop_w]
        aug_rgb = F.interpolate(cropped, size=(height, width), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    elif mode in ("noise_flip", "flip_noise"):
        flipped = torch.flip(rgb_img, dims=(-1,))
        aug_rgb = (flipped + float(noise_std) * torch.randn_like(flipped)).clamp(0.0, 1.0)
    else:
        raise ValueError("HF_RELIABILITY_PERSISTENCE_AUG must be one of noise, flip, center_crop, or noise_flip")
    return (aug_rgb - mean_tensor) / std_tensor


def _identity_reliability_weights(feat, target, fallback=0.25):
    if feat is None or target is None:
        return None
    features = F.normalize(_primary_feature(feat).detach().float(), dim=1)
    labels = target.detach().view(-1)
    if features.size(0) != labels.numel():
        raise ValueError("feature batch size must match target batch size")

    sim = torch.matmul(features, features.t())
    same = labels.view(-1, 1).eq(labels.view(1, -1))
    eye = torch.eye(labels.numel(), device=labels.device, dtype=torch.bool)
    pos_mask = same & ~eye
    neg_mask = ~same
    fallback = float(fallback)
    weights = features.new_full((features.size(0),), fallback)
    for idx in range(features.size(0)):
        if not pos_mask[idx].any() or not neg_mask[idx].any():
            continue
        pos_sim = sim[idx][pos_mask[idx]].mean()
        neg_sim = sim[idx][neg_mask[idx]].max()
        weights[idx] = torch.sigmoid(5.0 * (pos_sim - neg_sim))
    return weights.clamp(0.0, 1.0)


def _combine_identity_hf_reliability(
    base_weights,
    highlight_weights=None,
    consistency_weights=None,
    identity_weights=None,
    combine_mode="product",
    identity_gamma=0.10,
    consistency_gamma=0.10,
    highlight_eta=0.10,
):
    mode = str(combine_mode or "product").lower()
    combined = base_weights
    if mode in ("product", "multiply", "hard"):
        for weights in (highlight_weights, consistency_weights, identity_weights):
            if weights is None:
                continue
            if combined is None:
                combined = weights
            else:
                combined = combined * weights.to(device=combined.device, dtype=combined.dtype)
        if combined is None:
            return None
        return combined.clamp(0.0, 1.0)

    if combined is None:
        for weights in (identity_weights, consistency_weights, highlight_weights):
            if weights is not None:
                combined = weights
                break
    if combined is None:
        return None

    if mode in ("residual", "residual_identity", "residual_consistency", "residual_identity_consistency"):
        correction = combined.new_zeros(combined.shape)
        if identity_weights is not None:
            correction = correction + float(identity_gamma) * identity_weights.to(
                device=combined.device,
                dtype=combined.dtype,
            )
        if consistency_weights is not None:
            correction = correction + float(consistency_gamma) * consistency_weights.to(
                device=combined.device,
                dtype=combined.dtype,
            )
        return (combined * (1.0 + correction)).clamp(0.0, 1.0)

    if mode in ("interpolate", "interpolation", "interpolate_identity", "interp_identity"):
        if identity_weights is None:
            return combined.clamp(0.0, 1.0)
        gamma = float(identity_gamma)
        target = identity_weights.to(device=combined.device, dtype=combined.dtype)
        return ((1.0 - gamma) * combined + gamma * target).clamp(0.0, 1.0)

    if mode in ("interpolate_consistency", "interp_consistency"):
        if consistency_weights is None:
            return combined.clamp(0.0, 1.0)
        gamma = float(consistency_gamma)
        target = consistency_weights.to(device=combined.device, dtype=combined.dtype)
        return ((1.0 - gamma) * combined + gamma * target).clamp(0.0, 1.0)

    if mode in ("highlight_penalty", "weak_highlight", "highlight_weak"):
        if highlight_weights is None:
            return combined.clamp(0.0, 1.0)
        highlight_ratio = 1.0 - highlight_weights.to(device=combined.device, dtype=combined.dtype)
        return (combined * (1.0 - float(highlight_eta) * highlight_ratio)).clamp(0.0, 1.0)

    raise ValueError(
        "HF_IDENTITY_RELIABILITY_COMBINE must be one of product, residual, "
        "interpolate_identity, interpolate_consistency, or highlight_penalty"
    )


def _combine_sample_weight_terms(*weights):
    combined = None
    for weights in weights:
        if weights is None:
            continue
        if combined is None:
            combined = weights
        else:
            combined = combined * weights.to(device=combined.device, dtype=combined.dtype)
    return combined


def _identity_hf_mode_terms(mode):
    mode = str(mode or "off").lower()
    if mode in ("off", "none", "false"):
        return False, False, False
    if mode in ("highlight", "anti_highlight", "a"):
        return True, False, False
    if mode in ("consistency", "highlight_consistency", "b"):
        return True, True, False
    if mode in ("identity", "identity_lite", "full", "c"):
        return True, True, True
    if mode in ("identity_only", "id_only"):
        return False, False, True
    if mode in ("consistency_only", "cons_only"):
        return False, True, False
    if mode in ("highlight_only",):
        return True, False, False
    if mode in ("identity_consistency", "id_cons"):
        return False, True, True
    raise ValueError("HF_IDENTITY_RELIABILITY_MODE must be one of off, highlight, consistency, or identity")


def _reliability_loss_scale(reliability_weights, min_scale=0.25):
    if reliability_weights is None:
        return None
    scale = reliability_weights.detach().float().mean().clamp(0.0, 1.0)
    min_scale = float(min_scale)
    return min_scale + (1.0 - min_scale) * scale


# 将逐样本可靠性分数转换为高频辅助损失的批次缩放系数。
# 可通过配置选择直接缩放、阈值门控或最小缩放保护，避免低可靠高频响应主导训练。
def _reliability_loss_scale_from_cfg(cfg, reliability_weights):
    if not bool(getattr(cfg.MODEL, "HF_RELIABILITY_WEIGHTING", False)):
        return None

    if reliability_weights is None:
        return None

    mode = str(getattr(cfg.MODEL, "HF_RELIABILITY_GATE_MODE", "off") or "off").lower()
    threshold = float(getattr(cfg.MODEL, "HF_RELIABILITY_GATE_THRESHOLD", 0.30))
    mean_reliability = reliability_weights.detach().float().mean().clamp(0.0, 1.0)

    if mode in ("off", "none", "false"):
        pass
    elif mode == "batch_threshold":
        if mean_reliability < threshold:
            return reliability_weights.new_tensor(1.0)
    elif mode == "batch_quantile_threshold":
        quantile = float(getattr(cfg.MODEL, "HF_RELIABILITY_GATE_QUANTILE", 0.10))
        quantile = max(0.0, min(1.0, quantile))
        reliability_quantile = torch.quantile(reliability_weights.detach().float(), quantile)
        if reliability_quantile < threshold:
            return reliability_weights.new_tensor(1.0)
    else:
        raise ValueError("HF_RELIABILITY_GATE_MODE must be one of off, batch_threshold, or batch_quantile_threshold")

    return _reliability_loss_scale(
        reliability_weights,
        getattr(cfg.MODEL, "HF_RELIABILITY_MIN_SCALE", 0.25),
    )


def _primary_score(score):
    if isinstance(score, (list, tuple)):
        return score[0]
    return score


def _hard_sample_region_rotation_weights(score, target, mode="off"):
    mode = str(mode or "off").lower()
    if mode in ("off", "none", "false"):
        return None

    logits = _primary_score(score)
    per_sample = F.cross_entropy(logits, target, reduction="none")
    if mode == "ce_above_mean":
        return (per_sample > per_sample.mean()).to(dtype=logits.dtype)
    if mode == "ce_soft":
        centered = per_sample - per_sample.mean()
        denom = per_sample.std(unbiased=False).clamp_min(1e-6)
        return torch.sigmoid(centered / denom).to(dtype=logits.dtype)

    raise ValueError("HF_REGION_ROT_HARD_SAMPLE_MODE must be one of off, ce_above_mean, or ce_soft")


def _difficulty_weights_from_main_score(score, target, mode="ce_minmax"):
    mode = str(mode or "ce_minmax").lower()
    if mode in ("off", "none", "false"):
        return None

    logits = _primary_score(score)
    per_sample = F.cross_entropy(logits, target, reduction="none").detach()
    if mode == "ce_above_mean":
        return (per_sample > per_sample.mean()).to(dtype=logits.dtype)
    if mode == "ce_soft":
        centered = per_sample - per_sample.mean()
        denom = per_sample.std(unbiased=False).clamp_min(1e-6)
        return torch.sigmoid(centered / denom).to(dtype=logits.dtype).detach()
    if mode == "ce_minmax":
        min_loss = per_sample.min()
        max_loss = per_sample.max()
        weights = (per_sample - min_loss) / (max_loss - min_loss).clamp_min(1e-6)
        return weights.to(dtype=logits.dtype).detach()

    raise ValueError("HF_DIFFICULTY_MODE must be one of off, ce_above_mean, ce_soft, or ce_minmax")


def _easy_sample_weights_from_main_score(score, target, mode="ce_below_mean"):
    mode = str(mode or "ce_below_mean").lower()
    if mode in ("off", "none", "false"):
        return None

    logits = _primary_score(score)
    per_sample = F.cross_entropy(logits, target, reduction="none").detach()
    if mode == "ce_below_mean":
        return (per_sample <= per_sample.mean()).to(dtype=logits.dtype)
    if mode == "ce_inverse_minmax":
        min_loss = per_sample.min()
        max_loss = per_sample.max()
        difficulty = (per_sample - min_loss) / (max_loss - min_loss).clamp_min(1e-6)
        return (1.0 - difficulty).to(dtype=logits.dtype).detach()

    raise ValueError("EASY_PROTECT_MODE must be one of off, ce_below_mean, or ce_inverse_minmax")


def _easy_teacher_distillation_loss(student_feat, teacher_feat, sample_weights=None, detach_teacher=True):
    student = F.normalize(_primary_feature(student_feat), dim=1)
    teacher = F.normalize(_primary_feature(teacher_feat), dim=1)
    if student.shape != teacher.shape:
        raise ValueError("student and teacher features must have the same shape for easy protection distillation")
    if detach_teacher:
        teacher = teacher.detach()

    per_sample = F.smooth_l1_loss(student, teacher, reduction="none").mean(dim=1)
    if sample_weights is not None:
        weights = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype).view(-1)
        if weights.numel() != per_sample.numel():
            raise ValueError("sample_weights batch size must match easy protection distillation batch size")
        return (per_sample * weights.detach()).mean()
    return per_sample.mean()


def _combine_sample_weights(*weights):
    combined = None
    for weight in weights:
        if weight is None:
            continue
        if combined is None:
            combined = weight
        else:
            combined = combined * weight.to(device=combined.device, dtype=combined.dtype)
    return combined


def _region_rotation_weight_for_epoch(base_weight, epoch, mode="constant", start_epoch=1, end_epoch=1):
    weight = float(base_weight)
    if weight <= 0.0:
        return 0.0

    mode = str(mode or "constant").lower()
    start_epoch = int(start_epoch)
    end_epoch = int(end_epoch)

    if mode == "constant":
        return weight
    if mode == "step":
        return weight if int(epoch) >= start_epoch else 0.0
    if mode == "linear":
        if int(epoch) < start_epoch:
            return 0.0
        if end_epoch <= start_epoch:
            return weight
        progress = (int(epoch) - start_epoch + 1) / float(end_epoch - start_epoch + 1)
        return weight * max(0.0, min(1.0, progress))

    raise ValueError("HF_REGION_ROT_WARMUP_MODE must be one of constant, step, or linear")


def _hf_component_weight(cfg, name, fallback):
    value = float(getattr(cfg.MODEL, name, fallback))
    if value < 0:
        return float(fallback)
    return value


def _weighted_mean_scalar(loss, sample_weights=None):
    if sample_weights is None:
        return loss
    weights = sample_weights.to(device=loss.device, dtype=loss.dtype).view(-1)
    return loss * weights.mean().detach()


def _weighted_cross_entropy(score, target, sample_weights=None):
    logits = _primary_score(score)
    per_sample = F.cross_entropy(logits, target, reduction="none")
    if sample_weights is None:
        return per_sample.mean()
    weights = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype).view(-1)
    if weights.numel() != per_sample.numel():
        raise ValueError("sample_weights batch size must match high-frequency ID loss batch size")
    return (per_sample * weights.detach()).mean()


def _weighted_high_frequency_id_loss(score, target, cfg, sample_weights=None):
    if sample_weights is None or getattr(cfg.MODEL, "IF_LABELSMOOTH", "on") == "on":
        if isinstance(score, list):
            if len(score) > 1:
                branch_loss = sum(_weighted_high_frequency_id_loss(s, target, cfg) for s in score[1:]) / len(score[1:])
                return 0.5 * branch_loss + 0.5 * _weighted_high_frequency_id_loss(score[0], target, cfg)
            return _weighted_high_frequency_id_loss(score[0], target, cfg)
        return F.cross_entropy(score, target)

    if isinstance(score, list):
        if len(score) > 1:
            branch_loss = sum(_weighted_cross_entropy(s, target, sample_weights) for s in score[1:]) / len(score[1:])
            return 0.5 * branch_loss + 0.5 * _weighted_cross_entropy(score[0], target, sample_weights)
        return _weighted_cross_entropy(score[0], target, sample_weights)
    return _weighted_cross_entropy(score, target, sample_weights)


# 计算高频分支的身份分类与度量学习辅助损失，并应用样本权重和可靠性缩放。
# 该函数只负责高频监督项；与主分支的一致性损失在 do_train 中单独计算和加权。
def _high_frequency_auxiliary_loss(
    loss_fn,
    score,
    feat,
    target,
    target_cam,
    cfg,
    reliability_weights=None,
    sample_weights=None,
):
    if not hasattr(loss_fn, "components"):
        loss = float(cfg.MODEL.HF_ID_WEIGHT) * loss_fn(score, feat, target, target_cam)
        scale = _reliability_loss_scale_from_cfg(cfg, reliability_weights)
        if scale is not None:
            loss = loss * scale.to(device=loss.device, dtype=loss.dtype)
        loss = _weighted_mean_scalar(loss, sample_weights)
        return loss

    components = loss_fn.components(score, feat, target, target_cam)
    id_weight = float(cfg.MODEL.HF_ID_WEIGHT)
    triplet_weight = _hf_component_weight(cfg, "HF_TRIPLET_WEIGHT", id_weight)
    extra_weight = _hf_component_weight(cfg, "HF_EXTRA_WEIGHT", id_weight)
    extra_loss = components.get("extra", components["id"].new_tensor(0.0))
    id_loss = components["id"]
    triplet_loss = components["triplet"]
    if sample_weights is not None:
        id_loss = _weighted_high_frequency_id_loss(score, target, cfg, sample_weights)
        triplet_loss = _weighted_mean_scalar(triplet_loss, sample_weights)
        extra_loss = _weighted_mean_scalar(extra_loss, sample_weights)

    loss = (
        id_weight * id_loss
        + triplet_weight * triplet_loss
        + extra_weight * extra_loss
    )
    scale = _reliability_loss_scale_from_cfg(cfg, reliability_weights)
    if scale is not None:
        loss = loss * scale.to(device=loss.device, dtype=loss.dtype)
    return loss


def _last_cls_attention(model):
    model_ref = model.module if hasattr(model, "module") else model
    base = getattr(model_ref, "base", None)
    blocks = getattr(base, "blocks", None)
    if not blocks:
        return None

    block_index = -2 if getattr(base, "local_feature", False) and len(blocks) > 1 else -1
    attention = getattr(blocks[block_index].attn, "last_attn", None)
    if attention is None:
        return None
    return attention.mean(dim=1)[:, 0, 1:].detach()


def _last_region_rotation(model, selected_mask=None):
    model_ref = model.module if hasattr(model, "module") else model
    payload = getattr(model_ref, "last_region_rotation", None)
    if payload is None:
        return None
    payload = dict(payload)
    payload["selected_mask"] = selected_mask
    return payload

# HFA-RW 的完整训练循环。
# 每个批次先用原图完成主分支前向，再构造高频图像并复用同一个 model 完成辅助前向，
# 随后组合主损失、高频辅助损失和一致性损失，执行反向传播、验证与模型保存。
def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    easy_protect_weight = float(getattr(cfg.MODEL, "EASY_PROTECT_DISTILL_WEIGHT", 0.0))
    easy_protect_teacher_path = str(getattr(cfg.MODEL, "EASY_PROTECT_TEACHER_PATH", "") or "")
    teacher_model = None
    if easy_protect_weight > 0.0:
        if not easy_protect_teacher_path:
            raise ValueError("EASY_PROTECT_TEACHER_PATH is required when EASY_PROTECT_DISTILL_WEIGHT > 0")
        model_ref = model.module if hasattr(model, "module") else model
        teacher_model = copy.deepcopy(model_ref)
        teacher_model.load_param(easy_protect_teacher_path)
        teacher_model.to(local_rank)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad_(False)
        logger.info(
            "easy protection distillation enabled: weight={} teacher={} mode={}".format(
                easy_protect_weight,
                easy_protect_teacher_path,
                getattr(cfg.MODEL, "EASY_PROTECT_MODE", "ce_below_mean"),
            )
        )

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    # train
    for epoch in range(cfg.SOLVER.START_EPOCH, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()
        for n_iter, batch in enumerate(train_loader):
            if len(batch) == 5:
                img, vid, target_cam, target_view, img_paths = batch
            else:
                img, vid, target_cam, target_view = batch
                img_paths = None
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            target_cam = target_cam.to(device)
            target_view = target_view.to(device)
            with amp.autocast(enabled=True):
                score, feat = model(img, target, cam_label=target_cam, view_label=target_view)
                loss = loss_fn(score, feat, target, target_cam)
                if teacher_model is not None:
                    with torch.no_grad():
                        teacher_feat = teacher_model(img, cam_label=target_cam, view_label=target_view)
                    easy_weights = _easy_sample_weights_from_main_score(
                        score,
                        target,
                        mode=getattr(cfg.MODEL, "EASY_PROTECT_MODE", "ce_below_mean"),
                    )
                    protect_loss = _easy_teacher_distillation_loss(
                        feat,
                        teacher_feat,
                        sample_weights=easy_weights,
                    )
                    loss = loss + easy_protect_weight * protect_loss
                if cfg.MODEL.HF_BRANCH:
                    region_rot_weight = _region_rotation_weight_for_epoch(
                        getattr(cfg.MODEL, "HF_REGION_ROT_CONSISTENCY_WEIGHT", 0.0),
                        epoch,
                        getattr(cfg.MODEL, "HF_REGION_ROT_WARMUP_MODE", "constant"),
                        getattr(cfg.MODEL, "HF_REGION_ROT_WARMUP_START_EPOCH", 1),
                        getattr(cfg.MODEL, "HF_REGION_ROT_WARMUP_END_EPOCH", 1),
                    )
                    valid_mask_region_rot = bool(getattr(cfg.MODEL, "HF_REGION_ROT_VALID_MASK", False))
                    adaptive_region_rot = bool(getattr(cfg.MODEL, "HF_REGION_ROT_ADAPTIVE", False))
                    texture_region_rot_mode = str(
                        getattr(cfg.MODEL, "HF_REGION_ROT_TEXTURE_MODE", "off") or "off"
                    ).lower()
                    texture_region_rot = texture_region_rot_mode not in ("off", "none", "false")
                    hf_reliability_weighting = bool(getattr(cfg.MODEL, "HF_RELIABILITY_WEIGHTING", False))
                    object_mask_mode = str(getattr(cfg.MODEL, "HF_OBJECT_MASK_MODE", "off") or "off").lower()
                    use_object_mask = object_mask_mode not in ("off", "none", "false")
                    hf_persistence_mode = str(
                        getattr(cfg.MODEL, "HF_RELIABILITY_PERSISTENCE_MODE", "off") or "off"
                    ).lower()
                    use_hf_persistence = hf_persistence_mode not in ("off", "none", "false")
                    pigment_reliability_mode = str(
                        getattr(cfg.MODEL, "HF_PIGMENT_RELIABILITY_MODE", "off") or "off"
                    ).lower()
                    use_pigment_reliability = pigment_reliability_mode not in ("off", "none", "false")
                    pigment_map_mode = str(getattr(cfg.MODEL, "HF_PIGMENT_MAP_MODE", "residual") or "residual").lower()
                    pigment_needs_object_mask = (
                        (
                            "clean" in pigment_map_mode
                            or "sam_mask" in pigment_map_mode
                            or "object_mask" in pigment_map_mode
                            or int(getattr(cfg.MODEL, "HF_PIGMENT_CLEAN_INNER_ERODE", 0)) > 0
                            or bool(getattr(cfg.MODEL, "HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS", False))
                        )
                        and bool(getattr(cfg.MODEL, "HF_OBJECT_MASK_DIR", ""))
                    )
                    identity_hf_mode = getattr(cfg.MODEL, "HF_IDENTITY_RELIABILITY_MODE", "off")
                    use_hf_highlight, use_hf_consistency, use_hf_identity = _identity_hf_mode_terms(identity_hf_mode)
                    hard_sample_region_rot_mode = str(
                        getattr(cfg.MODEL, "HF_REGION_ROT_HARD_SAMPLE_MODE", "off") or "off"
                    ).lower()
                    hard_sample_region_rot = hard_sample_region_rot_mode not in ("off", "none", "false")
                    difficulty_weighting = bool(getattr(cfg.MODEL, "HF_DIFFICULTY_WEIGHTING", False))
                    difficulty_weights = (
                        _difficulty_weights_from_main_score(
                            score,
                            target,
                            mode=getattr(cfg.MODEL, "HF_DIFFICULTY_MODE", "ce_minmax"),
                        )
                        if difficulty_weighting
                        else None
                    )
                    attention_map = (
                        _last_cls_attention(model)
                        if cfg.MODEL.HF_ATTENTION_MASK_BRANCH or (region_rot_weight > 0.0 and adaptive_region_rot)
                        else None
                    )
                    object_mask = None
                    object_regions = None
                    if use_object_mask or pigment_needs_object_mask:
                        object_mask = _load_object_mask_batch(
                            img_paths,
                            getattr(cfg.MODEL, "HF_OBJECT_MASK_DIR", ""),
                            img.shape[-2:],
                            img.device,
                            img.dtype,
                            getattr(cfg.MODEL, "HF_OBJECT_MASK_MISSING_POLICY", "ones"),
                        )
                    high_result = build_high_frequency_batch(
                        img.float(),
                        cfg.INPUT.PIXEL_MEAN,
                        cfg.INPUT.PIXEL_STD,
                        cfg.MODEL.HF_FILTER_D,
                        mask_ratio=cfg.MODEL.HF_MASK_RATIO if cfg.MODEL.HF_MASK_BRANCH else None,
                        mask_grid=cfg.MODEL.HF_MASK_GRID if cfg.MODEL.HF_MASK_BRANCH else None,
                        attention_map=attention_map,
                        attention_keep_ratio=cfg.MODEL.HF_ATTENTION_KEEP_RATIO,
                        mask_strategy=cfg.MODEL.HF_MASK_STRATEGY,
                        attention_gamma=cfg.MODEL.HF_ATTENTION_GAMMA,
                        aux_map_mode=getattr(cfg.MODEL, "HF_AUX_MAP_MODE", "high_frequency"),
                        pigment_blur_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLUR_KERNEL", 31),
                        pigment_dark_weight=getattr(cfg.MODEL, "HF_PIGMENT_DARK_WEIGHT", 0.70),
                        pigment_light_weight=getattr(cfg.MODEL, "HF_PIGMENT_LIGHT_WEIGHT", 0.00),
                        pigment_color_weight=getattr(cfg.MODEL, "HF_PIGMENT_COLOR_WEIGHT", 0.30),
                        pigment_mix_weight=getattr(cfg.MODEL, "HF_PIGMENT_MIX_WEIGHT", 0.30),
                        pigment_map_mode=getattr(cfg.MODEL, "HF_PIGMENT_MAP_MODE", "residual"),
                        pigment_blackhat_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLACKHAT_KERNEL", 15),
                        object_mask=object_mask if pigment_needs_object_mask else None,
                        pigment_clean_inner_erode=getattr(cfg.MODEL, "HF_PIGMENT_CLEAN_INNER_ERODE", 0),
                        pigment_clean_highlight_suppress=getattr(
                            cfg.MODEL,
                            "HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS",
                            False,
                        ),
                        pigment_highlight_value_threshold=getattr(
                            cfg.MODEL,
                            "HF_PIGMENT_HIGHLIGHT_VALUE_THRESHOLD",
                            0.92,
                        ),
                        pigment_highlight_saturation_threshold=getattr(
                            cfg.MODEL,
                            "HF_PIGMENT_HIGHLIGHT_SATURATION_THRESHOLD",
                            0.30,
                        ),
                        return_mask=hf_reliability_weighting
                        or use_object_mask
                        or use_hf_persistence
                        or use_hf_highlight
                        or use_hf_consistency
                        or use_hf_identity
                        or use_pigment_reliability
                        or (
                            region_rot_weight > 0.0
                            and (
                                valid_mask_region_rot
                                or adaptive_region_rot
                                or texture_region_rot
                                or hard_sample_region_rot
                            )
                        ),
                        return_energy=(region_rot_weight > 0.0 and adaptive_region_rot) or use_pigment_reliability,
                    )
                    high_energy = None
                    if isinstance(high_result, tuple) and len(high_result) == 3:
                        high_img, high_mask, high_energy = high_result
                    elif isinstance(high_result, tuple):
                        high_img, high_mask = high_result
                    else:
                        high_img = high_result
                        high_mask = None
                    original_high_mask = high_mask
                    if use_object_mask:
                        object_regions = _object_region_grids(
                            object_mask,
                            img.size(0),
                            cfg.MODEL.HF_MASK_GRID,
                            img.device,
                            img.dtype,
                            getattr(cfg.MODEL, "HF_OBJECT_INNER_ERODE", 1),
                        )
                        high_img = _apply_object_mask_to_normalized_image(
                            high_img,
                            object_mask,
                            cfg.INPUT.PIXEL_MEAN,
                            cfg.INPUT.PIXEL_STD,
                        )
                        if high_mask is not None and object_regions is not None:
                            object_pixel_mask = F.interpolate(
                                object_regions["object"],
                                size=high_mask.shape[-2:],
                                mode="nearest",
                            )
                            high_mask = (high_mask * object_pixel_mask).detach()
                    high_score, high_feat = model(high_img, target, cam_label=target_cam, view_label=target_view)
                    hf_reliability_weights = (
                        _frequency_reliability_weights(
                            original_high_mask if object_mask_mode in ("region_aware", "object_region_aware") else high_mask,
                            cfg.MODEL.HF_MASK_GRID,
                            getattr(cfg.MODEL, "HF_RELIABILITY_SCORE_MODE", "sqrt_area_x_connectivity"),
                            getattr(cfg.MODEL, "HF_RELIABILITY_MULTISCALE_GRIDS", (7, 14, 21)),
                            getattr(cfg.MODEL, "HF_RELIABILITY_MULTISCALE_WEIGHTS", (0.5, 0.3, 0.2)),
                            object_regions=object_regions,
                            object_edge_weight=getattr(cfg.MODEL, "HF_OBJECT_EDGE_WEIGHT", 0.5),
                            object_outside_penalty=getattr(cfg.MODEL, "HF_OBJECT_OUTSIDE_PENALTY", 1.0),
                        )
                        if hf_reliability_weighting
                        or object_mask_mode in ("region_aware", "object_region_aware")
                        or use_hf_persistence
                        or use_hf_highlight
                        or use_hf_consistency
                        or use_hf_identity
                        else None
                    )
                    if use_hf_persistence:
                        mean_tensor = torch.tensor(
                            cfg.INPUT.PIXEL_MEAN,
                            device=img.device,
                            dtype=img.dtype,
                        ).view(1, 3, 1, 1)
                        std_tensor = torch.tensor(
                            cfg.INPUT.PIXEL_STD,
                            device=img.device,
                            dtype=img.dtype,
                        ).view(1, 3, 1, 1)
                        rgb_img = (img * std_tensor + mean_tensor).clamp(0.0, 1.0)
                        persistence_aug_img = _persistence_augmented_image(
                            rgb_img,
                            mean_tensor,
                            std_tensor,
                            aug_mode=getattr(cfg.MODEL, "HF_RELIABILITY_PERSISTENCE_AUG", "noise"),
                            noise_std=getattr(cfg.MODEL, "HF_RELIABILITY_PERSISTENCE_NOISE_STD", 0.03),
                            crop_scale=getattr(cfg.MODEL, "HF_RELIABILITY_PERSISTENCE_CROP_SCALE", 0.90),
                        )
                        persistence_result = build_high_frequency_batch(
                            persistence_aug_img.float(),
                            cfg.INPUT.PIXEL_MEAN,
                            cfg.INPUT.PIXEL_STD,
                            cfg.MODEL.HF_FILTER_D,
                            mask_ratio=cfg.MODEL.HF_MASK_RATIO if cfg.MODEL.HF_MASK_BRANCH else None,
                            mask_grid=cfg.MODEL.HF_MASK_GRID if cfg.MODEL.HF_MASK_BRANCH else None,
                            attention_map=attention_map,
                            attention_keep_ratio=cfg.MODEL.HF_ATTENTION_KEEP_RATIO,
                            mask_strategy=cfg.MODEL.HF_MASK_STRATEGY,
                            attention_gamma=cfg.MODEL.HF_ATTENTION_GAMMA,
                            aux_map_mode=getattr(cfg.MODEL, "HF_AUX_MAP_MODE", "high_frequency"),
                            pigment_blur_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLUR_KERNEL", 31),
                            pigment_dark_weight=getattr(cfg.MODEL, "HF_PIGMENT_DARK_WEIGHT", 0.70),
                            pigment_light_weight=getattr(cfg.MODEL, "HF_PIGMENT_LIGHT_WEIGHT", 0.00),
                            pigment_color_weight=getattr(cfg.MODEL, "HF_PIGMENT_COLOR_WEIGHT", 0.30),
                            pigment_mix_weight=getattr(cfg.MODEL, "HF_PIGMENT_MIX_WEIGHT", 0.30),
                            return_mask=True,
                        )
                        persistence_mask = persistence_result[1] if isinstance(persistence_result, tuple) else None
                        persistence_weights = _mask_consistency_weights(
                            high_mask,
                            persistence_mask,
                            cfg.MODEL.HF_MASK_GRID,
                        )
                        hf_reliability_weights = _combine_persistence_hf_reliability(
                            hf_reliability_weights,
                            persistence_weights,
                            combine_mode=hf_persistence_mode,
                            gamma=getattr(cfg.MODEL, "HF_RELIABILITY_PERSISTENCE_GAMMA", 0.10),
                        )
                    if use_hf_highlight or use_hf_consistency or use_hf_identity:
                        mean_tensor = torch.tensor(
                            cfg.INPUT.PIXEL_MEAN,
                            device=img.device,
                            dtype=img.dtype,
                        ).view(1, 3, 1, 1)
                        std_tensor = torch.tensor(
                            cfg.INPUT.PIXEL_STD,
                            device=img.device,
                            dtype=img.dtype,
                        ).view(1, 3, 1, 1)
                        rgb_img = (img * std_tensor + mean_tensor).clamp(0.0, 1.0)
                        highlight_weights = (
                            _highlight_reliability_weights(
                                rgb_img,
                                cfg.MODEL.HF_MASK_GRID,
                                getattr(cfg.MODEL, "HF_HIGHLIGHT_VALUE_THRESHOLD", 0.90),
                                getattr(cfg.MODEL, "HF_HIGHLIGHT_SATURATION_THRESHOLD", 0.12),
                            )
                            if use_hf_highlight
                            else None
                        )
                        consistency_weights = None
                        if use_hf_consistency:
                            noise_std = float(getattr(cfg.MODEL, "HF_CONSISTENCY_AUG_NOISE_STD", 0.03))
                            aug_rgb = (rgb_img + noise_std * torch.randn_like(rgb_img)).clamp(0.0, 1.0)
                            aug_img = (aug_rgb - mean_tensor) / std_tensor
                            aug_result = build_high_frequency_batch(
                                aug_img.float(),
                                cfg.INPUT.PIXEL_MEAN,
                                cfg.INPUT.PIXEL_STD,
                                cfg.MODEL.HF_FILTER_D,
                                mask_ratio=cfg.MODEL.HF_MASK_RATIO if cfg.MODEL.HF_MASK_BRANCH else None,
                                mask_grid=cfg.MODEL.HF_MASK_GRID if cfg.MODEL.HF_MASK_BRANCH else None,
                                attention_map=attention_map,
                                attention_keep_ratio=cfg.MODEL.HF_ATTENTION_KEEP_RATIO,
                                mask_strategy=cfg.MODEL.HF_MASK_STRATEGY,
                                attention_gamma=cfg.MODEL.HF_ATTENTION_GAMMA,
                                aux_map_mode=getattr(cfg.MODEL, "HF_AUX_MAP_MODE", "high_frequency"),
                                pigment_blur_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLUR_KERNEL", 31),
                                pigment_dark_weight=getattr(cfg.MODEL, "HF_PIGMENT_DARK_WEIGHT", 0.70),
                                pigment_light_weight=getattr(cfg.MODEL, "HF_PIGMENT_LIGHT_WEIGHT", 0.00),
                                pigment_color_weight=getattr(cfg.MODEL, "HF_PIGMENT_COLOR_WEIGHT", 0.30),
                                pigment_mix_weight=getattr(cfg.MODEL, "HF_PIGMENT_MIX_WEIGHT", 0.30),
                                return_mask=True,
                            )
                            aug_mask = aug_result[1] if isinstance(aug_result, tuple) else None
                            consistency_weights = _mask_consistency_weights(
                                high_mask,
                                aug_mask,
                                cfg.MODEL.HF_MASK_GRID,
                            )
                        identity_weights = (
                            _identity_reliability_weights(
                                high_feat,
                                target,
                                getattr(cfg.MODEL, "HF_IDENTITY_RELIABILITY_FALLBACK", 0.25),
                            )
                            if use_hf_identity
                            else None
                        )
                        hf_reliability_weights = _combine_identity_hf_reliability(
                            hf_reliability_weights,
                            highlight_weights=highlight_weights,
                            consistency_weights=consistency_weights,
                            identity_weights=identity_weights,
                            combine_mode=getattr(cfg.MODEL, "HF_IDENTITY_RELIABILITY_COMBINE", "product"),
                            identity_gamma=getattr(cfg.MODEL, "HF_IDENTITY_RELIABILITY_ID_GAMMA", 0.10),
                            consistency_gamma=getattr(cfg.MODEL, "HF_IDENTITY_RELIABILITY_CONS_GAMMA", 0.10),
                            highlight_eta=getattr(cfg.MODEL, "HF_HIGHLIGHT_PENALTY_ETA", 0.10),
                        )
                    if use_pigment_reliability:
                        pigment_map = build_pigment_map_batch(
                            img.float(),
                            cfg.INPUT.PIXEL_MEAN,
                            cfg.INPUT.PIXEL_STD,
                            pigment_map_mode=getattr(cfg.MODEL, "HF_PIGMENT_MAP_MODE", "residual"),
                            pigment_blur_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLUR_KERNEL", 31),
                            pigment_dark_weight=getattr(cfg.MODEL, "HF_PIGMENT_DARK_WEIGHT", 0.70),
                            pigment_light_weight=getattr(cfg.MODEL, "HF_PIGMENT_LIGHT_WEIGHT", 0.00),
                            pigment_color_weight=getattr(cfg.MODEL, "HF_PIGMENT_COLOR_WEIGHT", 0.30),
                            pigment_blackhat_kernel=getattr(cfg.MODEL, "HF_PIGMENT_BLACKHAT_KERNEL", 15),
                            high=high_energy,
                            object_mask=object_mask if pigment_needs_object_mask else None,
                            pigment_clean_inner_erode=getattr(cfg.MODEL, "HF_PIGMENT_CLEAN_INNER_ERODE", 0),
                            pigment_clean_highlight_suppress=getattr(
                                cfg.MODEL,
                                "HF_PIGMENT_CLEAN_HIGHLIGHT_SUPPRESS",
                                False,
                            ),
                            pigment_highlight_value_threshold=getattr(
                                cfg.MODEL,
                                "HF_PIGMENT_HIGHLIGHT_VALUE_THRESHOLD",
                                0.92,
                            ),
                            pigment_highlight_saturation_threshold=getattr(
                                cfg.MODEL,
                                "HF_PIGMENT_HIGHLIGHT_SATURATION_THRESHOLD",
                                0.30,
                            ),
                        )
                        pigment_scores = _pigment_topk_scores(
                            pigment_map,
                            cfg.MODEL.HF_MASK_GRID,
                            getattr(cfg.MODEL, "HF_PIGMENT_RELIABILITY_TOPK_RATIO", 0.10),
                        )
                        hf_reliability_weights = _combine_pigment_hf_reliability(
                            hf_reliability_weights,
                            pigment_scores,
                            combine_mode=pigment_reliability_mode,
                            gamma=getattr(cfg.MODEL, "HF_PIGMENT_RELIABILITY_GAMMA", 0.10),
                        )
                    high_sample_weights = None
                    high_reliability_weights = hf_reliability_weights
                    if difficulty_weights is not None:
                        high_sample_weights = _combine_sample_weights(
                            difficulty_weights,
                            hf_reliability_weights if hf_reliability_weighting else None,
                        )
                        high_reliability_weights = None
                    high_loss = _high_frequency_auxiliary_loss(
                        loss_fn,
                        high_score,
                        high_feat,
                        target,
                        target_cam,
                        cfg,
                        reliability_weights=high_reliability_weights,
                        sample_weights=high_sample_weights,
                    )
                    con_loss = _consistency_loss(feat, high_feat, cfg.MODEL.HF_CONSISTENCY_DETACH)
                    loss = loss + high_loss + cfg.MODEL.HF_CONSISTENCY_WEIGHT * con_loss
                    if region_rot_weight > 0.0:
                        region_rot_detach = bool(
                            getattr(
                                cfg.MODEL,
                                "HF_REGION_ROT_CONSISTENCY_DETACH",
                                cfg.MODEL.HF_CONSISTENCY_DETACH,
                            )
                        )
                        region_payload = (
                            _last_region_rotation(model, high_mask)
                            if valid_mask_region_rot
                            or adaptive_region_rot
                            or texture_region_rot
                            or hard_sample_region_rot
                            else None
                        )
                        sample_weights = None
                        if difficulty_weights is not None:
                            sample_weights = _combine_sample_weights(
                                sample_weights,
                                difficulty_weights,
                            )
                        if adaptive_region_rot:
                            sample_weights = _combine_sample_weights(
                                sample_weights,
                                _adaptive_region_rotation_weights(
                                    attention_map,
                                    high_energy,
                                    grid_size=cfg.MODEL.HF_MASK_GRID,
                                ),
                            )
                        if texture_region_rot:
                            texture_weights = _texture_region_rotation_weights(
                                region_payload,
                                mode=texture_region_rot_mode,
                                retention_threshold=getattr(
                                    cfg.MODEL,
                                    "HF_REGION_ROT_TEXTURE_RETENTION_THRESH",
                                    0.75,
                                ),
                                connectivity_threshold=getattr(
                                    cfg.MODEL,
                                    "HF_REGION_ROT_TEXTURE_CONNECTIVITY_THRESH",
                                    0.20,
                                ),
                                use_connectivity=bool(
                                    getattr(
                                        cfg.MODEL,
                                        "HF_REGION_ROT_TEXTURE_USE_CONNECTIVITY",
                                        True,
                                    )
                                ),
                            )
                            if texture_weights is not None:
                                sample_weights = _combine_sample_weights(
                                    sample_weights,
                                    texture_weights,
                                )
                        if hard_sample_region_rot:
                            sample_weights = _combine_sample_weights(
                                sample_weights,
                                _hard_sample_region_rotation_weights(
                                    score,
                                    target,
                                    mode=hard_sample_region_rot_mode,
                                ),
                            )
                        region_rot_loss = _region_rotation_consistency_loss(
                            high_feat,
                            region_rot_detach,
                            region_payload=region_payload,
                            sample_weights=sample_weights,
                        )
                        loss = loss + region_rot_weight * region_rot_loss

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()
            if isinstance(score, list):
                acc = (score[0].max(1)[1] == target).float().mean()
            else:
                acc = (score.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            camids = camids.to(device)
                            target_view = target_view.to(device)
                            feat = model(img, cam_label=camids, view_label=target_view)
                            evaluator.update((feat, vid, camid))
                    cmc, mAP, mINP,_, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    logger.info("mINP: {:.1%}".format(mINP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        camids = camids.to(device)
                        target_view = target_view.to(device)
                        feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, vid, camid))
                cmc, mAP,mINP , _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                logger.info("mINP: {:.1%}".format(mINP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                torch.cuda.empty_cache()


# 标准检索推理流程：仅使用原始/预处理后的主图像提取嵌入并计算 ReID 指标。
# 高频辅助分支只参与训练，因此正常部署检索不会增加第二次高频分支前向开销。
def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []

    for n_iter, (img, pid, camid, camids, target_view, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            camids = camids.to(device)
            target_view = target_view.to(device)

            # bs, nc, c, h, w = img.size()
            # outputs = model(img.view(-1, c, h, w), cam_label=camids, view_label=target_view)
            # feat = outputs.view(bs, nc, -1).mean(1)

            feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)

    # cmc, mAP, _, _, _, _, _ = evaluator.compute()
    cmc, mAP, minp , _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    logger.info("minP: {:.1%}".format(minp))
    return cmc[0], cmc[4]



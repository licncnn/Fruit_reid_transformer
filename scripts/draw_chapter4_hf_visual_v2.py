from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image


ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/box_crops")
SEG_ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/corn_visible_white/images")
CASES = [("corn36", "_326_"), ("corn80", "_593_")]


def setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42


def image_path(pid, token):
    return next(path for path in (ROOT / pid).iterdir() if token in path.name)


def foreground_grid(pid, token):
    path = next(path for path in (SEG_ROOT / pid).iterdir() if token in path.name)
    image = np.asarray(Image.open(path).convert("RGB").resize((220, 220), Image.Resampling.LANCZOS))
    foreground = ((image < 245).any(axis=2)).astype(np.uint8) * 255
    grid = np.asarray(Image.fromarray(foreground).resize((21, 21), Image.Resampling.BOX), dtype=np.float32) / 255.0
    return grid >= 0.25


def square_rgb(path, size=220):
    image = Image.open(path).convert("RGB")
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS))


def largest_component(mask):
    visited = np.zeros_like(mask, dtype=bool)
    best = []
    for y, x in np.argwhere(mask):
        if visited[y, x]:
            continue
        stack, current = [(int(y), int(x))], []
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            current.append((cy, cx))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < 21 and 0 <= nx < 21 and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(current) > len(best):
            best = current
    component = np.zeros_like(mask, dtype=np.uint8)
    for y, x in best:
        component[y, x] = 1
    return component, len(best) / max(1, int(mask.sum()))


def build_views(rgb, ratio):
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32) / 255.0
    h, w = gray.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dist2 = (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2
    high_pass = 1 - np.exp(-dist2 / (2 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass))).astype(np.float32)
    high = (high - high.min()) / max(float(high.max() - high.min()), 1e-6)
    grid = np.asarray(Image.fromarray((high * 255).astype(np.uint8)).resize((21, 21), Image.Resampling.BOX), dtype=np.float32) / 255.0
    keep = int(math.ceil(441 * ratio))
    indices = np.argpartition(grid.ravel(), 441 - keep)[441 - keep :]
    mask = np.zeros(441, dtype=np.uint8)
    mask[indices] = 1
    mask = mask.reshape(21, 21)
    component, connectivity = largest_component(mask)
    pixel_mask = np.asarray(Image.fromarray(mask * 255).resize((w, h), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    return high, grid, mask, component, high * pixel_mask, math.sqrt(mask.mean()) * connectivity, connectivity


def overlay(rgb, mask, foreground):
    enlarged = np.asarray(Image.fromarray(mask * 255).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    fg_large = np.asarray(Image.fromarray(foreground.astype(np.uint8) * 255).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    result = rgb.astype(np.float32) * 0.40
    selected_fg = (enlarged > 0) & (fg_large > 0)
    selected_bg = (enlarged > 0) & (fg_large == 0)
    result[selected_fg] = rgb[selected_fg] * 0.58 + np.array([20, 205, 100]) * 0.42
    result[selected_bg] = rgb[selected_bg] * 0.52 + np.array([245, 145, 35]) * 0.48
    return np.clip(result, 0, 255).astype(np.uint8)


def connectivity_map(mask, component, foreground):
    view = np.zeros_like(mask, dtype=np.uint8)
    view[(mask > 0) & foreground] = 1
    view[(mask > 0) & ~foreground] = 2
    view[component > 0] = 3
    return view


def draw(ratio, output_dir, suffix):
    figure, axes = plt.subplots(2, 5, figsize=(13.5, 6.0), constrained_layout=True)
    headers = ["原始图像", "完整高频响应", f"Top-{ratio:.2f}区域叠加", "高频分支实际输入", "背景响应与连通性"]
    for column, title in enumerate(headers):
        axes[0, column].set_title(title, fontsize=12, pad=8)
    last_heat = None
    levels = ["高可靠性样本", "低可靠性样本"]
    for row, ((pid, token), level) in enumerate(zip(CASES, levels)):
        rgb = square_rgb(image_path(pid, token))
        high, grid, mask, component, masked, reliability, connectivity = build_views(rgb, ratio)
        foreground = foreground_grid(pid, token)
        selected = mask.astype(bool)
        foreground_ratio = float((selected & foreground).sum() / selected.sum())
        background_ratio = 1.0 - foreground_ratio
        axes[row, 0].imshow(rgb)
        last_heat = axes[row, 1].imshow(high, cmap="inferno", vmin=0, vmax=1)
        axes[row, 2].imshow(overlay(rgb, mask, foreground))
        axes[row, 3].imshow(masked, cmap="gray", vmin=0, vmax=1)
        axes[row, 4].imshow(connectivity_map(mask, component, foreground), cmap=ListedColormap(["#f3f3f3", "#69c98a", "#f4a340", "#087f43"]), vmin=0, vmax=3)
        for column in range(5):
            axes[row, column].axis("off")
        axes[row, 0].text(-0.08, 0.5, f"样本{row + 1}", transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=11)
        axes[row, 4].text(0.5, -0.06, f"{level}：$c_i$={connectivity:.3f}\n主体{foreground_ratio:.1%}，背景{background_ratio:.1%}", transform=axes[row, 4].transAxes, ha="center", va="top", fontsize=10)
    figure.colorbar(last_heat, ax=axes[:, 1], fraction=0.028, pad=0.015, label="响应强度")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fig_corn_hf_pipeline_v2_{suffix}"
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/paper_chapter4_visuals/final"))
    parser.add_argument("--paper-dir", type=Path, default=Path("D:/paper_work/Thesis-SE-ZJU-LaTeX/figures"))
    args = parser.parse_args()
    setup()
    draw(0.50, args.output_dir, "high_low_r050_final")
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    for path in args.output_dir.glob("fig_corn_hf_pipeline_v2_*.*"):
        (args.paper_dir / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()

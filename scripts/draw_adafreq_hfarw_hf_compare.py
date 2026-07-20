from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from draw_chapter4_hf_visual_v2 import build_views


ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/box_crops")
CASES = [("高可靠性", "corn36", "_326_"), ("低可靠性", "corn80", "_593_")]


def setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42


def find(pid, token):
    return next(path for path in (ROOT / pid).iterdir() if token in path.name)


def rgb(path, size=220):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def adafreq_base(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fftn(gray))
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    center = (int((h - 1) / 2), int((w - 1) / 2))
    high_filter = 1.0 - np.exp(-((yy - center[0]) ** 2 + (xx - center[1]) ** 2) / (2 * 70.0**2))
    high = np.abs(np.fft.ifftn(np.fft.ifftshift(spectrum * high_filter)))
    return (high - high.min()) / max(float(high.max() - high.min()), 1e-6)


def main():
    setup()
    out = Path("outputs/paper_chapter4_visuals/final")
    paper = Path("D:/paper_work/Thesis-SE-ZJU-LaTeX/figures")
    figure, axes = plt.subplots(2, 5, figsize=(13.2, 5.8), constrained_layout=True)
    titles = ["原始图像", "AdaFreq完整高频输入", "HFA-RW Top-0.50掩码", "HFA-RW高频输入", "差异说明"]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=12)
    for row, (label, pid, token) in enumerate(CASES):
        image = rgb(find(pid, token))
        ada = adafreq_base(image)
        high, grid, mask, component, masked, reliability, connectivity = build_views(image, 0.50)
        mask_large = np.asarray(Image.fromarray(mask * 255).resize((220, 220), Image.Resampling.NEAREST)) / 255.0
        overlay = image.astype(np.float32) * 0.35
        overlay[mask_large > 0] = image[mask_large > 0] * 0.58 + np.array([25, 210, 105]) * 0.42
        panels = [image, ada, overlay.astype(np.uint8), masked]
        for col, panel in enumerate(panels):
            axes[row, col].imshow(panel, cmap="inferno" if col == 1 else "gray" if col == 3 else None, vmin=0 if col in (1, 3) else None, vmax=1 if col in (1, 3) else None)
            axes[row, col].axis("off")
        axes[row, 4].axis("off")
        text = (
            f"{label}\n$c_i$={connectivity:.3f}\n"
            + ("选中区域连续覆盖主体" if row == 0 else "背景与主体均产生强响应\n选中区域分散")
        )
        axes[row, 4].text(0.5, 0.5, text, ha="center", va="center", fontsize=12, linespacing=1.5)
        axes[row, 0].text(-0.08, 0.5, f"样本{row + 1}", transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=11)
    out.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out / f"fig_corn_adafreq_hfarw_hf_compare.{ext}"
        figure.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        (paper / path.name).write_bytes(path.read_bytes())
    plt.close(figure)


if __name__ == "__main__":
    main()

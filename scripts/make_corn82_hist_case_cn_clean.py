from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from PIL import Image


OUT = Path("outputs/analysis/paper_color_branch_visuals")
ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960")
IMG_ROOT = ROOT / "corn_visible_white/images"
MASK_ROOT = ROOT / "masks/corn_visible"


def chinese_font(size: int, weight: str = "normal") -> FontProperties:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if weight == "bold" else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return FontProperties(fname=path, size=size)
    return FontProperties(size=size, weight=weight)


FONT_TITLE = chinese_font(18, "bold")
FONT_SUBTITLE = chinese_font(11)
FONT_AXIS = chinese_font(10)
FONT_LABEL = chinese_font(12, "bold")
FONT_LEGEND = chinese_font(10)
FONT_NOTE = chinese_font(9)


def pick(folder: str, pattern: str) -> Path:
    matches = sorted((IMG_ROOT / folder).glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No image matched: {folder}/{pattern}")
    return matches[0]


def load_masked(path: Path) -> tuple[Image.Image, np.ndarray, dict[str, np.ndarray]]:
    image = Image.open(path).convert("RGB")
    image_224 = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image_224).astype(np.float32) / 255.0

    mask_path = MASK_ROOT / path.parent.name / f"{path.stem}.png"
    if mask_path.exists():
        mask = np.asarray(
            Image.open(mask_path).convert("L").resize((224, 224), Image.Resampling.NEAREST)
        ) > 10
    else:
        mask = np.ones((224, 224), dtype=bool)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    channels = {
        "L": lab[:, :, 0] / 100.0,
        "a": (lab[:, :, 1] + 128.0) / 255.0,
        "b": (lab[:, :, 2] + 128.0) / 255.0,
        "S": hsv[:, :, 1],
        "H": hsv[:, :, 0] / 360.0,
    }
    return image, mask, channels


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    samples = [
        ("查询样本 corn82", pick("corn82", "*603_993__corn82.jpg"), "#2f6fed"),
        ("同一玉米 corn82", pick("corn82", "*602_993__corn82.jpg"), "#2ca25f"),
        ("错误 Rank-1 corn89", pick("corn89", "*644_993__corn89.jpg"), "#d64545"),
    ]
    loaded = [(name, color, *load_masked(path)) for name, path, color in samples]

    fig = plt.figure(figsize=(13.2, 7.1), dpi=240)
    grid = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.22, 1.22], hspace=0.48, wspace=0.28)
    fig.suptitle("Lab/HSV 前景颜色分布对比", fontproperties=FONT_TITLE, y=0.985)
    fig.text(
        0.5,
        0.935,
        "仅统计 YOLO-seg 前景区域内的玉米像素，用于观察玉米粒黄白与饱和度分布差异",
        ha="center",
        color="#444444",
        fontproperties=FONT_SUBTITLE,
    )

    for index, (name, color, image, mask, channels) in enumerate(loaded):
        axis = fig.add_subplot(grid[0, index])
        axis.imshow(image)
        axis.set_title(name, color=color, fontproperties=FONT_LABEL, pad=8)
        axis.axis("off")

    note_axis = fig.add_subplot(grid[0, 3:])
    note_axis.axis("off")
    note_axis.text(
        0.02,
        0.62,
        "蓝色：查询样本\n绿色：同 ID 正样本\n红色：HFA-RW 错误 Rank-1",
        color="#555555",
        fontproperties=FONT_NOTE,
    )

    channel_order = ["L", "a", "b", "S", "H"]
    channel_names = {
        "L": "Lab L（亮度）",
        "a": "Lab a（红绿）",
        "b": "Lab b（黄蓝）",
        "S": "HSV S（饱和度）",
        "H": "HSV H（色相）",
    }

    for channel_index, key in enumerate(channel_order):
        axis = fig.add_subplot(grid[1:, channel_index])
        for name, color, image, mask, channels in loaded:
            values = channels[key][mask]
            hist, edges = np.histogram(values, bins=32, range=(0, 1))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            centers = (edges[:-1] + edges[1:]) / 2
            axis.plot(centers, hist, color=color, lw=2.25, label=name if channel_index == 0 else None)
            axis.fill_between(centers, hist, color=color, alpha=0.10)

        axis.set_title(channel_names[key], fontproperties=FONT_AXIS, pad=8)
        axis.set_xlim(0, 1)
        axis.grid(True, alpha=0.24)
        axis.set_xlabel("通道取值", fontproperties=FONT_AXIS)
        if channel_index == 0:
            axis.set_ylabel("归一化频率", fontproperties=FONT_AXIS)
        else:
            axis.set_yticklabels([])

    handles, labels = fig.axes[5].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        prop=FONT_LEGEND,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.925))

    stem = OUT / "lab_hsv_hist_compare_corn82_rank_case_cn_v3_clean"
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(stem.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png").resolve())


if __name__ == "__main__":
    main()

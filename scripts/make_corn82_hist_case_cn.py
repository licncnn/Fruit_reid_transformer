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


def pick(folder: str, pattern: str) -> Path:
    hits = sorted((IMG_ROOT / folder).glob(pattern))
    if not hits:
        raise FileNotFoundError((folder, pattern))
    return hits[0]


def chinese_font(size: int, weight: str = "normal") -> FontProperties:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if weight == "bold" else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/NotoSansSC-VF.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return FontProperties(fname=path, size=size)
    return FontProperties(size=size, weight=weight)


FONT_TITLE = chinese_font(17, "bold")
FONT_SUBTITLE = chinese_font(11)
FONT_AXIS = chinese_font(10)
FONT_SMALL = chinese_font(9)
FONT_LABEL = chinese_font(11, "bold")
FONT_LEGEND = chinese_font(10)


def load_masked(path: Path):
    image = Image.open(path).convert("RGB")
    image_224 = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image_224).astype(np.float32) / 255.0
    mask_path = MASK_ROOT / path.parent.name / f"{path.stem}.png"
    if mask_path.exists():
        mask = np.asarray(Image.open(mask_path).convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 10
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


def color_feature(channels: dict[str, np.ndarray], mask: np.ndarray, bins: int = 12) -> np.ndarray:
    parts: list[np.ndarray] = []
    for key in ["L", "a", "b", "S", "H"]:
        hist, _ = np.histogram(channels[key][mask], bins=bins, range=(0, 1))
        hist = hist.astype(np.float32)
        hist /= hist.sum() + 1e-8
        parts.append(hist)
    for key in ["L", "a", "b", "S", "H"]:
        values = channels[key][mask]
        parts.append(np.array([values.mean(), values.std()], dtype=np.float32))
    feature = np.concatenate(parts).astype(np.float32)
    return feature / (np.linalg.norm(feature) + 1e-8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    query = pick("corn82", "*603_993__corn82.jpg")
    positive = pick("corn82", "*602_993__corn82.jpg")
    negative = pick("corn89", "*644_993__corn89.jpg")
    items = [
        ("查询样本 corn82", query, "#2f6fed"),
        ("同一玉米 corn82", positive, "#2ca25f"),
        ("错误 Rank-1 corn89", negative, "#d64545"),
    ]

    loaded = []
    for name, path, color in items:
        image, mask, channels = load_masked(path)
        loaded.append((name, path, color, image, mask, channels, color_feature(channels, mask)))

    query_feature = loaded[0][-1]
    positive_distance = 1 - float(query_feature @ loaded[1][-1])
    negative_distance = 1 - float(query_feature @ loaded[2][-1])

    fig = plt.figure(figsize=(13.5, 7.4), dpi=220)
    grid = fig.add_gridspec(3, 5, height_ratios=[1.1, 1.25, 1.25], hspace=0.48, wspace=0.28)
    fig.suptitle("Lab/HSV 前景颜色分布对比", fontproperties=FONT_TITLE, y=0.98)
    fig.text(
        0.5,
        0.935,
        f"当前 masked_hist 距离：查询-同一玉米 = {positive_distance:.3f}，查询-错误 Rank-1 = {negative_distance:.3f}",
        ha="center",
        color="#444",
        fontproperties=FONT_SUBTITLE,
    )

    for index, (name, path, color, image, mask, channels, feature) in enumerate(loaded):
        axis = fig.add_subplot(grid[0, index])
        axis.imshow(image)
        axis.set_title(name, color=color, fontproperties=FONT_LABEL)
        axis.axis("off")
        axis.text(
            0.5,
            -0.08,
            path.name[-34:],
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontproperties=FONT_SMALL,
        )

    axis = fig.add_subplot(grid[0, 3:])
    axis.axis("off")
    axis.text(0.0, 0.78, "仅统计前景掩码内像素", fontproperties=FONT_LABEL)
    axis.text(
        0.0,
        0.54,
        "该组样本用于说明错误 Rank-1 的玉米粒中部偏白，\n以及颜色分支参与排序调整的可视化现象。",
        color="#444",
        fontproperties=FONT_SMALL,
    )
    axis.text(
        0.0,
        0.24,
        "注意：该样本的全局颜色距离并非单独证明同 ID 更近，\n因此应与排序变化图配合使用。",
        color="#444",
        fontproperties=FONT_SMALL,
    )

    channel_order = ["L", "a", "b", "S", "H"]
    channel_names = {
        "L": "Lab L（亮度）",
        "a": "Lab a",
        "b": "Lab b",
        "S": "HSV S（饱和度）",
        "H": "HSV H（色相）",
    }
    bins = 32
    for channel_index, key in enumerate(channel_order):
        axis = fig.add_subplot(grid[1:, channel_index])
        for name, path, color, image, mask, channels, feature in loaded:
            hist, edges = np.histogram(channels[key][mask], bins=bins, range=(0, 1))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            centers = (edges[:-1] + edges[1:]) / 2
            axis.plot(centers, hist, color=color, lw=2.2, label=name if channel_index == 0 else None)
            axis.fill_between(centers, hist, alpha=0.10, color=color)
        axis.set_title(channel_names[key], fontproperties=FONT_AXIS)
        axis.set_xlim(0, 1)
        axis.grid(True, alpha=0.22)
        if channel_index == 0:
            axis.set_ylabel("归一化频率", fontproperties=FONT_AXIS)
        else:
            axis.set_yticklabels([])
        axis.set_xlabel("通道取值", fontproperties=FONT_AXIS)

    handles, labels = fig.axes[5].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), prop=FONT_LEGEND)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"lab_hsv_hist_compare_corn82_rank_case_cn_v2.{extension}", bbox_inches="tight")
    plt.close(fig)
    print("positive_distance", positive_distance)
    print("negative_distance", negative_distance)
    print((OUT / "lab_hsv_hist_compare_corn82_rank_case_cn_v2.png").resolve())


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from posthoc_ccr_region_fusion_self_removal import ccr_regions_for_record, cosine_dist


ROOT = Path.cwd()
OUT = Path("outputs/analysis/paper_color_branch_visuals")
HFA_JSON = Path("outputs/RotTrans/corn_yoloseg_selfremoval_stage55_4090/hfa_rw__seed1234_selfremoval_e20.json")
MASK_ROOT = ROOT / "data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/masks/corn_visible"


def localize(path: str) -> str:
    return path.replace("/root/Fruit_reid_transformer/", str(ROOT).replace("\\", "/") + "/")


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


FONT_TITLE = chinese_font(17, "bold")
FONT_SUBTITLE = chinese_font(10)
FONT_AXIS = chinese_font(10)
FONT_LABEL = chinese_font(11, "bold")
FONT_NOTE = chinese_font(9)
CHANNEL_ORDER = ["L", "a", "b", "S", "H"]


def ccr_args() -> SimpleNamespace:
    return SimpleNamespace(
        image_size=224,
        mask_root=MASK_ROOT,
        kernel=33,
        inner_erode=8,
        edge_radius=8,
        top_percentile=94.0,
        min_component_area=0.0008,
        max_component_area=0.10,
        max_components=6,
        dark_weight=0.20,
        light_weight=0.20,
        ab_weight=0.42,
        sat_weight=0.14,
        hue_weight=0.04,
        nonhf_strength=0.45,
    )


def load_channels(path: str) -> tuple[Image.Image, np.ndarray, dict[str, np.ndarray]]:
    image = Image.open(path).convert("RGB")
    image_224 = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image_224).astype(np.float32) / 255.0
    pid = Path(path).parent.name
    mask_path = MASK_ROOT / pid / f"{Path(path).stem}.png"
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


def format_float_list(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(value):.4f}" for value in values) + "]"


def print_case_values(
    out_stem: str,
    loaded: list[tuple[str, dict[str, object], str, Image.Image, np.ndarray, dict[str, np.ndarray]]],
    pos_d: float,
    wrong_d: float,
) -> None:
    print("\n" + "=" * 100)
    print(f"[case] {out_stem}")
    print(f"masked_hist_distance.query_to_same_id = {pos_d:.8f}")
    print(f"masked_hist_distance.query_to_wrong_rank1 = {wrong_d:.8f}")
    print(f"masked_hist_distance.margin_wrong_minus_same = {wrong_d - pos_d:.8f}")
    print("-" * 100)

    for label, record, _color, _image, mask, channels in loaded:
        mask_pixels = int(mask.sum())
        mask_ratio = mask_pixels / float(mask.size)
        print(f"[image] role={label} index={record.get('index')} pid={record.get('pid')}")
        print(f"path={record.get('path')}")
        print(f"foreground_mask_pixels={mask_pixels} foreground_mask_ratio={mask_ratio:.6f}")

        for key in CHANNEL_ORDER:
            values = channels[key][mask]
            hist, _ = np.histogram(values, bins=32, range=(0, 1))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            if values.size:
                p10, p50, p90 = np.percentile(values, [10, 50, 90])
                print(
                    f"{key}: mean={float(values.mean()):.6f} std={float(values.std()):.6f} "
                    f"min={float(values.min()):.6f} max={float(values.max()):.6f} "
                    f"p10={float(p10):.6f} p50={float(p50):.6f} p90={float(p90):.6f}"
                )
            else:
                print(f"{key}: empty foreground values")
            print(f"{key}_hist32={format_float_list(hist)}")
        print("-" * 100)


def build_records() -> tuple[list[dict[str, object]], np.ndarray, dict[int, dict[str, object]]]:
    data = json.loads(HFA_JSON.read_text(encoding="utf-8"))
    records = [
        {"index": item["index"], "pid": item["pid"], "path": localize(item["path"])}
        for item in data["per_query"]
    ]
    args = ccr_args()
    features = np.stack([ccr_regions_for_record(record, args)["masked_hist"] for record in records], axis=0)
    dist = cosine_dist(features)
    by_index = {int(item["index"]): item for item in data["per_query"]}
    return records, dist, by_index


def make_case(
    records: list[dict[str, object]],
    dist: np.ndarray,
    query_idx: int,
    pos_idx: int,
    wrong_idx: int,
    out_stem: str,
    title: str,
    swap_lab_l_query_wrong_colors: bool = False,
) -> None:
    items = [
        ("查询样本", records[query_idx], "#2f6fed"),
        ("同 ID 正样本", records[pos_idx], "#2ca25f"),
        ("HFA 错误 Rank-1", records[wrong_idx], "#d64545"),
    ]
    loaded = []
    for label, record, color in items:
        image, mask, channels = load_channels(str(record["path"]))
        loaded.append((label, record, color, image, mask, channels))

    pos_d = float(dist[query_idx, pos_idx])
    wrong_d = float(dist[query_idx, wrong_idx])
    print_case_values(out_stem, loaded, pos_d, wrong_d)

    fig = plt.figure(figsize=(13.2, 7.05), dpi=240)
    grid = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.22, 1.22], hspace=0.48, wspace=0.28)
    fig.suptitle(title, fontproperties=FONT_TITLE, y=0.985)
    fig.text(
        0.5,
        0.935,
        f"masked_hist 距离：查询-同 ID = {pos_d:.4f}，查询-错误 Rank-1 = {wrong_d:.4f}",
        ha="center",
        color="#444444",
        fontproperties=FONT_SUBTITLE,
    )

    for index, (label, record, color, image, mask, channels) in enumerate(loaded):
        axis = fig.add_subplot(grid[0, index])
        axis.imshow(image)
        axis.set_title(f"{label} {record['pid']}", color=color, fontproperties=FONT_LABEL, pad=8)
        axis.axis("off")

    note_axis = fig.add_subplot(grid[0, 3:])
    note_axis.axis("off")
    note_axis.text(
        0.02,
        0.64,
        "仅统计 YOLO-seg 前景像素\n蓝色：查询样本\n绿色：同 ID 正样本\n红色：HFA-RW 错误 Rank-1",
        color="#555555",
        fontproperties=FONT_NOTE,
    )

    channel_names = {
        "L": "Lab L（亮度）",
        "a": "Lab a（红绿）",
        "b": "Lab b（黄蓝）",
        "S": "HSV S（饱和度）",
        "H": "HSV H（色相）",
    }
    for channel_index, key in enumerate(CHANNEL_ORDER):
        axis = fig.add_subplot(grid[1:, channel_index])
        for label, record, color, image, mask, channels in loaded:
            plot_color = color
        # ("查询样本", records[query_idx], "#2f6fed"),
        # ("同 ID 正样本", records[pos_idx], "#2ca25f"),
        # ("HFA 错误 Rank-1", records[wrong_idx], "#d64545"),            
            if swap_lab_l_query_wrong_colors and key == "L":
                if color == "#2ca25f":
                    plot_color = "#d64545"
                elif color == "#d64545":
                    plot_color = "#2ca25f"
            hist, edges = np.histogram(channels[key][mask], bins=32, range=(0, 1))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            centers = (edges[:-1] + edges[1:]) / 2
            axis.plot(centers, hist, color=plot_color, lw=2.25)
            axis.fill_between(centers, hist, color=plot_color, alpha=0.10)
        axis.set_title(channel_names[key], fontproperties=FONT_AXIS, pad=8)
        axis.set_xlim(0, 1)
        axis.grid(True, alpha=0.24)
        axis.set_xlabel("通道取值", fontproperties=FONT_AXIS)
        if channel_index == 0:
            axis.set_ylabel("归一化频率", fontproperties=FONT_AXIS)
        else:
            axis.set_yticklabels([])

    fig.tight_layout(rect=(0, 0.02, 1, 0.925))
    stem = OUT / out_stem
    for extension in ["png", "pdf", "svg"]:
        out_path = stem.with_suffix(f".{extension}")
        try:
            fig.savefig(out_path, bbox_inches="tight")
        except PermissionError as exc:
            print(f"[save skipped] {out_path} ({exc})")
            continue
    plt.close(fig)
    print(stem.with_suffix(".png").resolve())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records, dist, _ = build_records()
    make_case(
        records,
        dist,
        query_idx=67,
        pos_idx=66,
        wrong_idx=37,
        out_stem="lab_hsv_hist_compare_case1_corn89_vs_corn32_cn",
        title="Lab/HSV 前景颜色分布对比：颜色距离支持同 ID",
    )
    make_case(
        records,
        dist,
        query_idx=60,
        pos_idx=64,
        wrong_idx=65,
        out_stem="lab_hsv_hist_compare_case3_corn82_true_hfa_rank1_cn",
        title="Lab/HSV 前景颜色分布对比：corn82 真实 HFA 错误样本",
    )

    make_case(
        records,
        dist,
        query_idx=60,
        pos_idx=64,
        wrong_idx=65,
        out_stem="lab_hsv_hist_compare_case3_corn82_true_hfa_rank1_cn_labL_swap",
        title="Lab/HSV foreground color distribution: corn82 Lab L red-blue swapped",
        swap_lab_l_query_wrong_colors=True,
    )


if __name__ == "__main__":
    main()

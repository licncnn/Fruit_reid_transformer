from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "paper_oasch_visuals"
IMG_ROOT = ROOT / "data" / "corn_yolo_box_seg_full_yumi_v5_seg_merged_img960" / "corn_visible_white" / "images"
MASK_ROOT = ROOT / "data" / "corn_yolo_box_seg_full_yumi_v5_seg_merged_img960" / "masks" / "corn_visible"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
FONT_BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT), size)


def image_path(pid: str, name: str) -> Path:
    return IMG_ROOT / pid / name


def mask_path(pid: str, name: str) -> Path:
    return MASK_ROOT / pid / f"{Path(name).stem}.png"


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(pid: str, name: str, size: tuple[int, int]) -> np.ndarray:
    path = mask_path(pid, name)
    if not path.exists():
        return np.ones((size[1], size[0]), dtype=bool)
    mask = Image.open(path).convert("L").resize(size, Image.Resampling.NEAREST)
    return np.asarray(mask) > 10


def fit_contain(img: Image.Image, size: tuple[int, int], bg: str = "white") -> Image.Image:
    out = Image.new("RGB", size, bg)
    tmp = img.copy()
    tmp.thumbnail(size, Image.Resampling.LANCZOS)
    out.paste(tmp, ((size[0] - tmp.width) // 2, (size[1] - tmp.height) // 2))
    return out


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, fnt, fill=(20, 20, 20)) -> None:
    bbox = draw.textbbox((0, 0), text, font=fnt)
    x = box[0] + (box[2] - box[0] - (bbox[2] - bbox[0])) // 2
    y = box[1] + (box[3] - box[1] - (bbox[3] - bbox[1])) // 2
    draw.text((x, y), text, font=fnt, fill=fill)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], fill=(70, 70, 70), width=4) -> None:
    draw.line([start, end], fill=fill, width=width)
    vec = np.asarray([end[0] - start[0], end[1] - start[1]], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return
    vec /= norm
    perp = np.asarray([-vec[1], vec[0]])
    p1 = np.asarray(end) - 16 * vec + 8 * perp
    p2 = np.asarray(end) - 16 * vec - 8 * perp
    draw.polygon([end, tuple(p1.astype(int)), tuple(p2.astype(int))], fill=fill)


def pca_axis(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    points = np.stack([xx[mask].astype(np.float32), yy[mask].astype(np.float32)], axis=1)
    center = points.mean(axis=0)
    centered = points - center[None, :]
    cov = centered.T @ centered / max(1, len(points) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    main = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    if main[1] < 0 or (abs(float(main[1])) < 1e-6 and main[0] < 0):
        main = -main
    perp = np.asarray([-main[1], main[0]], dtype=np.float32)
    all_points = np.stack([xx.astype(np.float32).reshape(-1), yy.astype(np.float32).reshape(-1)], axis=1)
    centered_all = all_points - center[None, :]
    long_proj = (centered_all @ main).reshape(h, w)
    long_vals = long_proj[mask]
    long_norm = (long_proj - float(long_vals.min())) / (float(long_vals.max() - long_vals.min()) + 1e-6)
    return center, main, perp, np.clip(long_norm, 0, 1)


def pca_overlay(pid: str, name: str, size=(300, 260), stripes: bool = False, reverse_labels: bool = False) -> Image.Image:
    img = fit_contain(load_rgb(image_path(pid, name)), size)
    mask = load_mask(pid, name, size)
    arr = np.asarray(img).astype(np.float32)
    center, main, _perp, long_norm = pca_axis(mask)
    if stripes:
        colors = np.asarray([[74, 144, 226], [45, 180, 120], [245, 166, 35]], dtype=np.float32)
        bins = np.minimum((long_norm * 3).astype(int), 2)
        overlay = arr.copy()
        for idx in range(3):
            region = mask & (bins == idx)
            overlay[region] = 0.54 * overlay[region] + 0.46 * colors[idx]
        arr = overlay
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    length = size[0] * 0.34
    p0 = center - main * length
    p1 = center + main * length
    arrow(draw, tuple(p0.astype(int)), tuple(p1.astype(int)), fill=(220, 40, 40), width=5)
    draw.ellipse((center[0] - 5, center[1] - 5, center[0] + 5, center[1] + 5), fill=(220, 40, 40))
    if stripes:
        labels = ["1", "2", "3"] if not reverse_labels else ["3", "2", "1"]
        f = font(20, True)
        for i, label in enumerate(labels):
            region = mask & (np.minimum((long_norm * 3).astype(int), 2) == i)
            if not region.any():
                continue
            ys, xs = np.where(region)
            draw.text((int(xs.mean()) - 7, int(ys.mean()) - 12), label, font=f, fill=(0, 0, 0))
    return out


def make_flowchart() -> None:
    W, H = 1900, 760
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    blue = (222, 238, 252)
    blue_line = (60, 110, 150)
    gray = (248, 249, 250)
    gray_line = (120, 128, 138)
    dark = (28, 32, 36)
    text_gray = (82, 88, 96)
    lane_fill = (247, 249, 251)

    def text_center(box: tuple[int, int, int, int], text: str, size: int = 24, bold: bool = False,
                    fill: tuple[int, int, int] = dark) -> None:
        fnt = font(size, bold)
        bbox = d.multiline_textbbox((0, 0), text, font=fnt, spacing=6, align="center")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = box[0] + (box[2] - box[0] - tw) / 2
        y = box[1] + (box[3] - box[1] - th) / 2
        d.multiline_text((x, y), text, font=fnt, fill=fill, spacing=6, align="center")

    def box(x: int, y: int, w: int, h: int, title: str, subtitle: str = "",
            fill: tuple[int, int, int] = gray, outline: tuple[int, int, int] = gray_line,
            title_size: int = 25) -> tuple[int, int, int, int]:
        rect = (x, y, x + w, y + h)
        d.rounded_rectangle(rect, radius=10, fill=fill, outline=outline, width=3)
        if subtitle:
            text_center((x + 12, y + 20, x + w - 12, y + h - 42), title, title_size, True)
            text_center((x + 12, y + h - 50, x + w - 12, y + h - 12), subtitle, 18, False, text_gray)
        else:
            text_center((x + 12, y + 12, x + w - 12, y + h - 12), title, title_size, True)
        return rect

    def right_mid(rect: tuple[int, int, int, int]) -> tuple[int, int]:
        return rect[2], (rect[1] + rect[3]) // 2

    def left_mid(rect: tuple[int, int, int, int]) -> tuple[int, int]:
        return rect[0], (rect[1] + rect[3]) // 2

    def bottom_mid(rect: tuple[int, int, int, int]) -> tuple[int, int]:
        return (rect[0] + rect[2]) // 2, rect[3]

    def top_mid(rect: tuple[int, int, int, int]) -> tuple[int, int]:
        return (rect[0] + rect[2]) // 2, rect[1]

    # Two light lanes make the relation between HFA-RW and OASCH explicit.
    d.rounded_rectangle((850, 70, 1470, 260), radius=16, fill=lane_fill, outline=(220, 224, 228), width=2)
    d.rounded_rectangle((800, 390, 1470, 705), radius=16, fill=lane_fill, outline=(220, 224, 228), width=2)
    d.text((880, 92), "HFA-RW 深度特征距离分支", font=font(22, True), fill=(65, 72, 80))
    d.text((830, 412), "OASCH 空间颜色距离分支", font=font(22, True), fill=(65, 72, 80))

    input_box = box(70, 310, 210, 90, "输入图像", "", fill=(255, 255, 255), outline=gray_line)
    seg_box = box(325, 310, 230, 90, "YOLO-seg\n前景分割", "", fill=(255, 255, 255), outline=gray_line)
    fg_box = box(610, 310, 210, 90, "前景图像\n+ Mask", "", fill=(255, 255, 255), outline=gray_line)

    hfa_box = box(910, 140, 230, 85, "HFA-RW\n特征提取", "", fill=(255, 255, 255), outline=gray_line)
    dhfa_box = box(1235, 140, 200, 85, "深度距离\nD_HFA", "", fill=(255, 255, 255), outline=gray_line)

    pca_box = box(835, 490, 180, 85, "PCA\n主轴估计", "", fill=(255, 255, 255), outline=blue_line)
    stripe_box = box(1045, 490, 200, 85, "1×3\n主轴条带", "", fill=(255, 255, 255), outline=blue_line)
    hist_box = box(1275, 490, 200, 85, "Lab/HSV\n颜色直方图", "", fill=(255, 255, 255), outline=blue_line)
    flip_box = box(1045, 610, 200, 85, "180°\n翻转匹配", "", fill=(255, 255, 255), outline=blue_line)
    dcolor_box = box(1275, 610, 200, 85, "颜色距离\nD_color", "", fill=(255, 255, 255), outline=gray_line)

    fusion_box = box(1580, 300, 290, 110, "距离融合", "D_final = D_HFA + αD_color",
                     fill=(255, 255, 255), outline=gray_line, title_size=26)
    rank_box = box(1580, 525, 290, 90, "检索排序", "", fill=(255, 255, 255), outline=gray_line)

    arrow(d, right_mid(input_box), left_mid(seg_box), fill=gray_line, width=4)
    arrow(d, right_mid(seg_box), left_mid(fg_box), fill=gray_line, width=4)

    # Split foreground information into deep-feature distance and aligned color distance.
    arrow(d, top_mid(fg_box), left_mid(hfa_box), fill=gray_line, width=4)
    arrow(d, right_mid(hfa_box), left_mid(dhfa_box), fill=gray_line, width=4)

    arrow(d, bottom_mid(fg_box), left_mid(pca_box), fill=blue_line, width=4)
    arrow(d, right_mid(pca_box), left_mid(stripe_box), fill=blue_line, width=4)
    arrow(d, right_mid(stripe_box), left_mid(hist_box), fill=blue_line, width=4)
    arrow(d, bottom_mid(hist_box), top_mid(flip_box), fill=blue_line, width=4)
    arrow(d, right_mid(flip_box), left_mid(dcolor_box), fill=blue_line, width=4)

    # Distance fusion.
    arrow(d, right_mid(dhfa_box), (fusion_box[0], fusion_box[1] + 35), fill=gray_line, width=4)
    arrow(d, right_mid(dcolor_box), (fusion_box[0], fusion_box[1] + 78), fill=blue_line, width=4)
    arrow(d, bottom_mid(fusion_box), top_mid(rank_box), fill=gray_line, width=4)

    img.save(OUT / "fig_oasch_algorithm_flow_cn.png", quality=95)
    img.save(OUT / "fig_oasch_algorithm_flow_cn.pdf")


def make_pca_alignment() -> None:
    query = ("corn89", "微信图片_20260630010108_645_993__corn89.jpg")
    pos = ("corn89", "微信图片_20260630010108_644_993__corn89.jpg")
    W, H = 1620, 900
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((50, 30), "PCA 主轴对齐与 1×3 条带划分示意", font=font(38, True), fill=(20, 20, 20))
    headers = ["原始分割图", "PCA 长轴", "主轴 1×3 条带", "180° 翻转匹配"]
    xs = [170, 500, 830, 1160]
    for x, h in zip(xs, headers):
        draw_centered(d, (x, 105, x + 260, 145), h, font(24, True))
    rows = [("查询样本", query, False), ("同ID正样本", pos, True)]
    for r, (label, item, reverse) in enumerate(rows):
        y = 170 + r * 310
        d.text((40, y + 110), label, font=font(25, True), fill=(30, 30, 30))
        pid, name = item
        panels = [
            fit_contain(load_rgb(image_path(pid, name)), (260, 240)),
            pca_overlay(pid, name, (260, 240), stripes=False),
            pca_overlay(pid, name, (260, 240), stripes=True, reverse_labels=False),
            pca_overlay(pid, name, (260, 240), stripes=True, reverse_labels=reverse),
        ]
        for x, panel in zip(xs, panels):
            img.paste(panel, (x, y))
            d.rectangle((x, y, x + 260, y + 240), outline=(210, 210, 210), width=2)
    d.rounded_rectangle((210, 790, 1410, 860), radius=14, fill=(248, 248, 248), outline=(205, 205, 205), width=2)
    d.text((245, 810), "比较时同时计算 1-2-3 与 3-2-1 两种顺序，取更小距离，以减弱头尾方向不一致的影响。", font=font(22), fill=(70, 70, 70))
    img.save(OUT / "fig_oasch_pca_alignment_cn.png", quality=95)
    img.save(OUT / "fig_oasch_pca_alignment_cn.pdf")


def make_pca_alignment_clean() -> None:
    """Paper-ready version: no in-figure title or long explanatory text."""
    query = ("corn89", "微信图片_20260630010108_645_993__corn89.jpg")
    pos = ("corn89", "微信图片_20260630010108_644_993__corn89.jpg")
    W, H = 1560, 690
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    headers = ["原始分割图", "PCA 长轴", "1×3 主轴条带", "180° 翻转匹配"]
    xs = [230, 545, 860, 1175]
    top_y = 55
    panel_size = (245, 225)
    for x, header in zip(xs, headers):
        draw_centered(d, (x, top_y, x + panel_size[0], top_y + 42), header, font(23, True))

    rows = [("查询样本", query, False), ("同ID正样本", pos, True)]
    for r, (label, item, reverse) in enumerate(rows):
        y = 115 + r * 285
        draw_centered(d, (30, y + 82, 185, y + 132), label, font(24, True), fill=(30, 30, 30))
        pid, name = item
        panels = [
            fit_contain(load_rgb(image_path(pid, name)), panel_size),
            pca_overlay(pid, name, panel_size, stripes=False),
            pca_overlay(pid, name, panel_size, stripes=True, reverse_labels=False),
            pca_overlay(pid, name, panel_size, stripes=True, reverse_labels=reverse),
        ]
        for x, panel in zip(xs, panels):
            img.paste(panel, (x, y))
            d.rectangle((x, y, x + panel_size[0], y + panel_size[1]), outline=(210, 210, 210), width=2)

    img.save(OUT / "fig_oasch_pca_alignment_cn_clean.png", quality=95)
    img.save(OUT / "fig_oasch_pca_alignment_cn_clean.pdf")


def card(pid: str, name: str, title: str, ok: bool | None, size=(210, 250)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    thumb = fit_contain(load_rgb(image_path(pid, name)), (190, 170))
    img.paste(thumb, (10, 18))
    color = (34, 150, 84) if ok else ((200, 55, 55) if ok is not None else (70, 70, 70))
    draw.rounded_rectangle((4, 4, size[0] - 4, size[1] - 4), radius=12, outline=color, width=5)
    draw_centered(draw, (8, 190, size[0] - 8, 225), title, font(20, True), fill=color)
    return img


def make_retrieval_case() -> None:
    query = ("corn89", "微信图片_20260630010108_645_993__corn89.jpg")
    hfa = [
        ("corn32", "微信图片_20260630003417_302_993__corn32.jpg", False, "R1 错误 corn32"),
        ("corn89", "微信图片_20260630010108_644_993__corn89.jpg", True, "R2 正确 corn89"),
        ("corn36", "微信图片_20260630003609_327_993__corn36.jpg", False, "R3 错误 corn36"),
    ]
    aligned = [
        ("corn89", "微信图片_20260630010108_644_993__corn89.jpg", True, "R1 正确 corn89"),
        ("corn89", "微信图片_20260630010109_646_993__corn89.jpg", True, "R2 正确 corn89"),
        ("corn89", "微信图片_20260630010107_643_993__corn89.jpg", True, "R3 正确 corn89"),
    ]
    W, H = 1500, 890
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((50, 30), "检索排序改善示例：corn89", font=font(38, True), fill=(20, 20, 20))
    img.paste(card(query[0], query[1], "查询 corn89", None, (250, 280)), (55, 245))
    d.text((90, 205), "查询样本", font=font(27, True), fill=(30, 30, 30))
    d.text((390, 165), "HFA-RW Top-3", font=font(28, True), fill=(30, 30, 30))
    d.text((390, 520), "HFA-RW + OASCH Top-3", font=font(28, True), fill=(30, 30, 30))
    for i, item in enumerate(hfa):
        pid, name, ok, title = item
        img.paste(card(pid, name, title, ok, size=(230, 260)), (390 + i * 250, 205))
    for i, item in enumerate(aligned):
        pid, name, ok, title = item
        img.paste(card(pid, name, title, ok, size=(230, 260)), (390 + i * 250, 560))
    d.rounded_rectangle((1160, 270, 1430, 735), radius=18, fill=(248, 248, 248), outline=(200, 200, 200), width=2)
    d.text((1185, 315), "该查询样本", font=font(25, True), fill=(30, 30, 30))
    d.text((1185, 352), "指标变化", font=font(25, True), fill=(30, 30, 30))
    d.text((1185, 410), "AP: 0.450 → 0.917", font=font(24), fill=(30, 30, 30))
    d.text((1185, 460), "INP: 0.400 → 0.667", font=font(24), fill=(30, 30, 30))
    d.text((1185, 520), "首个正样本:", font=font(24), fill=(30, 30, 30))
    d.text((1185, 570), "Rank-2 → Rank-1", font=font(27, True), fill=(34, 150, 84))
    d.text((1185, 635), "主要修正：", font=font(24), fill=(30, 30, 30))
    d.text((1185, 675), "颜色空间分布相似", font=font(22), fill=(70, 70, 70))
    img.save(OUT / "fig_oasch_retrieval_case_corn89_cn.png", quality=95)
    img.save(OUT / "fig_oasch_retrieval_case_corn89_cn.pdf")


def make_ablation_chart() -> None:
    stage66 = pd.read_csv(OUT.parent / "spatial_color_stage66_aligned_4090" / "corn_yoloseg_3seed_fixed_summary.tsv", sep="\t").fillna("")
    stage65 = pd.read_csv(OUT.parent / "spatial_color_stage65_gate_4090" / "corn_yoloseg_3seed_fixed_summary.tsv", sep="\t").fillna("")

    def pick(df: pd.DataFrame, variant: str, alpha: str, gate: str = "all") -> pd.Series:
        rows = df[(df["variant"].eq(variant)) & (df["alpha"].astype(str).eq(alpha)) & (df["query_gate"].astype(str).eq(gate))]
        if "candidate_topk" in rows:
            rows = rows[rows["candidate_topk"].astype(str).isin(["0.0", "0"])]
        return rows.iloc[0]

    hfa = stage66[stage66["method"].eq("HFA baseline")].iloc[0]
    rows = [
        ("HFA-RW", hfa["mAP_mean"], hfa["rank1_mean"], hfa["mINP_mean"]),
        ("固定网格\n1×3", pick(stage65, "spatial_hist_1x3", "0.2", "60")["mAP_mean"], pick(stage65, "spatial_hist_1x3", "0.2", "60")["rank1_mean"], pick(stage65, "spatial_hist_1x3", "0.2", "60")["mINP_mean"]),
        ("主轴条带\n1×3", pick(stage66, "aligned_stripe_1x3", "0.2", "40")["mAP_mean"], pick(stage66, "aligned_stripe_1x3", "0.2", "40")["rank1_mean"], pick(stage66, "aligned_stripe_1x3", "0.2", "40")["mINP_mean"]),
        ("主轴网格\n2×3", pick(stage66, "aligned_grid_2x3", "0.05", "60")["mAP_mean"], pick(stage66, "aligned_grid_2x3", "0.05", "60")["rank1_mean"], pick(stage66, "aligned_grid_2x3", "0.05", "60")["mINP_mean"]),
        ("主轴条带\n1×3+翻转", pick(stage66, "aligned_stripe_1x3_flip", "0.5")["mAP_mean"], pick(stage66, "aligned_stripe_1x3_flip", "0.5")["rank1_mean"], pick(stage66, "aligned_stripe_1x3_flip", "0.5")["mINP_mean"]),
    ]
    labels = [r[0] for r in rows]
    metrics = {
        "mAP": [float(r[1]) for r in rows],
        "Rank-1": [float(r[2]) for r in rows],
        "mINP": [float(r[3]) for r in rows],
    }
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=220)
    bar_colors = ["#8a8f98", "#9ecae1", "#a1d99b", "#fdd0a2", "#e6550d"]
    for ax, (metric, values) in zip(axes, metrics.items()):
        baseline = values[0]
        deltas = [v - baseline for v in values]
        ax.bar(range(len(labels)), deltas, color=bar_colors, edgecolor="#333333", linewidth=0.6)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ymin = min(deltas + [0.0])
        ymax = max(deltas + [0.0])
        span = max(0.4, ymax - ymin)
        top_pad = max(0.16, span * 0.18)
        bottom_pad = max(0.10, span * 0.12)
        ax.set_ylim(ymin - bottom_pad, ymax + top_pad)
        ax.set_title(f"{metric} 相对 HFA-RW 提升", fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("提升 / %", fontsize=10)
        label_offset = max(0.035, span * 0.035)
        for i, delta in enumerate(deltas):
            if delta < 0:
                label_y = delta + label_offset
                va = "bottom"
            else:
                label_y = delta + label_offset
                va = "bottom"
            ax.text(i, label_y, f"{delta:+.2f}", ha="center", va=va, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.suptitle("玉米数据集空间颜色划分消融实验", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_oasch_ablation_3seed_cn.png", bbox_inches="tight")
    fig.savefig(OUT / "fig_oasch_ablation_3seed_cn.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_flowchart()
    make_pca_alignment()
    make_pca_alignment_clean()
    make_retrieval_case()
    make_ablation_chart()
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()

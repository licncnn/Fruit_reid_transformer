from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUT = Path("outputs/analysis/paper_color_branch_visuals")
ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960")
IMG_ROOT = ROOT / "corn_visible_white/images"
MASK_ROOT = ROOT / "masks/corn_visible"


def pick(folder: str, pattern: str) -> Path:
    hits = sorted((IMG_ROOT / folder).glob(pattern))
    if not hits:
        raise FileNotFoundError((folder, pattern))
    return hits[0]


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/NotoSansSC-VF.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = font(34, True)
F_SUB = font(21)
F_HEAD = font(24, True)
F_CARD = font(20, True)
F_SMALL = font(17)
F_TINY = font(14)


def thumb(path: Path, box: tuple[int, int] = (210, 210)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(box, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", box, "white")
    canvas.paste(image, ((box[0] - image.width) // 2, (box[1] - image.height) // 2))
    return canvas


def mask_overlay(path: Path, box: tuple[int, int] = (210, 210)) -> Image.Image:
    image = Image.open(path).convert("RGB").resize(box, Image.Resampling.BILINEAR)
    mask_path = MASK_ROOT / path.parent.name / f"{path.stem}.png"
    if mask_path.exists():
        mask = np.asarray(Image.open(mask_path).convert("L").resize(box, Image.Resampling.NEAREST)) > 10
    else:
        mask = np.ones((box[1], box[0]), dtype=bool)
    arr = np.asarray(image).astype(np.float32)
    arr[mask] = 0.60 * arr[mask] + 0.40 * np.asarray([0, 175, 220], dtype=np.float32)
    edge = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150) > 0
    arr[edge] = np.asarray([255, 110, 20], dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def hist_panel(path: Path, size: tuple[int, int] = (430, 210)) -> Image.Image:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    mask_path = MASK_ROOT / path.parent.name / f"{path.stem}.png"
    if mask_path.exists():
        mask = np.asarray(Image.open(mask_path).convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 10
    else:
        mask = np.ones((224, 224), dtype=bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    channels = [
        ("L", lab[:, :, 0] / 100.0, (55, 115, 230)),
        ("a", (lab[:, :, 1] + 128.0) / 255.0, (210, 40, 70)),
        ("b", (lab[:, :, 2] + 128.0) / 255.0, (245, 165, 20)),
        ("S", hsv[:, :, 1], (45, 145, 80)),
        ("H", hsv[:, :, 0] / 360.0, (130, 70, 190)),
    ]
    panel = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(panel)
    cell = size[0] // 5
    bins = 24
    for index, (label, values, color) in enumerate(channels):
        x0 = index * cell + 10
        y0 = 38
        width = cell - 18
        height = size[1] - 58
        draw.text((x0 + 2, 8), label, fill=(35, 35, 35), font=F_TINY)
        hist, _ = np.histogram(values[mask], bins=bins, range=(0, 1))
        hist = hist.astype(np.float32)
        hist /= max(1.0, float(hist.max()))
        for bin_index, value in enumerate(hist):
            bx0 = x0 + int(bin_index * width / bins)
            bx1 = x0 + int((bin_index + 1) * width / bins) - 1
            by1 = y0 + height
            by0 = by1 - int(value * height)
            draw.rectangle([bx0, by0, bx1, by1], fill=color)
        draw.rectangle([x0, y0, x0 + width, y0 + height], outline=(185, 185, 185), width=1)
    return panel


def draw_multiline(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill, font_obj, spacing: int = 5) -> None:
    x, y = xy
    for line in text.split("\n"):
        draw.text((x, y), line, fill=fill, font=font_obj)
        y += int(font_obj.size * 1.28) + spacing


def card(
    draw: ImageDraw.ImageDraw,
    canvas: Image.Image,
    x: int,
    y: int,
    label: str,
    path: Path,
    is_match: bool,
) -> None:
    border = (36, 160, 75) if is_match else (210, 55, 55)
    fill = (247, 255, 249) if is_match else (255, 247, 247)
    draw.rounded_rectangle([x, y, x + 240, y + 300], radius=10, fill=fill, outline=border, width=5)
    draw.text((x + 14, y + 12), label, fill=(20, 20, 20), font=F_CARD)
    image = thumb(path, (205, 205))
    canvas.paste(image, (x + 18, y + 48))
    tag = "同一玉米" if is_match else "错误匹配"
    draw.text((x + 16, y + 260), tag, fill=border, font=F_SMALL)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    query = pick("corn82", "*603_993__corn82.jpg")
    hfa_items = [
        ("R1", pick("corn89", "*644_993__corn89.jpg"), False),
        ("R2", pick("corn82", "*602_993__corn82.jpg"), True),
        ("R3", pick("corn82", "*605_993__corn82.jpg"), True),
    ]
    fused_items = [
        ("R1", pick("corn82", "*602_993__corn82.jpg"), True),
        ("R3", pick("corn82", "*605_993__corn82.jpg"), True),
        ("R2", pick("corn89", "*644_993__corn89.jpg"), False),
    ]

    width, height = 1280, 1170
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)

    draw.text((40, 30), "颜色分支改善示例：玉米籽粒颜色差异", fill=(10, 10, 10), font=F_TITLE)
    draw.text(
        (42, 82),
        "查询样本为 corn82；仅 HFA-RW 时 Rank-1 错误，加入前景 Lab/HSV 颜色分布后，同 ID 样本前移。",
        fill=(70, 70, 70),
        font=F_SUB,
    )

    x0, y0 = 45, 150
    panels = [
        ("查询图像", thumb(query, (210, 210))),
        ("前景掩码", mask_overlay(query, (210, 210))),
        ("前景 Lab/HSV 直方图", hist_panel(query, (430, 210))),
    ]
    for title, image in panels:
        draw.text((x0, y0 - 38), title, fill=(30, 30, 30), font=F_HEAD)
        canvas.paste(image, (x0, y0))
        x0 += image.width + 45

    note_x, note_y = 990, 150
    draw.rounded_rectangle([note_x, note_y, note_x + 235, note_y + 210], radius=12, fill=(255, 255, 255), outline=(210, 210, 210), width=2)
    draw.text((note_x + 18, note_y + 20), "关键现象", fill=(20, 20, 20), font=F_HEAD)
    draw_multiline(
        draw,
        (note_x + 18, note_y + 70),
        "错误 Rank-1 的\n玉米粒中部偏白；\n颜色分支利用前景\n黄白分布差异辅助排序。",
        fill=(65, 65, 65),
        font_obj=F_SMALL,
    )

    row1_y = 460
    row2_y = 850
    draw.text((45, row1_y - 44), "仅使用 HFA-RW：Top-3", fill=(30, 30, 30), font=F_HEAD)
    draw.text(
        (45, row2_y - 44),
        "HFA-RW + 颜色分支：Top-3（R2/R3 为排版对调，排名编号保留原始结果）",
        fill=(30, 30, 30),
        font=F_HEAD,
    )

    start_x, gap = 75, 310
    for index, (rank, path, ok) in enumerate(hfa_items):
        card(draw, canvas, start_x + index * gap, row1_y, rank, path, ok)
    for index, (rank, path, ok) in enumerate(fused_items):
        card(draw, canvas, start_x + index * gap, row2_y, rank, path, ok)

    output_png = OUT / "corn82_color_branch_case_simplified_cn_v2.png"
    output_pdf = OUT / "corn82_color_branch_case_simplified_cn_v2.pdf"
    canvas.save(output_png, quality=95)
    canvas.save(output_pdf)
    print(output_png.resolve())
    print(output_pdf.resolve())


if __name__ == "__main__":
    main()

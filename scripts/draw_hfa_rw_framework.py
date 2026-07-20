from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(r"D:\paper_work\Thesis-SE-ZJU-LaTeX")
OUTPUT_DIR = ROOT / "figures"
FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


def add_box(ax, xy, width, height, text, facecolor, edgecolor="#34495e", fontsize=10, linewidth=1.2):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize, zorder=4)
    return patch


def add_arrow(ax, start, end, color="#34495e", dashed=False, connectionstyle="arc3", linewidth=1.25):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=linewidth,
        linestyle="--" if dashed else "-",
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=3,
        shrinkB=3,
        zorder=5,
    )
    ax.add_patch(arrow)


def add_stage(ax, xy, width, height, title, edgecolor="#7f8c8d", linewidth=1.2):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor="none",
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(x + 0.02, y + height - 0.035, title, ha="left", va="top", fontsize=11, fontweight="bold", color="#2c3e50")


def main():
    font_manager.fontManager.addfont(str(FONT_PATH))
    font_name = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig, ax = plt.subplots(figsize=(15.2, 8.8))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    blue = "#eaf2f8"
    orange = "#fdf2e9"
    green = "#eafaf1"
    gray = "#f4f6f7"
    dark = "#34495e"

    add_stage(ax, (0.25, 2.75), 14.7, 5.75, "训练阶段")
    add_stage(ax, (0.25, 0.25), 14.7, 1.95, "推理阶段：仅使用原始图像路径")

    add_box(ax, (0.55, 5.35), 1.75, 1.00, "输入果蔬图像\n尺寸调整与数据增强", gray)
    add_box(ax, (2.85, 6.75), 1.65, 0.78, "原始图像\n$x_i$", blue)
    add_box(ax, (2.85, 4.55), 1.65, 0.82, "频域高通滤波\n归一化高频响应", orange)
    add_box(ax, (4.90, 4.55), 1.75, 0.82, "图像块能量排序\nTop-$r$高频掩码", orange)
    add_box(ax, (7.05, 4.55), 1.90, 0.82, "保留高频区域\n复制为三通道输入", orange)

    add_stage(ax, (9.25, 4.05), 2.30, 3.95, "同一网络，两次前向传播", edgecolor="#5d6d7e")
    add_box(ax, (9.55, 6.55), 1.70, 0.90, "原图前向\nF($x_i$; θ)", blue)
    add_box(ax, (9.55, 4.65), 1.70, 0.90, "高频图前向\nF($x_i^{h}$; θ)", blue)
    ax.text(10.40, 6.05, "Transformer重识别网络\n参数 θ 完全共用", ha="center", va="center", fontsize=9.4, color="#2c3e50")

    add_box(ax, (11.95, 6.55), 1.55, 0.90, "主分支损失\n分类＋三元组", gray)
    add_box(ax, (11.95, 4.65), 1.55, 0.90, "高频辅助损失\n分类＋三元组", gray)
    add_box(ax, (4.75, 3.13), 1.70, 0.78, "四邻域连通性\n样本可靠性 $R_i$", green)
    add_box(ax, (7.05, 3.13), 1.90, 0.78, "批次可靠性均值\n缩放系数 $s_{hf}$", green)
    add_box(ax, (13.75, 5.45), 0.95, 1.22, "联合损失\n反向传播\n更新 θ", gray, fontsize=9.2)

    add_arrow(ax, (2.30, 5.85), (2.85, 7.14), connectionstyle="angle3,angleA=0,angleB=90")
    add_arrow(ax, (2.30, 5.85), (2.85, 4.96), connectionstyle="angle3,angleA=0,angleB=-90")
    add_arrow(ax, (4.50, 7.14), (9.55, 7.00))
    add_arrow(ax, (4.50, 4.96), (4.90, 4.96))
    add_arrow(ax, (6.65, 4.96), (7.05, 4.96))
    add_arrow(ax, (8.95, 4.96), (9.55, 5.10))
    add_arrow(ax, (11.25, 7.00), (11.95, 7.00))
    add_arrow(ax, (11.25, 5.10), (11.95, 5.10))
    add_arrow(ax, (5.78, 4.55), (5.60, 3.91))
    add_arrow(ax, (6.45, 3.52), (7.05, 3.52), color="#1e8449")
    add_arrow(ax, (8.95, 3.52), (12.72, 4.65), color="#1e8449", dashed=True, connectionstyle="angle3,angleA=0,angleB=90")
    ax.text(10.15, 3.70, "统一缩放当前批次高频损失", ha="center", va="center", fontsize=8.9, color="#1e8449")
    add_arrow(ax, (13.50, 7.00), (13.75, 6.25), connectionstyle="angle3,angleA=0,angleB=90")
    add_arrow(ax, (13.50, 5.10), (13.75, 5.80), connectionstyle="angle3,angleA=0,angleB=-90")

    add_box(ax, (1.25, 0.72), 1.80, 0.78, "测试果蔬图像", blue)
    add_box(ax, (4.15, 0.72), 2.30, 0.78, "训练完成的Transformer\n重识别网络", blue)
    add_box(ax, (7.65, 0.72), 1.80, 0.78, "身份特征", blue)
    add_box(ax, (10.65, 0.72), 2.30, 0.78, "特征距离计算\n检索排序", gray)
    add_arrow(ax, (3.05, 1.11), (4.15, 1.11))
    add_arrow(ax, (6.45, 1.11), (7.65, 1.11))
    add_arrow(ax, (9.45, 1.11), (10.65, 1.11))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / "fig_hfa_rw_framework_cn.png"
    pdf_path = OUTPUT_DIR / "fig_hfa_rw_framework_cn.pdf"
    fig.savefig(png_path, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()

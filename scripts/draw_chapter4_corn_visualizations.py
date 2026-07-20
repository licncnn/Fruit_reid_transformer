from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath

import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image

from visualize_hf_mask_removed_high import hf_views


IMAGE_ROOT = Path("data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960/box_crops")
HF_CASES = [("高可靠性", "corn49", "_404_"), ("中可靠性", "corn29", "_282_"), ("低可靠性", "corn81", "_595_")]
RETRIEVAL_CASES = [("corn36", "_325_"), ("corn89", "_647_")]


def configure_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42


def find_image(pid, token):
    matches = [path for path in (IMAGE_ROOT / pid).iterdir() if token in path.name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one image for {pid} {token}")
    return matches[0]


def square(path, size=300):
    image = Image.open(path).convert("RGB")
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def save_both(figure, output_dir, stem):
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def draw_hf(output_dir):
    figure, axes = plt.subplots(3, 5, figsize=(12.5, 7.4), constrained_layout=True)
    headers = ["原始图像", "AdaFreq式完整高频响应", "Top-$r$掩码", "HFA-RW筛选后高频", "可靠性解释"]
    for column, header in enumerate(headers):
        axes[0, column].set_title(header, fontsize=12)
    for row, (level, pid, token) in enumerate(HF_CASES):
        path = find_image(pid, token)
        views = hf_views(str(path), size=300, keep_ratio=0.5)
        panels = [views["original"], views["high"], views["mask"], views["masked"], views["mask"]]
        for column, panel in enumerate(panels):
            axes[row, column].imshow(panel)
            axes[row, column].axis("off")
        axes[row, 0].text(-0.08, 0.5, f"样本{row + 1}", transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=11)
        axes[row, 4].text(
            0.5,
            -0.06,
            f"{level}：$R_i$={views['reliability']:.3f}\n连通性 $c_i$={views['connectivity']:.3f}",
            transform=axes[row, 4].transAxes,
            ha="center",
            va="top",
            fontsize=10.5,
        )
    save_both(figure, output_dir, "fig_corn_hf_response_mask_comparison")


def resolve_path(raw):
    parsed = PurePosixPath(raw)
    pid, filename = parsed.parts[-2], parsed.parts[-1]
    exact = IMAGE_ROOT / pid / filename
    if exact.exists():
        return exact
    for token in [part for part in filename.split("_") if part.isdigit() and len(part) == 3]:
        matches = [path for path in (IMAGE_ROOT / pid).iterdir() if f"_{token}_" in path.name]
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError(raw)


def find_query(payload, pid, token):
    return next(query for query in payload["per_query"] if query["pid"] == pid and token in query["path"])


def draw_retrieval(json_dir, output_dir):
    payloads = {
        "AdaFreq": json.loads((json_dir / "adafreq_seed222.json").read_text(encoding="utf-8")),
        "HFA-RW": json.loads((json_dir / "hfa_rw_seed222.json").read_text(encoding="utf-8")),
    }
    figure, axes = plt.subplots(
        4,
        7,
        figsize=(13.8, 8.5),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [0.72, 1, 1, 1, 1, 1, 1]},
    )
    for column, header in enumerate(["查询图像", "Rank-1", "Rank-2", "Rank-3", "Rank-4", "Rank-5"], start=1):
        axes[0, column].set_title(header, fontsize=12)
    row = 0
    for case_index, (pid, token) in enumerate(RETRIEVAL_CASES, start=1):
        for method, payload in payloads.items():
            query = find_query(payload, pid, token)
            axes[row, 0].axis("off")
            axes[row, 0].text(
                0.5,
                0.5,
                f"案例{case_index}\n{method}\nAP={query['ap']:.3f}",
                transform=axes[row, 0].transAxes,
                ha="center",
                va="center",
                fontsize=10.5,
                linespacing=1.45,
            )
            axes[row, 1].imshow(square(resolve_path(query["path"])))
            axes[row, 1].axis("off")
            for column, item in enumerate(query["topk"][:5], start=2):
                axes[row, column].imshow(square(resolve_path(item["path"])))
                axes[row, column].axis("off")
                color = "#1b9e55" if item["match"] else "#d73027"
                axes[row, column].add_patch(patches.Rectangle((0, 0), 1, 1, transform=axes[row, column].transAxes, fill=False, edgecolor=color, linewidth=4))
                axes[row, column].text(0.5, -0.07, f"{item['pid']}  d={item['distance']:.3f}", transform=axes[row, column].transAxes, ha="center", va="top", fontsize=9.5)
            row += 1
    save_both(figure, output_dir, "fig_corn_adafreq_hfarw_retrieval_cases")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", type=Path, default=Path("outputs/paper_chapter4_visuals/retrieval_json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/paper_chapter4_visuals/final"))
    parser.add_argument("--paper-dir", type=Path, default=Path("D:/paper_work/Thesis-SE-ZJU-LaTeX/figures"))
    args = parser.parse_args()
    configure_fonts()
    draw_hf(args.output_dir)
    draw_retrieval(args.json_dir, args.output_dir)
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    for path in args.output_dir.glob("fig_corn_*.*"):
        (args.paper_dir / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()

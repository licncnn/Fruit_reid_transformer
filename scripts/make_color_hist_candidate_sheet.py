from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def thumb(path: str, size: tuple[int, int] = (180, 180)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (248, 248, 248))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(HFA_JSON.read_text(encoding="utf-8"))
    records = [
        {"index": item["index"], "pid": item["pid"], "path": localize(item["path"])}
        for item in data["per_query"]
    ]
    args = SimpleNamespace(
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
    features = np.stack([ccr_regions_for_record(record, args)["masked_hist"] for record in records], axis=0)
    dist = cosine_dist(features)

    rows: list[dict[str, object]] = []
    for query in data["per_query"]:
        top1 = query["topk"][0]
        if top1["match"]:
            continue
        qi = int(query["index"])
        wrong_idx = int(top1["index"])
        pos_indices = [i for i, record in enumerate(records) if record["pid"] == query["pid"] and i != qi]
        best_pos_d, best_pos_idx = min((float(dist[qi, i]), i) for i in pos_indices)
        wrong_d = float(dist[qi, wrong_idx])
        rows.append(
            {
                "query_index": qi,
                "pid": query["pid"],
                "wrong_pid": top1["pid"],
                "best_pos_index": best_pos_idx,
                "wrong_index": wrong_idx,
                "best_pos_distance": best_pos_d,
                "wrong_distance": wrong_d,
                "margin": wrong_d - best_pos_d,
                "ap": float(query["ap"]),
            }
        )
    rows.sort(key=lambda row: float(row["margin"]), reverse=True)

    f_title = font(20)
    f_text = font(14)
    cell_w = 210
    row_h = 250
    header_h = 70
    sheet = Image.new("RGB", (cell_w * 4, header_h + row_h * len(rows)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 16), "颜色直方图候选案例：HFA Rank-1 错误，但颜色距离支持同 ID", fill=(20, 20, 20), font=f_title)
    headers = ["查询", "同 ID 正样本", "HFA 错误 Rank-1", "masked_hist 距离"]
    for col, text in enumerate(headers):
        draw.text((col * cell_w + 12, 48), text, fill=(60, 60, 60), font=f_text)

    for row_idx, row in enumerate(rows):
        y = header_h + row_idx * row_h
        q = records[int(row["query_index"])]
        p = records[int(row["best_pos_index"])]
        w = records[int(row["wrong_index"])]
        for col, record in enumerate([q, p, w]):
            x = col * cell_w + 12
            sheet.paste(thumb(record["path"]), (x, y + 12))
            draw.text((x, y + 196), f"{record['pid']} idx{record['index']}", fill=(30, 30, 30), font=f_text)
        x = 3 * cell_w + 12
        draw.text((x, y + 22), f"案例 {row_idx + 1}", fill=(20, 20, 20), font=f_title)
        draw.text((x, y + 62), f"正样本距离: {row['best_pos_distance']:.4f}", fill=(40, 130, 70), font=f_text)
        draw.text((x, y + 92), f"错误距离: {row['wrong_distance']:.4f}", fill=(190, 50, 50), font=f_text)
        draw.text((x, y + 122), f"margin: {row['margin']:.4f}", fill=(20, 20, 20), font=f_text)
        draw.text((x, y + 152), f"HFA AP: {row['ap']:.3f}", fill=(70, 70, 70), font=f_text)
        draw.line((0, y, sheet.width, y), fill=(225, 225, 225), width=1)

    sheet_path = OUT / "lab_hsv_hist_candidate_sheet.png"
    tsv_path = OUT / "lab_hsv_hist_candidate_sheet.tsv"
    sheet.save(sheet_path, quality=95)
    with tsv_path.open("w", encoding="utf-8") as handle:
        handle.write("query_index\tpid\tbest_pos_index\twrong_index\twrong_pid\tbest_pos_distance\twrong_distance\tmargin\tap\n")
        for row in rows:
            handle.write(
                f"{row['query_index']}\t{row['pid']}\t{row['best_pos_index']}\t{row['wrong_index']}\t{row['wrong_pid']}\t"
                f"{row['best_pos_distance']:.8f}\t{row['wrong_distance']:.8f}\t{row['margin']:.8f}\t{row['ap']:.8f}\n"
            )
    print(sheet_path.resolve())
    print(tsv_path.resolve())


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


def find_docx() -> Path:
    base = Path(os.environ["USERPROFILE"]) / "Documents"
    candidates = [
        p
        for p in base.glob("*open_set_cleanup.docx")
        if not p.name.startswith("~$") and "backup" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError("Could not find *_open_set_cleanup.docx in Documents.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def body_children(doc: Document):
    return list(doc.element.body.iterchildren())


def is_paragraph(el) -> bool:
    return el.tag.endswith("}p")


def paragraph_text(el) -> str:
    parts = []
    for node in el.iter():
        if node.tag.endswith("}t") and node.text:
            parts.append(node.text)
    return "".join(parts)


def find_body_idx(doc: Document, prefix: str, start: int = 0) -> int:
    for idx, el in enumerate(body_children(doc)[start:], start):
        if is_paragraph(el) and paragraph_text(el).strip().startswith(prefix):
            return idx
    raise ValueError(f"Cannot find paragraph starting with {prefix!r}")


def delete_range(doc: Document, start_prefix: str, end_prefix: str) -> object:
    children = body_children(doc)
    start = find_body_idx(doc, start_prefix)
    end = find_body_idx(doc, end_prefix, start + 1)
    anchor = children[end]
    for el in children[start:end]:
        el.getparent().remove(el)
    return anchor


def move_before(doc: Document, anchor, elements) -> None:
    body = doc.element.body
    for el in elements:
        body.remove(el)
        anchor_idx = list(body.iterchildren()).index(anchor)
        body.insert(anchor_idx, el)


def set_paragraph_text(paragraph, text: str) -> None:
    for child in list(paragraph._p):
        paragraph._p.remove(child)
    paragraph.add_run(text)


def set_cell_text(cell, text: str, *, bold: bool = False, font_size: float = 7.5) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    set_paragraph_text(p, "")
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(font_size)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def format_table(table, font_size: float = 7.5) -> None:
    table.autofit = True
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(font_size)


def build_wildlife_table(doc: Document):
    methods = ["RotTrans", "AdaFreq", "HFA-NoRW", "HFA-RW"]
    metrics = ["mAP", "R1", "mINP"]
    rows = [
        ("Giraffe", [73.39, 94.38, 45.08], [66.88, 92.56, 36.87], [73.84, 94.77, 44.18], [73.37, 94.85, 44.18]),
        ("Zebra", [60.99, 85.94, 31.91], [59.40, 85.24, 30.65], [59.81, 84.90, 31.00], [61.07, 85.90, 31.87]),
        ("Seal", [23.41, 62.77, 9.41], [32.89, 76.24, 10.58], [29.02, 68.55, 10.07], [33.32, 76.91, 10.60]),
        ("ATRW", [77.23, 98.83, 48.18], [77.11, 99.24, 45.58], [76.42, 98.93, 46.50], [76.70, 98.96, 47.63]),
        ("IPanda50", [51.13, 93.81, 15.10], [49.04, 94.22, 14.26], [51.39, 94.21, 14.52], [51.20, 93.74, 14.97]),
    ]
    table = doc.add_table(rows=2 + len(rows), cols=1 + len(methods) * len(metrics))
    table.style = "Table Grid"

    set_cell_text(table.cell(0, 0), "Dataset", bold=True, font_size=7.5)
    set_cell_text(table.cell(1, 0), "", bold=True, font_size=7.5)

    col = 1
    for method in methods:
        merged = table.cell(0, col).merge(table.cell(0, col + 2))
        set_cell_text(merged, method, bold=True, font_size=7.5)
        for metric_idx, metric in enumerate(metrics):
            set_cell_text(table.cell(1, col + metric_idx), metric, bold=True, font_size=7.5)
        col += 3

    for row_idx, item in enumerate(rows, 2):
        dataset = item[0]
        values_by_method = item[1:]
        set_cell_text(table.cell(row_idx, 0), dataset, bold=True, font_size=7.5)
        metric_best = []
        for metric_idx in range(3):
            metric_best.append(max(values[metric_idx] for values in values_by_method))
        col = 1
        for values in values_by_method:
            for metric_idx, value in enumerate(values):
                is_best = abs(value - metric_best[metric_idx]) < 1e-9
                set_cell_text(table.cell(row_idx, col), f"{value:.2f}", bold=is_best, font_size=7.5)
                col += 1

    format_table(table, 7.5)
    return table


def replace_text_prefix(doc: Document, prefix: str, new_text: str) -> None:
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            set_paragraph_text(p, new_text)
            return


def main() -> None:
    target = find_docx()
    backup = target.with_name(target.stem + f"_backup_wildlife_table_{datetime.now():%Y%m%d_%H%M%S}" + target.suffix)
    shutil.copy2(target, backup)

    doc = Document(target)

    # Update summary/protocol wording.
    if doc.tables:
        for row in doc.tables[0].rows:
            if row.cells[0].text.strip().startswith("Wildlife"):
                set_cell_text(row.cells[0], "Wildlife five-dataset comparison", bold=True, font_size=9)
                set_cell_text(
                    row.cells[1],
                    "Giraffe/Zebra/Seal 支持高频细节建模；ATRW/IPanda 展示边界场景，说明 HFA-RW 不是无条件涨点。",
                    font_size=9,
                )
        for row in doc.tables[4].rows:
            if row.cells[0].text.strip().startswith("Wildlife"):
                set_cell_text(row.cells[0], "Wildlife", bold=True, font_size=9)
                set_cell_text(row.cells[1], "Giraffe / Zebra / Seal / ATRW / IPanda50。", font_size=9)
                set_cell_text(
                    row.cells[2],
                    "公共跨物种 open-set / self-removal 验证，观察高频可靠性在纹理型与结构型数据集上的收益边界。",
                    font_size=9,
                )

    anchor = delete_range(doc, "4.3 Wildlife", "4.5 Apple")

    new_elements = []
    p = doc.add_paragraph("4.3 Wildlife 五数据集横向对比")
    new_elements.append(p._element)
    p = doc.add_paragraph("表 8  Wildlife 五数据集横向对比（mAP / R1 / mINP）")
    new_elements.append(p._element)
    table = build_wildlife_table(doc)
    new_elements.append(table._element)
    p = doc.add_paragraph(
        "说明：该表参照 AdaFreq 论文的横向排列表格，只列多 seed 均值以便比较；完整 mean±std 结果保留在实验记录中。"
        "Giraffe、Zebra 和 Seal 更依赖纹理/斑点/条纹等高频细节，ATRW 与 IPanda50 更偏结构或边界型场景，因此用于展示方法边界。"
    )
    new_elements.append(p._element)
    p = doc.add_paragraph(
        "结论：HFA-RW 在 Zebra 和 Seal 上取得最优或接近最优结果，说明可靠性加权对纹理型野生动物数据更有效；"
        "在 Giraffe、ATRW 和 IPanda50 上，RotTrans 或 HFA-NoRW 仍有优势，说明本文方法不是简单的通用涨点，而是更适合高频细节稳定且具有身份区分度的场景。"
    )
    new_elements.append(p._element)
    p = doc.add_paragraph(
        "与 AdaFreq 原论文的数值不直接横向比较：本文基于当前代码和统一 self-removal / open-set 协议重新构建评估，因此该表主要用于本文协议下的方法间相对比较。"
    )
    new_elements.append(p._element)

    move_before(doc, anchor, new_elements)

    # Renumber following sections/tables after deleting the old Wildlife subsections.
    replace_text_prefix(doc, "4.5 Apple", "4.4 Apple 边界分析")
    replace_text_prefix(doc, "表 11  Apple", "表 9  Apple normal 三种子 epoch20 结果")
    replace_text_prefix(doc, "4.6 补充探索", "4.5 补充探索：learnable α / ARF-MC 与 RC-AdaFreq")
    replace_text_prefix(doc, "表 12  Wogan", "表 10  Wogan 3train/rest-query 推理融合补充实验")
    replace_text_prefix(doc, "表 13  高频", "表 11  高频可视化图的阅读方式")

    replace_text_prefix(
        doc,
        "• Wildlife Zebra / Seal",
        "• Wildlife 五数据集横向表明，HFA-RW 在纹理型 Zebra/Seal 上更有优势，在 Giraffe/ATRW/IPanda50 上体现出方法边界。",
    )
    replace_text_prefix(
        doc,
        "本阶段的主要发现是",
        "本阶段的主要发现是：果蔬个体重识别确实需要高频细节，但高频监督本身不稳定。单纯加入高频分支能够带来明显增益，但高频强不等于身份相关。本文提出的 HFA-RW 通过高频 mask 的面积和连通性估计可靠性，并动态缩放高频辅助损失，使高频监督从“可能带偏训练”的不稳定因素变成“可控的辅助信号”。实验上，Wogan ID-disjoint self-removal 与 registered-gallery 协议说明高频辅助学习具备未见 ID 泛化和实际登记检索价值；Wildlife 五数据集表明该机制在 Zebra/Seal 等纹理型数据上更有效，同时在 Giraffe、ATRW、IPanda50 和 Apple 上呈现边界，不能夸大为所有数据集必然提升。",
    )

    try:
        doc.save(target)
        saved = target
    except PermissionError:
        saved = target.with_name(target.stem + "_wildlife5.docx")
        doc.save(saved)

    print(f"backup={backup}")
    print(f"saved={saved}")


if __name__ == "__main__":
    main()

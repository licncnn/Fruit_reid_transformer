from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


DOC_PREFIX = "中期汇报_高频可靠性加权果蔬重识别_论文格式公式版"


def find_docx() -> Path:
    docs = Path.home() / "Documents"
    preferred = [
        docs / f"{DOC_PREFIX}_open_set_cleanup_wildlife5.docx",
        docs / f"{DOC_PREFIX}_open_set_cleanup.docx",
    ]
    for path in preferred:
        if path.exists() and not path.name.startswith("~$"):
            return path
    candidates = [
        p
        for p in docs.glob("*open_set_cleanup*.docx")
        if not p.name.startswith("~$") and "backup" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError("No open_set_cleanup docx found in Documents.")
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


def find_anchor(doc: Document):
    for el in body_children(doc):
        if is_paragraph(el):
            text = paragraph_text(el).strip()
            if text.startswith("4.4 Apple") or text.startswith("4.5 Apple"):
                return el
    raise ValueError("Could not find Apple section anchor.")


def remove_existing_insert(doc: Document) -> None:
    children = body_children(doc)
    start = None
    end = None
    for idx, el in enumerate(children):
        if is_paragraph(el) and paragraph_text(el).strip().startswith("表 8-1 HFA-RW"):
            start = idx
            break
    if start is None:
        return
    for idx in range(start + 1, len(children)):
        el = children[idx]
        if is_paragraph(el):
            text = paragraph_text(el).strip()
            if text.startswith("4.4 Apple") or text.startswith("4.5 Apple"):
                end = idx
                break
    if end is None:
        raise ValueError("Found existing stability tables but could not find Apple section end anchor.")
    for el in children[start:end]:
        el.getparent().remove(el)


def set_run_font(run, size: float = 9, bold: bool = False) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_paragraph_text(paragraph, text: str, size: float = 9, bold: bool = False) -> None:
    for child in list(paragraph._p):
        paragraph._p.remove(child)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold)


def set_cell_text(cell, text: str, size: float = 7.5, bold: bool = False) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    set_paragraph_text(p, text, size=size, bold=bold)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_paragraph(doc: Document, text: str, size: float = 9, bold: bool = False):
    p = doc.add_paragraph()
    set_paragraph_text(p, text, size=size, bold=bold)
    return p


def format_table(table, size: float = 7.5) -> None:
    table.autofit = True
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    set_run_font(run, size=size, bold=bool(run.bold))


def build_delta_table(doc: Document):
    headers = [
        "数据集",
        "HFA-RW 相比 HFA-NoRW\nΔmAP / ΔR1 / ΔmINP",
        "最优 mAP",
        "HFA-RW mAP 差距",
        "最优 R1",
        "HFA-RW R1 差距",
        "说明",
    ]
    rows = [
        ["Giraffe", "-0.47 / +0.08 / +0.00", "HFA-NoRW 73.84", "0.47", "HFA-RW 94.85", "0.00", "R1 最优，mAP 略低"],
        ["Zebra", "+1.26 / +1.00 / +0.87", "HFA-RW 61.07", "0.00", "RotTrans 85.94", "0.04", "纹理型正例"],
        ["Seal", "+4.30 / +8.36 / +0.53", "HFA-RW 33.32", "0.00", "HFA-RW 76.91", "0.00", "强正例，提升最大"],
        ["ATRW", "+0.28 / +0.03 / +1.13", "RotTrans 77.23", "0.53", "AdaFreq 99.24", "0.28", "接近最优，mINP 改善"],
        ["IPanda50", "-0.19 / -0.47 / +0.45", "HFA-NoRW 51.39", "0.19", "AdaFreq 94.22", "0.48", "边界场景，mINP 改善"],
        ["平均", "+1.04 / +1.80 / +0.60", "-", "0.24", "-", "0.16", "跨数据集均值仅作辅助"],
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for col, header in enumerate(headers):
        set_cell_text(table.cell(0, col), header, size=7.2, bold=True)
    for r, row in enumerate(rows, 1):
        for c, value in enumerate(row):
            set_cell_text(table.cell(r, c), value, size=7.2, bold=(c == 0))
    format_table(table, size=7.2)
    return table


def build_stability_table(doc: Document):
    headers = ["数据集", "指标", "HFA-NoRW", "HFA-RW", "均值变化", "标准差变化", "标准差下降比例"]
    rows = [
        ["Zebra", "mAP", "60.41±1.28", "61.16±0.22", "+0.75", "1.28→0.22", "82.8%"],
        ["Zebra", "R1", "85.56±1.09", "85.97±0.34", "+0.41", "1.09→0.34", "68.8%"],
        ["Zebra", "mINP", "31.36±0.76", "31.95±0.15", "+0.59", "0.76→0.15", "80.3%"],
        ["Seal", "mAP", "27.64±5.31", "31.94±2.42", "+4.30", "5.31→2.42", "54.4%"],
        ["Seal", "R1", "67.92±11.47", "75.89±1.80", "+7.97", "11.47→1.80", "84.3%"],
        ["Seal", "mINP", "9.86±0.60", "10.38±0.35", "+0.52", "0.60→0.35", "41.7%"],
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for col, header in enumerate(headers):
        set_cell_text(table.cell(0, col), header, size=7.5, bold=True)
    for r, row in enumerate(rows, 1):
        for c, value in enumerate(row):
            set_cell_text(table.cell(r, c), value, size=7.5, bold=(c in (0, 1)))
    format_table(table, size=7.5)
    return table


def build_summary_table(doc: Document):
    headers = ["证据项", "数值", "可以支撑的论文表述"]
    rows = [
        ["接近最优 mAP", "HFA-RW 距各数据集最优 mAP 平均差距 0.24", "整体接近最优，但不宣称所有数据集最优"],
        ["接近最优 Rank-1", "HFA-RW 距各数据集最优 R1 平均差距 0.16", "首位检索性能整体稳定"],
        ["纹理型数据收益", "Zebra/Seal 平均 ΔmAP = +2.78", "高频身份线索明显时，可靠性加权更有效"],
        ["边界型数据表现", "Giraffe/ATRW/IPanda50 平均 ΔmAP = -0.13", "结构/边界型场景中收益有限，应作为方法边界"],
        ["Zebra 稳定性", "mAP std 1.28→0.22，mINP std 0.76→0.15", "可靠性加权降低随机种子波动"],
        ["Seal 稳定性", "R1 std 11.47→1.80，mAP std 5.31→2.42", "复杂斑点/皮肤纹理场景下稳定性提升最明显"],
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for col, header in enumerate(headers):
        set_cell_text(table.cell(0, col), header, size=7.8, bold=True)
    for r, row in enumerate(rows, 1):
        for c, value in enumerate(row):
            set_cell_text(table.cell(r, c), value, size=7.8, bold=(c == 0))
    format_table(table, size=7.8)
    return table


def move_before(doc: Document, anchor, elements) -> None:
    body = doc.element.body
    for el in elements:
        body.remove(el)
        anchor_idx = list(body.iterchildren()).index(anchor)
        body.insert(anchor_idx, el)


def main() -> None:
    source = find_docx()
    backup = source.with_name(source.stem + f"_backup_stability_{datetime.now():%Y%m%d_%H%M%S}" + source.suffix)
    output = source.with_name(source.stem + "_stability.docx")
    shutil.copy2(source, backup)

    doc = Document(str(source))
    remove_existing_insert(doc)
    anchor = find_anchor(doc)

    elements = []
    elements.append(add_paragraph(doc, "表 8-1 HFA-RW 与 HFA-NoRW 及各数据集最优结果的差距分析", bold=True)._element)
    elements.append(build_delta_table(doc)._element)
    elements.append(
        add_paragraph(
            doc,
            "说明：Δ 表示 HFA-RW 减去 HFA-NoRW。该表显示 HFA-RW 在 Zebra 和 Seal 上取得明确提升；"
            "在 Giraffe、ATRW 和 IPanda50 上未必取得 mAP 最优，但与最优方法差距较小，且 mINP 在 ATRW/IPanda50 上优于 HFA-NoRW。",
        )._element
    )
    elements.append(add_paragraph(doc, "表 8-2 Zebra / Seal 五随机种子稳定性对比", bold=True)._element)
    elements.append(build_stability_table(doc)._element)
    elements.append(
        add_paragraph(
            doc,
            "说明：Zebra 和 Seal 是高频纹理身份线索较明显的数据集。HFA-RW 不仅提高均值，"
            "还显著降低 mAP、Rank-1 和 mINP 的标准差，说明可靠性加权能够缓解普通高频辅助分支的训练波动。",
        )._element
    )
    elements.append(add_paragraph(doc, "表 8-3 Wildlife 稳定性与适用边界摘要", bold=True)._element)
    elements.append(build_summary_table(doc)._element)
    elements.append(
        add_paragraph(
            doc,
            "因此，Wildlife 实验应表述为：HFA-RW 在纹理型、斑点型且高频细节具有身份区分度的数据集上更有效，"
            "并能降低随机种子波动；在更依赖结构、姿态或黑白边界的数据集上，其收益有限但整体接近最优，体现出方法的适用边界。",
        )._element
    )

    move_before(doc, anchor, elements)
    doc.save(str(output))
    print(f"source={source}")
    print(f"backup={backup}")
    print(f"saved={output}")


if __name__ == "__main__":
    main()

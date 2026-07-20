from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


def find_docx() -> Path:
    docs = Path.home() / "Documents"
    candidates = [
        p
        for p in docs.glob("*open_set_cleanup_wildlife5_stability.docx")
        if not p.name.startswith("~$")
    ]
    if not candidates:
        candidates = [
            p
            for p in docs.glob("*open_set_cleanup_wildlife5*.docx")
            if not p.name.startswith("~$") and "backup" not in p.name.lower()
        ]
    if not candidates:
        raise FileNotFoundError("Could not find wildlife5 stability docx in Documents.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def set_run_font(run, size: float = 8.0, bold: bool = False) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_paragraph_text(paragraph, text: str, size: float = 9.0, bold: bool = False) -> None:
    for child in list(paragraph._p):
        paragraph._p.remove(child)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold)


def set_cell_text(cell, text: str, size: float = 8.0, bold: bool = False) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    paragraph = cell.paragraphs[0]
    set_paragraph_text(paragraph, text, size=size, bold=bold)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def format_table(table, size: float = 8.0) -> None:
    table.autofit = True
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=size, bold=bool(run.bold))


def build_seal_four_method_table(doc: Document):
    headers = ["Method", "mAP±std", "Rank-1±std", "稳定性说明"]
    rows = [
        ["RotTrans", "22.92±1.09", "58.26±2.88", "结构基线，均值较低，波动较小"],
        ["AdaFreq", "32.78±4.80", "75.26±6.82", "高频专家均值较高，但随机种子波动明显"],
        ["HFA-NoRW", "27.64±5.31", "67.92±11.47", "直接加入高频辅助后，波动最大"],
        ["HFA-RW", "31.94±2.42", "75.89±1.80", "均值接近 AdaFreq，同时显著降低方差"],
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for col, header in enumerate(headers):
        set_cell_text(table.cell(0, col), header, size=8.0, bold=True)
    for row_idx, row in enumerate(rows, 1):
        for col_idx, value in enumerate(row):
            set_cell_text(table.cell(row_idx, col_idx), value, size=8.0, bold=(col_idx == 0))
    format_table(table, 8.0)
    return table


def replace_table_after_caption(doc: Document, caption_prefix: str, new_table) -> None:
    body = doc.element.body
    children = list(body.iterchildren())
    caption_idx = None
    for idx, el in enumerate(children):
        if el.tag.endswith("}p"):
            text = "".join(node.text or "" for node in el.iter() if node.tag.endswith("}t")).strip()
            if text.startswith(caption_prefix):
                caption_idx = idx
                break
    if caption_idx is None:
        raise ValueError(f"Caption not found: {caption_prefix}")
    old_table = None
    for el in children[caption_idx + 1 :]:
        if el.tag.endswith("}tbl"):
            old_table = el
            break
        if el.tag.endswith("}p"):
            text = "".join(node.text or "" for node in el.iter() if node.tag.endswith("}t")).strip()
            if text.startswith("表 "):
                break
    if old_table is None:
        raise ValueError(f"Table after caption not found: {caption_prefix}")
    old_table.addnext(new_table._element)
    old_table.getparent().remove(old_table)


def replace_paragraph(doc: Document, prefix: str, text: str) -> None:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(prefix):
            set_paragraph_text(paragraph, text, size=9.0)
            return
    raise ValueError(f"Paragraph not found: {prefix}")


def replace_table8_3_rows(doc: Document) -> None:
    target = None
    for table in doc.tables:
        if not table.rows:
            continue
        header = [cell.text.strip() for cell in table.rows[0].cells]
        if header[:3] == ["证据项", "数值", "可以支撑的论文表述"]:
            target = table
            break
    if target is None:
        raise ValueError("Could not find summary table 8-3.")

    updates = {
        "Zebra 稳定性": [
            "Zebra 稳定性",
            "HFA-NoRW→HFA-RW：mAP std 1.28→0.22，Rank-1 std 1.09→0.34",
            "在条纹型数据上，可靠性加权降低高频辅助分支的随机种子波动",
        ],
        "Seal 稳定性": [
            "Seal 四方法稳定性",
            "HFA-RW mAP std 2.42，低于 AdaFreq 4.80 和 HFA-NoRW 5.31；Rank-1 std 1.80，为四方法最低",
            "说明方差下降不是所有方法共有现象，而是 reliability weighting 对高频监督波动的抑制",
        ],
    }
    for row in target.rows[1:]:
        key = row.cells[0].text.strip()
        if key in updates:
            for col_idx, value in enumerate(updates[key]):
                set_cell_text(row.cells[col_idx], value, size=7.8, bold=(col_idx == 0))
    format_table(target, 7.8)


def main() -> None:
    source = find_docx()
    backup = source.with_name(source.stem + f"_backup_table8_2_{datetime.now():%Y%m%d_%H%M%S}" + source.suffix)
    output = source.with_name(source.stem + "_fourmethod.docx")
    shutil.copy2(source, backup)

    doc = Document(str(source))
    new_table = build_seal_four_method_table(doc)
    replace_table_after_caption(doc, "表 8-2", new_table)
    replace_paragraph(
        doc,
        "表 8-2",
        "表 8-2 Seal 五随机种子四方法稳定性对比（mAP / Rank-1）",
    )
    replace_paragraph(
        doc,
        "说明：Zebra 和 Seal",
        "说明：Seal 是高频斑点与皮肤纹理较明显的数据集，因此该表进一步加入 RotTrans 和 AdaFreq，"
        "用于回答“是否所有方法方差都一样”的问题。可以看到，HFA-RW 的 mAP 标准差为 2.42，"
        "低于 AdaFreq 的 4.80 和 HFA-NoRW 的 5.31；Rank-1 标准差为 1.80，为四种方法中最低。"
        "这说明可靠性加权不是简单提高均值，而是能够抑制普通高频辅助或高频专家带来的训练波动。"
        "Zebra 上 HFA-NoRW→HFA-RW 的 5Seed 结果仍作为补充证据：mAP std 由 1.28 降至 0.22，"
        "Rank-1 std 由 1.09 降至 0.34。",
    )
    replace_table8_3_rows(doc)
    doc.save(str(output))
    print(f"source={source}")
    print(f"backup={backup}")
    print(f"saved={output}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


def find_source() -> Path:
    docs = Path.home() / "Documents"
    preferred = docs / "中期汇报_高频可靠性加权果蔬重识别_论文格式公式版_open_set_cleanup_wildlife5_stability_fourmethod.docx"
    if preferred.exists():
        return preferred
    candidates = [p for p in docs.glob("*wildlife5_stability*.docx") if not p.name.startswith("~$")]
    if not candidates:
        raise FileNotFoundError("No wildlife5 stability docx found.")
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


def add_paragraph(doc: Document, text: str, size: float = 9.0, bold: bool = False):
    p = doc.add_paragraph()
    set_paragraph_text(p, text, size=size, bold=bold)
    return p


def set_cell_text(cell, text: str, size: float = 7.3, bold: bool = False) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    paragraph = cell.paragraphs[0]
    set_paragraph_text(paragraph, text, size=size, bold=bold)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def format_table(table, size: float = 7.3) -> None:
    table.autofit = True
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=size, bold=bool(run.bold))


def make_stability_table(doc: Document, rows):
    headers = ["Method", "n", "seeds", "mAP±std", "Rank-1±std", "稳定性说明"]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for col, header in enumerate(headers):
        set_cell_text(table.cell(0, col), header, size=7.3, bold=True)
    for row_idx, row in enumerate(rows, 1):
        for col_idx, value in enumerate(row):
            set_cell_text(table.cell(row_idx, col_idx), value, size=7.3, bold=(col_idx == 0))
    format_table(table, size=7.3)
    return table


def body_children(doc: Document):
    return list(doc.element.body.iterchildren())


def paragraph_text(el) -> str:
    return "".join(node.text or "" for node in el.iter() if node.tag.endswith("}t"))


def find_paragraph_element(doc: Document, prefix: str):
    for el in body_children(doc):
        if el.tag.endswith("}p") and paragraph_text(el).strip().startswith(prefix):
            return el
    raise ValueError(f"Paragraph not found: {prefix}")


def replace_table_after_caption(doc: Document, caption_prefix: str, new_table) -> None:
    body = doc.element.body
    children = body_children(doc)
    caption_idx = None
    for idx, el in enumerate(children):
        if el.tag.endswith("}p") and paragraph_text(el).strip().startswith(caption_prefix):
            caption_idx = idx
            break
    if caption_idx is None:
        raise ValueError(f"Caption not found: {caption_prefix}")
    old_table = None
    for el in children[caption_idx + 1 :]:
        if el.tag.endswith("}tbl"):
            old_table = el
            break
        if el.tag.endswith("}p") and paragraph_text(el).strip().startswith("表 "):
            break
    if old_table is None:
        raise ValueError(f"Table after caption not found: {caption_prefix}")
    old_table.addnext(new_table._element)
    old_table.getparent().remove(old_table)


def replace_paragraph(doc: Document, prefix: str, text: str, bold: bool = False) -> None:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(prefix):
            set_paragraph_text(paragraph, text, size=9.0, bold=bold)
            return
    raise ValueError(f"Paragraph not found: {prefix}")


def move_before(doc: Document, anchor, elements) -> None:
    body = doc.element.body
    for el in elements:
        body.remove(el)
        anchor_idx = list(body.iterchildren()).index(anchor)
        body.insert(anchor_idx, el)


def update_summary_table(doc: Document) -> None:
    target = None
    for table in doc.tables:
        if table.rows and [c.text.strip() for c in table.rows[0].cells[:3]] == ["证据项", "数值", "可以支撑的论文表述"]:
            target = table
            break
    if target is None:
        return
    for row in target.rows[1:]:
        key = row.cells[0].text.strip()
        if key.startswith("Zebra"):
            values = [
                "Zebra 稳定性",
                "HFA-RW mAP std 0.22，低于 RotTrans 0.88、HFA-NoRW 1.28；Rank-1 std 0.34，也低于 RotTrans 0.94、HFA-NoRW 1.09",
                "条纹型数据上，可靠性加权同时提高均值并降低高频辅助分支波动",
            ]
        elif key.startswith("Seal"):
            values = [
                "Seal 稳定性",
                "HFA-RW mAP std 2.42，低于 AdaFreq 4.80 和 HFA-NoRW 5.31；Rank-1 std 1.80，为四方法最低",
                "斑点/皮肤纹理场景下，reliability weighting 对高频监督波动有抑制作用",
            ]
        else:
            continue
        for col_idx, value in enumerate(values):
            set_cell_text(row.cells[col_idx], value, size=7.8, bold=(col_idx == 0))
    format_table(target, size=7.8)


def main() -> None:
    source = find_source()
    backup = source.with_name(source.stem + f"_backup_zebra_seal_{datetime.now():%Y%m%d_%H%M%S}" + source.suffix)
    output = source.with_name(source.stem + "_zebra_seal.docx")
    shutil.copy2(source, backup)

    doc = Document(str(source))

    zebra_rows = [
        ["RotTrans", "3", "1234/2027/3407", "60.42±0.88", "85.34±0.94", "结构基线，波动中等"],
        ["AdaFreq", "3", "1234/2027/3407", "59.23±0.04", "85.32±0.39", "高频专家在该划分下方差很低，但均值低于 HFA-RW"],
        ["HFA-NoRW", "5", "1234/2027/3407/42/777", "60.41±1.28", "85.56±1.09", "直接高频辅助带来较大波动"],
        ["HFA-RW", "5", "1234/2027/3407/42/777", "61.16±0.22", "85.97±0.34", "均值最高，同时显著降低方差"],
    ]
    seal_rows = [
        ["RotTrans", "3", "1234/2027/3407", "22.92±1.09", "58.26±2.88", "结构基线，均值较低"],
        ["AdaFreq", "3", "1234/2027/3407", "32.78±4.80", "75.26±6.82", "高频专家均值较高，但随机种子波动明显"],
        ["HFA-NoRW", "5", "1234/2027/3407/42/777", "27.64±5.31", "67.92±11.47", "直接加入高频辅助后波动最大"],
        ["HFA-RW", "5", "1234/2027/3407/42/777", "31.94±2.42", "75.89±1.80", "均值接近 AdaFreq，同时显著降低方差"],
    ]

    zebra_table = make_stability_table(doc, zebra_rows)
    replace_table_after_caption(doc, "表 8-2", zebra_table)
    replace_paragraph(doc, "表 8-2", "表 8-2 Zebra 多随机种子稳定性对比（mAP / Rank-1）", bold=True)
    replace_paragraph(
        doc,
        "说明：Seal 是高频",
        "说明：Zebra 是条纹高频身份线索非常明显的数据集。该表补充 RotTrans 和 AdaFreq 后可以看出，"
        "HFA-RW 在 mAP 和 Rank-1 上取得最高均值，同时 mAP 标准差低于 RotTrans 和 HFA-NoRW。"
        "需要说明的是，当前已完成的 RotTrans/AdaFreq 为 3 seeds，HFA-NoRW/HFA-RW 为 5 seeds，"
        "因此表中显式列出 n 和 seeds，避免将不同数量的随机种子混写为同一协议。",
    )

    anchor = find_paragraph_element(doc, "表 8-3")
    seal_caption = add_paragraph(doc, "表 8-3 Seal 多随机种子稳定性对比（mAP / Rank-1）", bold=True)
    seal_table = make_stability_table(doc, seal_rows)
    seal_note = add_paragraph(
        doc,
        "说明：Seal 是斑点和皮肤纹理较明显的数据集。相比 AdaFreq 和 HFA-NoRW，HFA-RW 的 mAP 标准差更低，"
        "Rank-1 标准差最低，说明可靠性加权不是所有方法共有的方差变化，而是对高频监督不稳定性的抑制。"
        "同样地，表中保留 n 和 seeds 用于说明每组结果对应的随机种子数量。",
    )
    move_before(doc, anchor, [seal_caption._element, seal_table._element, seal_note._element])

    replace_paragraph(doc, "表 8-3 Wildlife", "表 8-4 Wildlife 稳定性与适用边界摘要", bold=True)
    update_summary_table(doc)

    doc.save(str(output))
    print(f"source={source}")
    print(f"backup={backup}")
    print(f"saved={output}")


if __name__ == "__main__":
    main()

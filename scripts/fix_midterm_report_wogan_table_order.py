from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph


def find_report() -> Path:
    files = sorted((Path.home() / "Documents").glob("*.docx"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files:
        if "backup" not in path.stem.lower():
            return path
    raise FileNotFoundError("No report docx found")


def block_element(block):
    if isinstance(block, Paragraph):
        return block._p
    if isinstance(block, Table):
        return block._tbl
    raise TypeError(type(block))


def insert_paragraph_after(block, text: str, style: str | None = None):
    new_p = OxmlElement("w:p")
    block_element(block).addnext(new_p)
    para = Paragraph(new_p, block._parent)
    if style:
        para.style = style
    para.add_run(text)
    return para


def insert_table_after(block, rows):
    tmp = block._parent.add_table(rows=1, cols=len(rows[0]), width=Inches(6.5))
    tmp.style = "Table Grid"
    for _ in range(len(rows) - 1):
        tmp.add_row()
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = tmp.cell(r_idx, c_idx)
            cell.text = str(value)
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in para.runs:
                    run.font.size = Pt(9)
                    if r_idx == 0:
                        run.bold = True
    tbl = tmp._tbl
    block_element(block).addnext(tbl)
    return Table(tbl, block._parent)


def remove_inserted_wogan_block(doc: Document):
    for paragraph in list(doc.paragraphs):
        if "表 9-1  Wogan 三种 open-set / registered-gallery 协议 3Seed 结果" in paragraph.text:
            paragraph._element.getparent().remove(paragraph._element)
        elif paragraph.text.startswith("补充说明：ID-disjoint self-removal"):
            paragraph._element.getparent().remove(paragraph._element)

    for table in list(doc.tables):
        if not table.rows:
            continue
        headers = [cell.text.strip() for cell in table.rows[0].cells]
        first_row = [cell.text.strip() for cell in table.rows[1].cells] if len(table.rows) > 1 else []
        if headers[:5] == ["协议", "方法", "mAP", "Rank-1", "mINP"] and first_row and "ID-disjoint self-removal" in first_row[0]:
            table._element.getparent().remove(table._element)


def find_original_wogan_open_table(doc: Document):
    for table in doc.tables:
        if len(table.rows) < 5 or len(table.columns) != 4:
            continue
        header = [cell.text.strip() for cell in table.rows[0].cells]
        row1 = [cell.text.strip() for cell in table.rows[1].cells]
        if header == ["方法", "mAP", "Rank-1", "mINP"] and row1 and row1[0] == "RotTrans" and "92.72" in row1[1]:
            return table
    raise ValueError("Original Wogan open-set table not found")


def main():
    path = find_report()
    doc = Document(path)
    remove_inserted_wogan_block(doc)

    rows = [
        ["协议", "方法", "mAP", "Rank-1", "mINP"],
        ["ID-disjoint self-removal\nseeds: 1234 / 2027 / 777", "RotTrans", "91.20 ± 2.15", "96.99 ± 0.40", "77.88 ± 3.31"],
        ["ID-disjoint self-removal\nseeds: 1234 / 2027 / 777", "AdaFreq", "68.69 ± 10.51", "81.48 ± 9.93", "45.56 ± 11.33"],
        ["ID-disjoint self-removal\nseeds: 1234 / 2027 / 777", "HFA-NoRW", "92.81 ± 0.66", "98.84 ± 0.40", "80.88 ± 2.17"],
        ["ID-disjoint self-removal\nseeds: 1234 / 2027 / 777", "HFA-RW", "94.00 ± 0.64", "98.84 ± 1.06", "83.60 ± 0.66"],
        ["1gallery/rest-query\nseeds: 2027 / 777 / 1234", "RotTrans", "94.53 ± 3.19", "89.97 ± 5.53", "94.53 ± 3.19"],
        ["1gallery/rest-query\nseeds: 2027 / 777 / 1234", "AdaFreq", "82.00 ± 7.85", "71.00 ± 11.10", "82.00 ± 7.85"],
        ["1gallery/rest-query\nseeds: 2027 / 777 / 1234", "HFA-NoRW", "96.61 ± 0.36", "93.77 ± 0.47", "96.61 ± 0.36"],
        ["1gallery/rest-query\nseeds: 2027 / 777 / 1234", "HFA-RW", "96.66 ± 0.75", "93.77 ± 1.69", "96.66 ± 0.75"],
        ["2gallery/rest-query\nseeds: 1234 / 777 / 2027", "RotTrans", "92.38 ± 2.59", "93.46 ± 2.47", "88.36 ± 3.57"],
        ["2gallery/rest-query\nseeds: 1234 / 777 / 2027", "AdaFreq", "74.79 ± 10.24", "72.55 ± 11.56", "66.98 ± 13.07"],
        ["2gallery/rest-query\nseeds: 1234 / 777 / 2027", "HFA-NoRW", "95.43 ± 1.24", "97.71 ± 1.50", "92.16 ± 1.54"],
        ["2gallery/rest-query\nseeds: 1234 / 777 / 2027", "HFA-RW", "95.91 ± 0.68", "97.39 ± 0.57", "93.29 ± 0.87"],
    ]
    explanation = (
        "补充说明：ID-disjoint self-removal 中，HFA-RW 相比 HFA-NoRW 的 mAP 提升为 +0.19 / +1.05 / +2.34，平均 +1.19。"
        "1gallery/rest-query 中变化为 +0.68 / +0.14 / -0.68，平均 +0.05，只能表述为基本持平、略高。"
        "2gallery/rest-query 中变化为 +1.04 / +0.48 / -0.08，平均 +0.48，属于小幅提升。"
    )

    anchor = find_original_wogan_open_table(doc)
    caption = insert_paragraph_after(anchor, "表 9-1  Wogan 三种 open-set / registered-gallery 协议 3Seed 结果", "Caption")
    table = insert_table_after(caption, rows)
    insert_paragraph_after(table, explanation)

    doc.save(path)
    print(path)


if __name__ == "__main__":
    main()

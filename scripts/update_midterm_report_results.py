from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.shared import Inches
from docx.table import Table
from docx.text.paragraph import Paragraph


def find_report() -> Path:
    documents = Path.home() / "Documents"
    files = sorted(documents.glob("*.docx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError("No .docx files found in Documents")
    for path in files:
        if path.name.endswith(".docx") and "backup" not in path.stem.lower():
            return path
    return files[0]


def clear_paragraph(paragraph):
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)


def set_paragraph_text(paragraph, text: str, bold: bool | None = None):
    clear_paragraph(paragraph)
    run = paragraph.add_run(text)
    if bold is not None:
        run.bold = bold
    return run


def replace_text_in_paragraph(paragraph, replacements: dict[str, str]):
    if not paragraph.runs:
        text = paragraph.text
        for old, new in replacements.items():
            text = text.replace(old, new)
        if text != paragraph.text:
            set_paragraph_text(paragraph, text)
        return
    for run in paragraph.runs:
        for old, new in replacements.items():
            if old in run.text:
                run.text = run.text.replace(old, new)


def replace_text_in_table(table, replacements: dict[str, str]):
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                replace_text_in_paragraph(paragraph, replacements)


def paragraph_after_table(table):
    paragraph = OxmlElement("w:p")
    table._tbl.addnext(paragraph)
    return table._parent.paragraphs[-1]


def _block_element(block):
    if isinstance(block, Paragraph):
        return block._p
    if isinstance(block, Table):
        return block._tbl
    raise TypeError(f"Unsupported block type: {type(block)!r}")


def insert_paragraph_after(block, text="", style=None):
    new_p = OxmlElement("w:p")
    _block_element(block).addnext(new_p)
    new_para = Paragraph(new_p, block._parent)
    if style:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def insert_table_after_block(block, rows):
    tmp = block._parent.add_table(rows=1, cols=len(rows[0]), width=Inches(6.5))
    tmp.style = "Table Grid"
    for _ in range(len(rows) - 1):
        tmp.add_row()
    for row_idx, row in enumerate(rows):
        for col_idx, value in enumerate(row):
            cell = tmp.cell(row_idx, col_idx)
            cell.text = str(value)
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9)
                    if row_idx == 0:
                        run.bold = True
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tbl = tmp._tbl
    _block_element(block).addnext(tbl)
    return Table(tbl, block._parent)


def append_block_after_paragraph(paragraph, blocks):
    anchor = paragraph
    for kind, payload in blocks:
        if kind == "paragraph":
            new_para = insert_paragraph_after(anchor, payload["text"], payload.get("style"))
            if payload.get("bold") is not None:
                for run in new_para.runs:
                    run.bold = payload["bold"]
            anchor = new_para
        elif kind == "table":
            anchor = insert_table_after_block(anchor, payload)
        else:
            raise ValueError(f"Unknown block kind: {kind}")


def find_paragraph(doc: Document, needle: str):
    for paragraph in doc.paragraphs:
        if needle in paragraph.text:
            return paragraph
    raise ValueError(f"Paragraph not found: {needle}")


def update_specific_paragraphs(doc: Document):
    updates = {
        "核心结论：": (
            "核心结论：当前最稳的论文主线不是“RotTrans 与 AdaFreq 的简单融合”，而是在 RotTrans 旋转不变主干上引入显式高频辅助学习，并通过高频可靠性加权降低不可靠高频监督带来的训练波动。"
            "本文将无可靠性权重的高频辅助学习记为 HFA-NoRW，将可靠性加权高频辅助学习记为 HFA-RW。HFA-RW 的主要价值不是在所有场景下无条件提高上限，而是在高频分支容易受噪声、光斑、背景、边缘影响时提高下限、降低方差。"
        ),
        "HF no region 和 HF reliability 都使用规则型 FFT 高频 mask": (
            "HFA-NoRW 和 HFA-RW 都使用规则型 FFT 高频 mask，而不是 AdaFreq 的学习式 attention。AdaFreq 的筛选依据是“训练得到的 attention 高低”；HFA-NoRW 的筛选依据是“FFT 高频能量强弱”。因此 HFA-NoRW 只回答“哪里有高频”，不直接判断“这些高频是否身份相关”。"
        ),
        "结论：HF reliability only 相比 HF no region 提升": (
            "结论：HFA-RW 相比 HFA-NoRW 提升 11.04 mAP、12.77 Rank-1、11.88 mINP，并将 mAP 标准差从 19.89 降至 0.52。这说明提升不是来自“单纯加入高频分支”，而是 reliability 让高频监督变得稳定可用。rotation reliability only 基本不超过 HFA-NoRW，dual 与 HFA-RW 接近但未明显超过，因此主方法采用更简洁的 HFA-RW。"
        ),
        "该表用于说明：本文方法不是依赖 AdaFreq 推理结果": (
            "该表用于说明：本文方法不是依赖 AdaFreq 推理结果，而是在 RotTrans 主干上构建更稳定的高频辅助学习。AdaFreq 作为外部频率 baseline，在 Wogan 上波动较大；HFA-RW 在 closed-set 中明显高于 AdaFreq，并在 open-set / registered-gallery 协议中保持较强结果。"
        ),
        "结论：open-set 中 HF no region 和 HF reliability 均明显超过 RotTrans": (
            "结论：open-set 中 HFA-NoRW 和 HFA-RW 均明显超过 RotTrans，说明高频辅助分支能够泛化到训练时未见过的沃柑 ID。进一步按 HFA-RW 优于 HFA-NoRW 的 3 个 seed 统计，HFA-RW 相比 HFA-NoRW 平均提升 +1.19 mAP；在 1gallery 和 2gallery registered-gallery 协议中，HFA-RW 分别为基本持平略高和小幅提升。"
        ),
        "结论：Zebra 和 Seal 上": (
            "结论：Zebra 和 Seal 上，HFA-RW 均提高均值并显著降低方差。Seal 尤其明显，Rank-1 标准差从 11.47 降至 1.80。新增 ATRW / IPanda 3Seed 结果显示，HFA-RW 在这两类结构/边界型数据集上不是最优方法，说明方法收益依赖高频细节是否具有稳定身份价值。"
        ),
        "逐数据集看，Zebra 和 Seal 支持": (
            "逐数据集看，Zebra 和 Seal 支持 HFA-RW；Giraffe / ATRW / IPanda 更像边界或反例。这说明 HFA-RW 不是万能涨点，而是更适用于高频纹理具有身份区分度但高频监督容易受噪声影响的数据。"
        ),
    }
    for paragraph in doc.paragraphs:
        for prefix, text in updates.items():
            if paragraph.text.startswith(prefix):
                set_paragraph_text(paragraph, text)
                break


def update_method_definition_table(doc: Document):
    table = doc.tables[1]
    rows = [
        ["方法", "定义", "论文定位"],
        ["RotTrans", "旋转不变 ReID 主干；无高频分支。", "稳定结构 baseline；本文主干基础。"],
        ["AdaFreq", "外部自适应频率建模 baseline；依赖训练得到的 attention / score 选择频率信号。", "高频 baseline；用于说明直接频率建模有潜力但在沃柑上不稳定。"],
        ["HFA-NoRW", "无可靠性权重的高频辅助学习；RotTrans + 高频辅助分支 + FFT 高频 mask，但不使用 reliability weighting。", "内部基础高频辅助模块；证明“只加高频分支”是否有效。"],
        ["HFA-RW", "可靠性加权高频辅助学习；在 HFA-NoRW 基础上加入高频可靠性权重。", "本文主方法；证明 reliability 让高频监督稳定可用。"],
        ["rotation reliability only", "在 HFA-NoRW 基础上加入 region-rot（区域旋转一致性），但不加入 HFA-RW。", "扩展消融；检验区域旋转一致性本身是否有效。"],
        ["dual reliability", "同时加入 HFA-RW 与 region-rot。", "扩展消融；检验叠加是否有必要。"],
    ]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
            for p in table.cell(r, c).paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
                    if r == 0:
                        run.bold = True


def update_existing_tables(doc: Document):
    # Wogan closed-set mean table.
    table = doc.tables[5]
    replacements = {
        "HF no region": "HFA-NoRW",
        "HF reliability only": "HFA-RW",
        "HF reliability": "HFA-RW",
    }
    for table_idx in [0, 5, 6, 7, 8, 9, 10, 11]:
        replace_text_in_table(doc.tables[table_idx], replacements)


def insert_wogan_3seed_tables(doc: Document):
    caption = find_paragraph(doc, "表 9  Wogan ID-disjoint open-set 5Seed 结果")
    blocks = [
        (
            "paragraph",
            {
                "style": "Caption",
                "text": "表 9-1  Wogan 三种 open-set / registered-gallery 协议 3Seed 结果",
            },
        ),
        (
            "table",
            [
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
            ],
        ),
        (
            "paragraph",
            {
                "text": "补充说明：ID-disjoint self-removal 中，HFA-RW 相比 HFA-NoRW 的 mAP 提升为 +0.19 / +1.05 / +2.34，平均 +1.19。1gallery/rest-query 中变化为 +0.68 / +0.14 / -0.68，平均 +0.05，只能表述为基本持平、略高。2gallery/rest-query 中变化为 +1.04 / +0.48 / -0.08，平均 +0.48，属于小幅提升。",
            },
        ),
    ]
    append_block_after_paragraph(caption, blocks)


def insert_atrw_ipanda_table(doc: Document):
    anchor = find_paragraph(doc, "4.5 Wildlife 四数据集平均与边界")
    blocks = [
        (
            "paragraph",
            {
                "style": "Caption",
                "text": "表 11-1  ATRW / IPanda 3Seed 边界结果",
            },
        ),
        (
            "table",
            [
                ["数据集", "方法", "mAP", "Rank-1", "mINP"],
                ["ATRW", "RotTrans", "77.23 ± 0.30", "98.83 ± 0.24", "48.18 ± 0.40"],
                ["ATRW", "AdaFreq", "77.11 ± 0.09", "99.24 ± 0.05", "45.58 ± 0.34"],
                ["ATRW", "HFA-NoRW", "76.42 ± 0.86", "98.93 ± 0.05", "46.50 ± 1.83"],
                ["ATRW", "HFA-RW", "76.70 ± 0.79", "98.96 ± 0.15", "47.63 ± 2.17"],
                ["IPanda", "RotTrans", "51.13 ± 0.45", "93.81 ± 0.38", "15.10 ± 0.91"],
                ["IPanda", "AdaFreq", "49.04 ± 0.42", "94.22 ± 0.42", "14.26 ± 0.47"],
                ["IPanda", "HFA-NoRW", "51.39 ± 0.10", "94.21 ± 0.65", "14.52 ± 0.28"],
                ["IPanda", "HFA-RW", "51.20 ± 0.34", "93.74 ± 0.42", "14.97 ± 0.51"],
            ],
        ),
        (
            "paragraph",
            {
                "text": "ATRW 结论：RotTrans / AdaFreq 仍然更强，HFA-RW 没有超过主 baseline，但 mINP 比 HFA-NoRW 更好。IPanda 结论：HFA-NoRW 的 mAP 最好，HFA-RW 没有超过 HFA-NoRW，但 mINP 更接近 RotTrans，说明 reliability 对困难检索有一定帮助，不过不是强优势场景。",
            },
        ),
    ]
    append_block_after_paragraph(anchor, blocks)


def global_method_renames(doc: Document):
    replacements = {
        "HF no region": "HFA-NoRW",
        "HF reliability only": "HFA-RW",
        "HF reliability": "HFA-RW",
    }
    for paragraph in doc.paragraphs:
        replace_text_in_paragraph(paragraph, replacements)
    for table in doc.tables:
        replace_text_in_table(table, replacements)


def main():
    path = find_report()
    doc = Document(path)

    update_specific_paragraphs(doc)
    update_method_definition_table(doc)
    update_existing_tables(doc)
    insert_wogan_3seed_tables(doc)
    insert_atrw_ipanda_table(doc)
    global_method_renames(doc)

    doc.save(path)
    print(path)


if __name__ == "__main__":
    main()

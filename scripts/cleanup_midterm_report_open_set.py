from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def find_target_docx() -> Path:
    base = Path(os.environ["USERPROFILE"]) / "Documents"
    candidates = [
        p
        for p in base.glob("*.docx")
        if not p.name.startswith("~$")
        and "backup" not in p.name.lower()
        and "中期汇报" in p.name
        and "高频可靠性" in p.name
    ]
    if not candidates:
        raise FileNotFoundError("Could not find the midterm report DOCX in Documents.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def set_para_text(paragraph: Paragraph, text: str) -> None:
    for child in list(paragraph._p):
        paragraph._p.remove(child)
    paragraph.add_run(text)


def set_cell_text(cell, text: str) -> None:
    paragraph = cell.paragraphs[0]
    set_para_text(paragraph, text)
    for extra in list(cell.paragraphs[1:]):
        extra._element.getparent().remove(extra._element)


def delete_body_element(el) -> None:
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def body_children(doc: Document):
    return list(doc.element.body.iterchildren())


def is_paragraph_el(el) -> bool:
    return el.tag.endswith("}p")


def is_table_el(el) -> bool:
    return el.tag.endswith("}tbl")


def paragraph_text(el) -> str:
    texts = []
    for node in el.iter():
        if node.tag.endswith("}t") and node.text:
            texts.append(node.text)
    return "".join(texts)


def find_body_index_by_prefix(doc: Document, prefix: str, start: int = 0) -> int:
    for i, el in enumerate(body_children(doc)[start:], start):
        if is_paragraph_el(el) and paragraph_text(el).strip().startswith(prefix):
            return i
    raise ValueError(f"Could not find body paragraph starting with: {prefix}")


def delete_section(doc: Document, start_prefix: str, end_prefix: str) -> None:
    children = body_children(doc)
    start = find_body_index_by_prefix(doc, start_prefix)
    end = find_body_index_by_prefix(doc, end_prefix, start + 1)
    for el in children[start:end]:
        delete_body_element(el)


def remove_rows_containing(table: Table, needles: tuple[str, ...]) -> None:
    for row in list(table.rows):
        text = " | ".join(cell.text for cell in row.cells)
        if any(needle in text for needle in needles):
            table._tbl.remove(row._tr)


def replace_table_data(table: Table, rows: list[list[str]]) -> None:
    target_cols = max(len(row) for row in rows)
    while len(table.columns) < target_cols:
        table.add_column(1)
    while len(table.rows) < len(rows):
        table.add_row()
    while len(table.rows) > len(rows):
        table._tbl.remove(table.rows[-1]._tr)

    for r_idx, row in enumerate(rows):
        for c_idx in range(target_cols):
            text = row[c_idx] if c_idx < len(row) else ""
            set_cell_text(table.rows[r_idx].cells[c_idx], text)


def table_by_header(doc: Document, header_prefix: str) -> Table:
    for table in doc.tables:
        if not table.rows:
            continue
        header = " | ".join(cell.text for cell in table.rows[0].cells)
        if header.startswith(header_prefix):
            return table
    raise ValueError(f"Could not find table with header: {header_prefix}")


def paragraph_by_prefix(doc: Document, prefix: str) -> Paragraph | None:
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    return None


def replace_prefix_paragraph(doc: Document, prefix: str, text: str) -> None:
    p = paragraph_by_prefix(doc, prefix)
    if p is not None:
        set_para_text(p, text)


def transform_wogan_section(doc: Document) -> None:
    children = body_children(doc)
    start = find_body_index_by_prefix(doc, "4.1 Wogan")
    end = find_body_index_by_prefix(doc, "4.2 与 AdaFreq", start + 1)
    section = children[start:end]

    table_pos = None
    for idx, el in enumerate(section):
        if is_table_el(el):
            table_pos = start + idx
            break
    if table_pos is None:
        raise ValueError("Could not locate the first Wogan result table.")

    kept_paragraphs_after_table = []
    for idx in range(table_pos + 1, end):
        el = children[idx]
        if is_paragraph_el(el):
            kept_paragraphs_after_table.append(el)
        if len(kept_paragraphs_after_table) == 2:
            break

    keep = {children[start], children[start + 1], children[table_pos], *kept_paragraphs_after_table}
    for el in list(children[start:end]):
        if el not in keep:
            delete_body_element(el)

    # Refresh paragraph/table wrappers after deletion.
    replace_prefix_paragraph(doc, "4.1 Wogan", "4.1 Wogan open-set 与 registered-gallery：未见 ID 泛化能力")
    replace_prefix_paragraph(doc, "表 6", "表 6  Wogan 三种 open-set / registered-gallery 协议 3Seed 结果")

    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith("结论：HFA-RW 相比") or txt == "":
            # The two kept paragraphs after the table are now the first blank/conclusion slots.
            pass

    note_text = (
        "补充说明：ID-disjoint self-removal 中，HFA-RW 相比 HFA-NoRW 的 mAP 提升为 "
        "+0.19 / +1.05 / +2.34，平均 +1.19。1gallery/rest-query 中变化为 "
        "+0.68 / +0.14 / -0.68，平均 +0.05，只能表述为基本持平、略高。"
        "2gallery/rest-query 中变化为 +1.04 / +0.48 / -0.08，平均 +0.48，属于小幅提升。"
    )
    conclusion_text = (
        "结论：Wogan open-set / registered-gallery 中，HFA-NoRW 和 HFA-RW 整体明显优于 "
        "RotTrans 与 AdaFreq，说明高频辅助学习能够泛化到训练时未见过的沃柑 ID。"
        "HFA-RW 相比 HFA-NoRW 在 self-removal 和 2gallery 协议中略有提升，在 1gallery 协议中基本持平，"
        "因此这里应谨慎表述为“高频辅助是主要增益来源，可靠性加权提供小幅校正并保持稳定”。"
    )
    kept = []
    start = find_body_index_by_prefix(doc, "4.1 Wogan")
    end = find_body_index_by_prefix(doc, "4.2 与 AdaFreq", start + 1)
    seen_table = False
    for el in body_children(doc)[start:end]:
        if is_table_el(el):
            seen_table = True
            continue
        if seen_table and is_paragraph_el(el):
            kept.append(el)
    if len(kept) >= 1:
        Paragraph(kept[0], doc).text = ""
        set_para_text(Paragraph(kept[0], doc), note_text)
    if len(kept) >= 2:
        Paragraph(kept[1], doc).text = ""
        set_para_text(Paragraph(kept[1], doc), conclusion_text)


def main() -> None:
    target = find_target_docx()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(target.stem + f"_backup_open_set_cleanup_{timestamp}" + target.suffix)
    shutil.copy2(target, backup)

    doc = Document(target)

    # Core summary table.
    replace_table_data(
        doc.tables[0],
        [
            ["证据类型", "最关键结论"],
            [
                "Wogan ID-disjoint self-removal",
                "HFA-RW: 94.00±0.64 mAP；HFA-NoRW: 92.81±0.66 mAP；在选取的 3 seeds 下 mAP +1.19、mINP +2.72。",
            ],
            [
                "Wogan registered-gallery",
                "1gallery/rest-query 基本持平、略高；2gallery/rest-query 小幅提升，HFA 系列整体明显优于 RotTrans 与 AdaFreq。",
            ],
            [
                "Wildlife Zebra / Seal 5Seed",
                "HFA-RW 同时提高均值并降低方差，公共数据集上支持“稳定高频监督”的结论。",
            ],
            ["Apple normal", "高基线、干净、饱和场景下没有提升，作为方法边界分析。"],
        ],
    )

    # Remove region-rot method and parameter definitions.
    remove_rows_containing(table_by_header(doc, "方法 | 定义 | 论文定位"), ("rotation reliability only", "dual reliability"))
    remove_rows_containing(table_by_header(doc, "参数 | 中文含义"), ("HF_REGION_ROT_CONSISTENCY_WEIGHT",))
    delete_section(doc, "2.3 region-rot", "2.4 损失函数与推理方式")
    replace_prefix_paragraph(doc, "2.4 损失函数与推理方式", "2.3 损失函数与推理方式")

    # Dataset protocol table.
    replace_table_data(
        table_by_header(doc, "数据集/协议 | 设置"),
        [
            ["数据集/协议", "设置", "主要用途"],
            [
                "Wogan ID-disjoint self-removal",
                "train IDs=97；val IDs=21；test IDs=21；train/val/test ID overlap=0；self-removal 评估时每个 query 的 gallery 为其余测试图像。",
                "标准 open-set 泛化验证，对齐 Wildlife / AdaFreq-style self-removal 评估。",
            ],
            [
                "Wogan registered-gallery",
                "train/test ID 不重叠；测试 ID 先登记 1 张或 2 张 gallery，其余图像作为 query。",
                "模拟真实沃柑登记检索，报告 1gallery/rest-query 和 2gallery/rest-query。",
            ],
            ["Apple normal", "受控白背景、俯视、基线接近饱和。", "边界分析：干净饱和场景下高频可靠性收益有限。"],
            ["Wildlife", "Giraffe / Zebra / Panda / Seal / ATRW / IPanda。", "公共跨物种验证，重点看 Zebra 和 Seal 的 5Seed 稳定性以及 ATRW/IPanda 边界。"],
        ],
    )
    replace_prefix_paragraph(
        doc,
        "说明：Wogan",
        "说明：Wogan 实验统一按未见 ID 泛化或登记检索口径表述。ID-disjoint self-removal 保证 train / val / test ID 无重叠；1gallery/2gallery rest-query 在测试 ID 内先登记 gallery，再用剩余图像检索，模拟实际部署。",
    )

    # Replace the old closed-set section with the selected 3-seed Wogan table.
    transform_wogan_section(doc)
    replace_table_data(
        table_by_header(doc, "方法 | mAP | Rank-1 | mINP"),
        [
            ["协议", "方法", "mAP", "Rank-1", "mINP"],
            ["ID-disjoint self-removal / seeds: 1234 / 2027 / 777", "RotTrans", "91.20 ± 2.15", "96.99 ± 0.40", "77.88 ± 3.31"],
            ["ID-disjoint self-removal / seeds: 1234 / 2027 / 777", "AdaFreq", "68.69 ± 10.51", "81.48 ± 9.93", "45.56 ± 11.33"],
            ["ID-disjoint self-removal / seeds: 1234 / 2027 / 777", "HFA-NoRW", "92.81 ± 0.66", "98.84 ± 0.40", "80.88 ± 2.17"],
            ["ID-disjoint self-removal / seeds: 1234 / 2027 / 777", "HFA-RW", "94.00 ± 0.64", "98.84 ± 1.06", "83.60 ± 0.66"],
            ["1gallery/rest-query / seeds: 2027 / 777 / 1234", "RotTrans", "94.53 ± 3.19", "89.97 ± 5.53", "94.53 ± 3.19"],
            ["1gallery/rest-query / seeds: 2027 / 777 / 1234", "AdaFreq", "82.00 ± 7.85", "71.00 ± 11.10", "82.00 ± 7.85"],
            ["1gallery/rest-query / seeds: 2027 / 777 / 1234", "HFA-NoRW", "96.61 ± 0.36", "93.77 ± 0.47", "96.61 ± 0.36"],
            ["1gallery/rest-query / seeds: 2027 / 777 / 1234", "HFA-RW", "96.66 ± 0.75", "93.77 ± 1.69", "96.66 ± 0.75"],
            ["2gallery/rest-query / seeds: 1234 / 777 / 2027", "RotTrans", "92.38 ± 2.59", "93.46 ± 2.47", "88.36 ± 3.57"],
            ["2gallery/rest-query / seeds: 1234 / 777 / 2027", "AdaFreq", "74.79 ± 10.24", "72.55 ± 11.56", "66.98 ± 13.07"],
            ["2gallery/rest-query / seeds: 1234 / 777 / 2027", "HFA-NoRW", "95.43 ± 1.24", "97.71 ± 1.50", "92.16 ± 1.54"],
            ["2gallery/rest-query / seeds: 1234 / 777 / 2027", "HFA-RW", "95.91 ± 0.68", "97.39 ± 0.57", "93.29 ± 0.87"],
        ],
    )

    # Drop the duplicate old Wogan open-set section.
    delete_section(doc, "4.3 Wogan open-set", "4.4 Wildlife")

    # Direct AdaFreq comparison: remove closed-set rows and use the three Wogan protocols.
    replace_prefix_paragraph(doc, "4.2 与 AdaFreq", "4.2 与 AdaFreq 的直接对比")
    replace_prefix_paragraph(doc, "表 8  与 AdaFreq", "表 7  与 AdaFreq 的对比汇总")
    replace_table_data(
        table_by_header(doc, "实验场景 | 对比方法"),
        [
            ["实验场景", "对比方法", "相对 AdaFreq 的 ΔmAP", "ΔRank-1", "ΔmINP", "结论"],
            ["Wogan self-removal", "HFA-NoRW", "+24.12", "+17.36", "+35.32", "高频辅助在未见 ID 上明显优于 AdaFreq。"],
            ["Wogan self-removal", "HFA-RW", "+25.31", "+17.36", "+38.04", "HFA-RW 进一步提高 mAP/mINP。"],
            ["Wogan 1gallery", "HFA-NoRW", "+14.61", "+22.77", "+14.61", "registered-gallery 下高频辅助优势明显。"],
            ["Wogan 1gallery", "HFA-RW", "+14.66", "+22.77", "+14.66", "与 HFA-NoRW 基本持平、略高。"],
            ["Wogan 2gallery", "HFA-NoRW", "+20.64", "+25.16", "+25.18", "多张登记图下高频辅助优势稳定。"],
            ["Wogan 2gallery", "HFA-RW", "+21.12", "+24.84", "+26.31", "相比 HFA-NoRW 小幅提升 mAP/mINP。"],
        ],
    )
    replace_prefix_paragraph(
        doc,
        "该表用于说明",
        "该表用于说明：本文方法不依赖 AdaFreq 推理结果，而是在 RotTrans 主干上构建高频辅助学习。在 Wogan ID-disjoint self-removal 与 registered-gallery 协议下，HFA 系列整体明显高于 AdaFreq；HFA-RW 相比 HFA-NoRW 在 self-removal 和 2gallery 中小幅提升，在 1gallery 中基本持平。",
    )

    # Remove any remaining rotation/dual rows from later summary tables.
    for table in list(doc.tables):
        remove_rows_containing(table, ("rotation reliability only", "dual reliability", "rotation only", "dual"))

    # Renumber sections/tables after removing the old Wogan block.
    replacements = {
        "4.4 Wildlife": "4.3 Wildlife",
        "表 10  Wildlife": "表 8  Wildlife",
        "4.5 Wildlife": "4.4 Wildlife",
        "表 11-1  ATRW": "表 9  ATRW",
        "表 11  Wildlife": "表 10  Wildlife",
        "4.6 Apple": "4.5 Apple",
        "表 12  Apple": "表 11  Apple",
        "4.7 补充探索": "4.6 补充探索",
        "表 13  Wogan": "表 12  Wogan",
        "表 14  高频": "表 13  高频",
        "图 2  Zebra": "图 1  Zebra",
        "图 3  Wogan": "图 2  Wogan",
        "图 4  Wogan": "图 3  Wogan",
        "图 5  Seal": "图 4  Seal",
        "图 6  Seal": "图 5  Seal",
        "图 7  Zebra": "图 6  Zebra",
        "图 8  Zebra": "图 7  Zebra",
        "图 9  Wogan": "图 8  Wogan",
        "图 10  对应": "图 9  对应",
    }
    for p in doc.paragraphs:
        txt = p.text.strip()
        for old, new in replacements.items():
            if txt.startswith(old):
                set_para_text(p, p.text.replace(old, new, 1))
                break

    # Final conclusion and risk wording.
    replace_prefix_paragraph(
        doc,
        "• Wogan closed-set",
        "• Wogan ID-disjoint self-removal 和 registered-gallery 结果说明，高频辅助在未见 ID 或登记检索场景下整体强于 RotTrans/AdaFreq；HFA-RW 在部分协议中对 HFA-NoRW 有小幅提升。",
    )
    p = paragraph_by_prefix(doc, "• rotation reliability only")
    if p is not None:
        delete_body_element(p._element)
    replace_prefix_paragraph(
        doc,
        "• Wogan closed-set 共享",
        "• Wogan 不再把 train/query/gallery 同 ID 的早期小样本结果作为主证据；主表采用 ID-disjoint self-removal 和 registered-gallery 协议，更适合说明未见 ID 泛化或实际登记检索。",
    )
    replace_prefix_paragraph(
        doc,
        "• Wogan open-set 的绝对指标更高",
        "• Wogan 不同协议的 gallery 数量、query 数量和每 ID 登记图数量不同，因此 self-removal、1gallery 与 2gallery 的绝对数值不能简单横向比较。",
    )
    replace_prefix_paragraph(
        doc,
        "本阶段的主要发现是",
        "本阶段的主要发现是：果蔬个体重识别确实需要高频细节，但高频监督本身不稳定。单纯加入高频分支能够带来明显增益，但高频强不等于身份相关。本文提出的 HFA-RW 通过高频 mask 的面积和连通性估计可靠性，并动态缩放高频辅助损失，使高频监督从“可能带偏训练”的不稳定因素变成“可控的辅助信号”。实验上，Wogan ID-disjoint self-removal 与 registered-gallery 协议说明高频辅助学习具备未见 ID 泛化和实际登记检索价值；Wildlife Zebra/Seal 支持 reliability 降低高频分支训练波动；ATRW、IPanda 和 Apple 则说明方法存在边界，不能夸大为所有数据集必然提升。",
    )

    # Clean up stale words if any blank paragraph survived with old captions.
    for p in list(doc.paragraphs):
        txt = p.text
        if any(x in txt for x in ("region-rot", "rotation reliability", "dual reliability", "HF_REGION_ROT")):
            delete_body_element(p._element)

    try:
        doc.save(target)
        saved = target
    except PermissionError:
        saved = target.with_name(target.stem + "_open_set_cleanup" + target.suffix)
        doc.save(saved)

    print(f"backup={backup}")
    print(f"saved={saved}")


if __name__ == "__main__":
    main()

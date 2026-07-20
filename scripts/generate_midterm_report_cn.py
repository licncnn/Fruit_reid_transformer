from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


OUT_DIR = Path("outputs/reports/midterm_hf_reliability_cn")
DOCX = OUT_DIR / "果蔬个体重识别中期汇报_HF可靠性实验总结.docx"
MD = OUT_DIR / "果蔬个体重识别中期汇报_HF可靠性实验总结.md"


WOGAN_OPEN_5 = [
    ["RotTrans", "92.72 ± 2.46", "94.71 ± 2.99", "88.31 ± 3.36"],
    ["AdaFreq", "76.17 ± 11.35", "73.92 ± 13.63", "69.12 ± 13.56"],
    ["HF no region", "95.45 ± 0.90", "97.25 ± 1.28", "92.37 ± 1.28"],
    ["HF reliability only", "95.10 ± 1.32", "96.47 ± 1.32", "92.09 ± 2.02"],
]

WOGAN_OPEN_SEED2027 = [
    ["RotTrans", "92.84", "93.14", "89.27"],
    ["AdaFreq", "70.15", "69.61", "60.28"],
    ["HF no region", "96.68", "99.02", "93.86"],
    ["HF reliability only", "96.60", "98.04", "94.18"],
]

WILDLIFE_5 = [
    ["Zebra", "HF no region", "60.41 ± 1.28", "85.56 ± 1.09", "31.36 ± 0.76"],
    ["Zebra", "HF reliability only", "61.16 ± 0.22", "85.97 ± 0.34", "31.95 ± 0.15"],
    ["Seal", "HF no region", "27.64 ± 5.31", "67.92 ± 11.47", "9.86 ± 0.60"],
    ["Seal", "HF reliability only", "31.94 ± 2.42", "75.89 ± 1.80", "10.38 ± 0.35"],
]

WOGAN_YOLO_27 = [
    ["RotTrans", "79.44", "66.67", "79.44"],
    ["AdaFreq", "74.54", "59.26", "74.54"],
    ["HF reliability only", "82.04", "74.07", "82.04"],
]

WOGAN_MERGED_SINGLE = [
    ["RotTrans", "87.45", "81.29", "87.45"],
    ["AdaFreq", "65.55", "56.12", "65.55"],
    ["HF no region", "91.02", "84.89", "91.02"],
    ["HF reliability only", "90.08", "84.17", "90.08"],
    ["rotation reliability only", "92.34", "87.77", "92.34"],
    ["dual reliability", "90.85", "85.61", "90.85"],
]

APPLE_BASE = [
    ["BoT/FastReID R50", "97.03 / 94.76", "80.05 / 65.62", "94.79 / 90.91"],
    ["TransReID", "96.90 / 94.29", "90.62 / 81.25", "96.07 / 92.56"],
    ["RotTrans", "98.89 / 98.10", "92.45 / 87.50", "98.04 / 96.69"],
    ["AdaFreq epoch20", "96.70 / 93.80", "96.80 / 93.50", "96.70 / 93.80"],
    ["RotTrans + HF Consistency epoch15", "99.76 / 99.52", "96.88 / 93.75", "99.38 / 98.76"],
]

APPLE_FUSION = [
    ["RotTrans/base α=0.0", "99.14", "98.57", "99.14", "96.09", "93.75", "96.09", "98.74", "97.93", "98.74"],
    ["AdaFreq/aux α=1.0", "99.29", "98.57", "99.29", "96.88", "93.75", "96.88", "98.97", "97.93", "98.97"],
    ["fixed α=0.5", "99.76", "99.52", "99.76", "96.88", "93.75", "96.88", "99.38", "98.76", "99.38"],
    ["fixed α=0.7", "99.52", "99.05", "99.52", "98.44", "96.88", "98.44", "99.38", "98.76", "99.38"],
    ["learnable global α", "99.52", "99.05", "99.52", "98.44", "96.88", "98.44", "99.17", "98.35", "99.17"],
    ["ARF-MC sim/conf", "99.76", "99.52", "99.76", "96.88", "93.75", "96.88", "99.59", "99.17", "99.59"],
]

WILDLIFE_SIX = [
    ["Panda", "RotTrans", "42.64", "96.18", "10.53"],
    ["Panda", "AdaFreq", "42.27", "96.39", "10.60"],
    ["Panda", "HF no region", "45.11", "96.07", "11.49"],
    ["Panda", "valid-mask", "45.09", "95.48", "11.80"],
    ["Tiger", "RotTrans", "79.63", "96.02", "49.28"],
    ["Tiger", "AdaFreq", "81.02", "96.02", "51.46"],
    ["Tiger", "HF no region", "79.47", "96.10", "50.51"],
    ["Tiger", "valid-mask", "81.05", "95.95", "52.59"],
    ["Leopard", "RotTrans", "51.67", "82.82", "23.68"],
    ["Leopard", "AdaFreq", "54.16", "84.73", "25.06"],
    ["Leopard", "HF no region", "52.79", "82.44", "24.92"],
    ["Leopard", "valid-mask", "52.45", "83.08", "24.97"],
    ["Seal", "RotTrans", "22.69", "61.21", "9.40"],
    ["Seal", "AdaFreq", "36.57", "80.00", "11.10"],
    ["Seal", "HF no region", "33.67", "78.52", "10.62"],
    ["Seal", "valid-mask", "34.05", "79.87", "10.81"],
    ["Zebra", "RotTrans", "59.84", "85.11", "30.88"],
    ["Zebra", "AdaFreq", "59.56", "85.30", "30.90"],
    ["Zebra", "HF no region", "60.47", "85.86", "31.19"],
    ["Zebra", "valid-mask", "61.36", "85.24", "32.57"],
    ["WhaleShark", "RotTrans", "17.66", "60.14", "4.34"],
    ["WhaleShark", "AdaFreq", "20.64", "63.72", "4.46"],
    ["WhaleShark", "HF no region", "18.17", "60.31", "4.24"],
    ["WhaleShark", "valid-mask", "19.17", "62.23", "4.38"],
]

WILDLIFE_AVG = [
    ["RotTrans", "45.69", "80.25", "21.35"],
    ["AdaFreq", "49.04", "84.36", "22.26"],
    ["HF no region", "48.28", "83.22", "22.16"],
    ["coarse", "48.67", "83.70", "22.33"],
    ["valid-mask", "48.86", "83.64", "22.85"],
]

WILDLIFE_ARF = [
    ["RotTrans/base α=0.0", "51.81", "84.48", "25.29"],
    ["AdaFreq/aux α=1.0", "52.58", "88.92", "24.06"],
    ["fixed α=0.5", "54.33", "88.92", "25.78"],
    ["fixed α=0.7", "54.39", "89.80", "25.35"],
    ["learnable global α", "54.91", "89.90", "25.48"],
    ["ARF-MC sim only", "55.29", "89.92", "25.80"],
]

COMPLEMENT = [
    ["Giraffe", "92.40%", "2.61%", "1.90%", "3.09%"],
    ["Panda", "93.75%", "1.72%", "2.32%", "2.21%"],
    ["Seal", "55.44%", "5.77%", "24.56%", "14.23%"],
    ["Zebra", "82.82%", "3.41%", "2.48%", "11.29%"],
]

VISUALS = [
    ("图1 Wogan 高频 mask 与 removed high 可视化", Path("outputs/analysis/hf_removed_high_visuals/wogan/wogan_hf_removed_high_contact.jpg")),
    ("图2 Zebra 高频 mask 与 removed high 可视化", Path("outputs/analysis/hf_removed_high_visuals/zebra/zebra_hf_removed_high_contact.jpg")),
    ("图3 Seal 高频 mask 与 removed high 可视化", Path("outputs/analysis/hf_removed_high_visuals/seal/seal_hf_removed_high_contact.jpg")),
    ("图4 Wogan 高/低 reliability mask 对比", Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/hf_reliability_masks_contact.jpg")),
    ("图5 Wogan HF reliability Top-k 成功/失败案例", Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/topk_hf_reliability_contact.jpg")),
    ("图6 Wogan AdaFreq 失败而 HF reliability 成功的案例", Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/topk_adafreq_failure_contact.jpg")),
]

md_lines: list[str] = []


def md(line: str = "") -> None:
    md_lines.append(line)


def shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_run_font(run, size: float | None = None, bold: bool | None = None) -> None:
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)
    md(f"{'#' * level} {text}")
    md()


def add_para(doc: Document, text: str) -> None:
    para = doc.add_paragraph(text)
    para.paragraph_format.space_after = Pt(5)
    md(text)
    md()


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        para = doc.add_paragraph(item, style="List Bullet")
        para.paragraph_format.space_after = Pt(2)
        md(f"- {item}")
    md()


def add_numbered(doc: Document, items: list[str]) -> None:
    for index, item in enumerate(items, start=1):
        para = doc.add_paragraph(item, style="List Number")
        para.paragraph_format.space_after = Pt(2)
        md(f"{index}. {item}")
    md()


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        shade(cell, "D9EAF7")
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                set_run_font(run, 8.5, True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    set_run_font(run, 8.5)
    doc.add_paragraph()
    md("| " + " | ".join(headers) + " |")
    md("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        md("| " + " | ".join(row) + " |")
    md()


def add_picture(doc: Document, title: str, path: Path, width: float = 6.3) -> None:
    cap = doc.add_paragraph(title)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        set_run_font(run, 9, True)
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        md(f"![{title}]({path.as_posix()})")
    else:
        doc.add_paragraph(f"[图片缺失] {path}")
        md(f"[图片缺失] {path.as_posix()}")
    md()


def set_doc_style(doc: Document) -> None:
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    doc.styles["Normal"].font.size = Pt(10.5)
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    set_doc_style(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("果蔬个体重识别中期汇报：高频可靠性约束与跨域验证")
    set_run_font(run, 18, True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(subtitle.add_run("实验阶段总结 | 2026-06-15"), 10, False)

    md("# 果蔬个体重识别中期汇报：高频可靠性约束与跨域验证")
    md("实验阶段总结 | 2026-06-15")
    md()

    add_heading(doc, "一、阶段性结论", 1)
    add_numbered(
        doc,
        [
            "当前最适合作为论文主方法的是 HF reliability only：它是在 RotTrans 主干上加入训练阶段高频辅助分支，并用高频区域的可靠性对辅助损失加权，而不是直接照搬 AdaFreq 或做两个模型的简单融合。",
            "Apple 普通样本已经接近饱和，适合作为果蔬主场景和边界分析；Wogan 更能体现果蔬细粒度重识别的真实困难，因为存在反光、果蒂、边缘、背景残留等非身份高频干扰。",
            "Wogan open-set 5Seed 中，HF no region 和 HF reliability only 都明显优于 RotTrans 和 AdaFreq，说明高频辅助机制对未见过的沃柑个体具有较强泛化能力。",
            "Zebra 和 Seal 的 5Seed 实验显示，HF reliability only 相比 HF no region 同时提升均值并降低方差，是目前最能支撑“可靠性约束提升训练稳定性”的证据。",
            "ARF-MC 和 learnable alpha 证明 RotTrans 与 AdaFreq 具有互补性，但它们依赖双专家推理，成本和论文定位都更适合作为扩展实验，而非当前主方法。",
        ],
    )

    add_heading(doc, "二、研究问题与方法定位", 1)
    add_para(
        doc,
        "课题目标是面向果蔬个体重识别，重点场景包括苹果和沃柑。前期实验发现，普通苹果数据集背景干净、视角受控，RotTrans、AdaFreq 和高频一致性方法都能达到很高结果，因此单独依赖 Apple 不足以证明算法有效性。为增强说服力，实验扩展到 Wogan、Wildlife 等更复杂数据集，用于验证方法在复杂高频纹理、姿态变化和背景干扰下的稳定性。"
    )
    add_bullets(
        doc,
        [
            "Apple：主应用场景，结果接近饱和，适合展示方法边界和困难样本补充观察。",
            "Wogan：更贴近果蔬实际难点，新增样本后 ID 数量增加、个体差异更弱，AdaFreq 出现明显波动。",
            "Wildlife：用于验证高频可靠性机制是否具有跨物种泛化能力，重点观察 Zebra 和 Seal。",
            "当前论文叙述应避免写成“融合两个现成模型”，更稳的是写成“受到旋转结构建模和高频细节建模启发的高频可靠性约束机制”。",
        ],
    )

    add_heading(doc, "三、算法原理：HF Reliability Only", 1)
    add_heading(doc, "3.1 主干与高频机制", 2)
    add_para(
        doc,
        "HF reliability only 的主干是 RotTrans，不是 AdaFreq。模型保留 RotTrans 的 ViT/JPM/旋转结构表征能力，在训练阶段额外构造高频辅助分支。高频分支通过高通滤波或频域响应得到高频图，再按 HF_MASK_RATIO 选取高频响应较强的 patch 区域，形成 selected mask。推理阶段仍以主干特征检索为主，因此比双专家融合更轻。"
    )
    add_heading(doc, "3.2 高频可靠性计算", 2)
    add_para(
        doc,
        "核心假设是：身份相关的高频通常更集中、连贯、稳定；背景残留、反光、边缘等噪声高频通常更破碎或更不稳定。因此，为每个样本计算高频可靠性分数 R_hf。当前主要使用面积与连通性共同构成的形式：R_hf = sqrt(area) × connectivity。area 表示 selected mask 的面积比例，connectivity 表示最大连通区域占所有选中区域的比例。"
    )
    add_heading(doc, "3.3 损失加权", 2)
    add_para(
        doc,
        "高频辅助损失不再固定强度加入，而是按 reliability 缩放：scale = min_scale + (1 - min_scale) × R_hf，当前主设置 min_scale=0.25。高可靠样本保留较强高频监督，低可靠样本降低高频分支对主干训练的影响，从而避免模型过度学习反光、边缘和背景高频。"
    )
    add_bullets(
        doc,
        [
            "HF no region：有高频辅助分支，但没有 reliability 加权，是证明可靠性机制有效性的关键内部 baseline。",
            "HF reliability only：在 HF no region 基础上加入高频可靠性加权，是当前主方法。",
            "rotation reliability only：只加入区域旋转可靠性，用于判断旋转分量是否单独有效。",
            "dual reliability：同时加入高频可靠性和旋转可靠性，用于验证双分量是否互补。",
        ],
    )

    add_heading(doc, "四、实验内容", 1)
    add_table(
        doc,
        ["实验组", "数据集", "设置", "目的"],
        [
            ["Apple 主实验", "普通苹果 + 少量困难苹果", "Normal / Hard / Mixed", "验证果蔬场景，但主要作为边界分析"],
            ["Wogan closed-set", "扩充后 Wogan 139 ID", "同 ID 划分 train/query/gallery", "观察 YOLO 处理后果蔬细粒度难度"],
            ["Wogan open-set", "97 train ID / 21 val ID / 21 test ID", "test 内 2 gallery / rest query，train/test ID 不重叠", "验证未见过沃柑个体上的泛化能力"],
            ["Wildlife 5Seed", "Zebra / Seal", "HF no region vs HF reliability only，5 seeds", "验证 reliability 是否降低高频训练波动"],
            ["Wildlife 六数据集", "Panda/Tiger/Leopard/Seal/Zebra/WhaleShark", "RotTrans/AdaFreq/HF/valid-mask", "分析跨物种适用性和方法边界"],
            ["ARF-MC 扩展", "Apple/Wogan/Wildlife", "RotTrans 与 AdaFreq 距离级组合", "证明结构专家与高频专家互补"],
            ["可视化", "Wogan/Zebra/Seal", "FFT high / selected mask / masked high / removed high", "解释高频 mask 和 reliability 的含义"],
        ],
    )

    add_heading(doc, "五、实验结果", 1)
    add_heading(doc, "5.1 Apple：基线高，适合作为边界分析", 2)
    add_para(
        doc,
        "Apple 普通样本上所有强基线都已经非常高。RotTrans 在 normal/mixed 上更强，AdaFreq 在 hard 上更强，RotTrans + HF Consistency 在当前划分上取得最高 mixed 结果。但 hard 样本数量较少，因此 Apple 更适合作为果蔬主场景展示和边界说明，不宜单独承担算法有效性的主要证明。"
    )
    add_table(doc, ["方法", "Normal mAP/R1", "Hard mAP/R1", "Mixed mAP/R1"], APPLE_BASE)

    add_heading(doc, "5.2 Wogan 27 ID 与扩充后 closed-set", 2)
    add_para(
        doc,
        "初始 27 个沃柑样本中，HF reliability only 优于 RotTrans 和 AdaFreq。扩充到 139 ID 后，任务明显变难，AdaFreq 下降最明显，说明沃柑高频中混有大量非身份因素，单纯增强高频并不稳定。"
    )
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_YOLO_27)
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_MERGED_SINGLE)
    add_bullets(
        doc,
        [
            "139 ID closed-set 中，HF no region 相比 RotTrans 提升 mAP +3.57、Rank-1 +3.60；相比 AdaFreq 提升 mAP +25.47、Rank-1 +28.77。",
            "HF reliability only 相比 RotTrans 提升 mAP +2.63、Rank-1 +2.88；相比 AdaFreq 提升 mAP +24.53、Rank-1 +28.06。",
            "单 seed closed-set 中 rotation reliability only 最高，但它是否稳定仍需要多 seed 支撑；因此目前不把它作为主结论。",
        ],
    )

    add_heading(doc, "5.3 Wogan open-set：更严格的泛化验证", 2)
    add_para(
        doc,
        "open-set 划分中，训练 ID 与测试 ID 不重叠，更接近标准 ReID 对未见个体的泛化要求。5Seed 平均结果显示 HF 系列明显优于 RotTrans 和 AdaFreq。"
    )
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_OPEN_5)
    add_para(doc, "其中 seed=2027 的单次结果如下，用于解释此前该 seed 中部分基线崩掉的问题：")
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_OPEN_SEED2027)
    add_bullets(
        doc,
        [
            "AdaFreq 在 open-set 中均值和方差都较差，说明纯高频专家容易受划分、反光和背景高频影响。",
            "HF no region 和 HF reliability only 都明显高于 RotTrans/AdaFreq，证明高频辅助训练本身对 Wogan 有价值。",
            "HF reliability only 与 HF no region 非常接近，在 open-set 上没有超过 HF no region，说明 Wogan open-set 中主要收益来自高频辅助，可靠性加权更多体现在稳定性和跨域数据上。",
        ],
    )

    add_heading(doc, "5.4 Wildlife 5Seed：可靠性降低训练波动", 2)
    add_para(
        doc,
        "为了证明 reliability 不是偶然涨点，在 Zebra 和 Seal 上补了 5Seed，只比较 HF no region 与 HF reliability only。结果显示两个数据集上 HF reliability only 都提高均值并显著降低标准差。"
    )
    add_table(doc, ["数据集", "方法", "mAP", "Rank-1", "mINP"], WILDLIFE_5)
    add_bullets(
        doc,
        [
            "Zebra：mAP 从 60.41±1.28 提升到 61.16±0.22，方差明显降低；这与 Zebra 条纹高频结构稳定、连通性较强的直觉一致。",
            "Seal：mAP 从 27.64±5.31 提升到 31.94±2.42，Rank-1 方差从 11.47 降到 1.80，是 reliability 稳定训练的强证据。",
            "这组实验可以支撑论文表述：高频可靠性加权不仅追求平均精度提升，更重要的是降低高频分支带来的随机种子波动。",
        ],
    )

    add_heading(doc, "5.5 Wildlife 六数据集：泛化与边界", 2)
    add_para(
        doc,
        "六数据集结果显示，高频/区域方法并不是在所有数据集上都绝对最优。AdaFreq 平均 mAP 和 Rank-1 仍较强，valid-mask 的平均 mINP 最好，说明高频可靠性更适合作为鲁棒性机制，而不是夸大成所有数据集通吃的万能方法。"
    )
    add_table(doc, ["数据集", "方法", "mAP", "Rank-1", "mINP"], WILDLIFE_SIX)
    add_table(doc, ["方法", "Avg mAP", "Avg Rank-1", "Avg mINP"], WILDLIFE_AVG)
    add_bullets(
        doc,
        [
            "Zebra 是正面案例：valid-mask 取得 61.36 mAP 和 32.57 mINP，说明结构化条纹高频适合可靠性/区域约束。",
            "Seal 中 AdaFreq 和 HF 系列表现明显优于 RotTrans，说明高频细节对斑点纹理类数据重要。",
            "Leopard 和 WhaleShark 等数据集提示方法存在边界：散乱纹理、背景或裁剪高频可能使固定高频约束不稳定。",
        ],
    )

    add_heading(doc, "5.6 ARF-MC 扩展：双专家互补性", 2)
    add_para(
        doc,
        "ARF-MC 是推理阶段扩展实验：冻结 RotTrans 与 AdaFreq，构造结构相似度、高频相似度、排名融合、专家一致性、检索置信度等度量，并在训练/验证划分上学习组合权重。它证明两个专家存在互补性，但由于需要两个模型同时推理，当前定位为扩展机制。"
    )
    add_table(
        doc,
        ["策略", "Normal mAP", "Normal R1", "Normal mINP", "Hard mAP", "Hard R1", "Hard mINP", "Mixed mAP", "Mixed R1", "Mixed mINP"],
        APPLE_FUSION,
    )
    add_table(doc, ["策略", "mAP", "Rank-1", "mINP"], WILDLIFE_ARF)
    add_para(doc, "野生动物互补性统计如下。Seal 中 AdaFreq 单独正确而 RotTrans 错误的比例最高，解释了为什么双专家融合在 Seal 上更有潜力。")
    add_table(doc, ["数据集", "两者都对", "RotTrans 对/AdaFreq 错", "RotTrans 错/AdaFreq 对", "两者都错"], COMPLEMENT)

    add_heading(doc, "六、可视化分析", 1)
    add_para(
        doc,
        "可视化采用五列展示：original、FFT high、selected mask、masked high、removed high。selected mask 中黑色表示未选中区域，白色/灰色表示被选中的高频区域，绿色表示最大连通区域。masked high 与 removed high 使用和 FFT high 相同的归一化尺度，因此能直接看出 mask 保留和去除的高频能量。"
    )
    add_bullets(
        doc,
        [
            "Wogan：removed high 中经常能看到果实边缘、反光、果蒂和背景残留，说明沃柑中的强高频不一定是身份信息。",
            "Zebra：高频区域沿条纹成片分布，最大连通区域更有解释性，与 Zebra 上 reliability 提升和方差下降一致。",
            "Seal：高频区域与斑点/皮肤纹理相关，但也有局部分散噪声，reliability 有助于降低不稳定高频监督。",
        ],
    )
    for title, path in VISUALS:
        add_picture(doc, title, path)

    add_heading(doc, "七、当前问题与解释", 1)
    add_numbered(
        doc,
        [
            "为什么 Apple 效果过高：normal split 受控、背景干净、每个 ID 视觉差异足够，强基线已经接近饱和；hard 样本数量少，因此高分不能单独作为主结论。",
            "为什么新增 Wogan 后 AdaFreq 下降：新增样本使 ID 数量增多、个体差异变弱，同时沃柑存在反光、边缘、果蒂和背景残留，这些都会产生强高频但不稳定的非身份线索。",
            "为什么 seed=2027 中有些方法崩掉：open-set 划分可能抽到更相似的测试 ID 或更不利的 query/gallery 图片；AdaFreq 对划分敏感，而 HF 系列通过高频辅助或可靠性加权更稳定。",
            "HF reliability 与 HF no region 的关系：HF no region 证明“高频辅助分支”有效，HF reliability 进一步证明“高频监督需要根据可靠性校准”，特别是在 Zebra/Seal 多 seed 稳定性上证据更强。",
            "rotation reliability 的地位：单 seed Wogan 中表现很好，但跨数据集和多 seed 证据还不够稳定，暂时不作为论文主方法，只作为消融和扩展分析。",
        ],
    )

    add_heading(doc, "八、后续计划", 1)
    add_bullets(
        doc,
        [
            "补齐 Wogan 2train/2gallery/rest-query 下 HF no region、HF reliability only、rotation reliability only、dual reliability 的多 seed 完整表。",
            "继续完善参数消融：HF_MASK_RATIO=0.25/0.50/0.75，min_scale=0/0.25/0.50/1.00，以及 area-only/connectivity-only/full reliability。",
            "将 Wogan open-set 5Seed 和 Wildlife 5Seed 作为论文主证据，Apple 作为应用场景和边界分析。",
            "把可视化进一步整理为论文图：高 reliability vs 低 reliability、HF no region 错而 HF reliability 对、AdaFreq 失败而 HF reliability 成功。",
            "如果时间允许，继续尝试从 Wogan/Apple 中筛选高相似果蔬困难子集，避免只依赖少量精品苹果样本。",
        ],
    )

    add_heading(doc, "九、关键文件路径", 1)
    add_table(
        doc,
        ["内容", "路径"],
        [
            ["Wogan open-set seed=2027", "outputs/RotTrans/wogan_open_set_stage18_4090/wogan_open_set_stage18_test_summary.tsv"],
            ["Fruit ARF-MC", "outputs/RotTrans/fruit_arf_mc_stage19_3090/fruit_arf_mc_strategy_table.tsv"],
            ["Wildlife ARF-MC", "outputs/RotTrans/arf_mc_stage19fast_4090/"],
            ["Wildlife 六数据集表", "outputs/RotTrans/region_rot_six_dataset_summary.csv"],
            ["Wogan 可视化", "outputs/analysis/wogan_hf_reliability_visuals_stage17/"],
            ["Removed high 可视化", "outputs/analysis/hf_removed_high_visuals/"],
        ],
    )

    doc.save(DOCX)
    MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(DOCX)
    print(MD)


if __name__ == "__main__":
    build()

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


OUT_DIR = Path("outputs/reports/midterm_hf_reliability")
DOCX = OUT_DIR / "midterm_hf_reliability_report.docx"
MD = OUT_DIR / "midterm_hf_reliability_report.md"


WOGAN_OPEN_5 = [
    ["RotTrans", "92.72 +/- 2.46", "94.71 +/- 2.99", "88.31 +/- 3.36"],
    ["AdaFreq", "76.17 +/- 11.35", "73.92 +/- 13.63", "69.12 +/- 13.56"],
    ["HF no region", "95.45 +/- 0.90", "97.25 +/- 1.28", "92.37 +/- 1.28"],
    ["HF reliability only", "95.10 +/- 1.32", "96.47 +/- 1.32", "92.09 +/- 2.02"],
]

WILDLIFE_5 = [
    ["Zebra", "HF no region", "60.41 +/- 1.28", "85.56 +/- 1.09", "31.36 +/- 0.76"],
    ["Zebra", "HF reliability only", "61.16 +/- 0.22", "85.97 +/- 0.34", "31.95 +/- 0.15"],
    ["Seal", "HF no region", "27.64 +/- 5.31", "67.92 +/- 11.47", "9.86 +/- 0.60"],
    ["Seal", "HF reliability only", "31.94 +/- 2.42", "75.89 +/- 1.80", "10.38 +/- 0.35"],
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

APPLE_FUSION = [
    ["RotTrans/base alpha=0.0", "99.14", "98.57", "99.14", "96.09", "93.75", "96.09", "98.74", "97.93", "98.74"],
    ["AdaFreq/aux alpha=1.0", "99.29", "98.57", "99.29", "96.88", "93.75", "96.88", "98.97", "97.93", "98.97"],
    ["fixed alpha=0.5", "99.76", "99.52", "99.76", "96.88", "93.75", "96.88", "99.38", "98.76", "99.38"],
    ["fixed alpha=0.7", "99.52", "99.05", "99.52", "98.44", "96.88", "98.44", "99.38", "98.76", "99.38"],
    ["learnable global alpha", "99.52", "99.05", "99.52", "98.44", "96.88", "98.44", "99.17", "98.35", "99.17"],
    ["ARF-MC sim/conf", "99.76", "99.52", "99.76", "96.88", "93.75", "96.88", "99.59", "99.17", "99.59"],
]

WILDLIFE_ARF = [
    ["RotTrans/base alpha=0.0", "51.81", "84.48", "25.29"],
    ["AdaFreq/aux alpha=1.0", "52.58", "88.92", "24.06"],
    ["fixed alpha=0.5", "54.33", "88.92", "25.78"],
    ["fixed alpha=0.7", "54.39", "89.80", "25.35"],
    ["learnable global alpha", "54.91", "89.90", "25.48"],
    ["ARF-MC sim only", "55.29", "89.92", "25.80"],
]

COMPLEMENT = [
    ["Giraffe", "92.40%", "2.61%", "1.90%", "3.09%"],
    ["Panda", "93.75%", "1.72%", "2.32%", "2.21%"],
    ["Seal", "55.44%", "5.77%", "24.56%", "14.23%"],
    ["Zebra", "82.82%", "3.41%", "2.48%", "11.29%"],
]

VISUALS = [
    ("图1 Wogan 高频 mask 可视化", Path("outputs/analysis/hf_removed_high_visuals/wogan/wogan_hf_removed_high_contact.jpg")),
    ("图2 Zebra 高频 mask 可视化", Path("outputs/analysis/hf_removed_high_visuals/zebra/zebra_hf_removed_high_contact.jpg")),
    ("图3 Seal 高频 mask 可视化", Path("outputs/analysis/hf_removed_high_visuals/seal/seal_hf_removed_high_contact.jpg")),
    ("图4 Wogan HF reliability Top-k 案例", Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/topk_hf_reliability_contact.jpg")),
    ("图5 Wogan AdaFreq 失败案例对比", Path("outputs/analysis/wogan_hf_reliability_visuals_stage17/topk_adafreq_failure_contact.jpg")),
]


md_lines: list[str] = []


def md(line: str = "") -> None:
    md_lines.append(line)


def shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_font(run, size: float | None = None, bold: bool | None = None) -> None:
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
    doc.add_paragraph(text)
    md(text)
    md()


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")
        md(f"- {item}")
    md()


def add_numbered(doc: Document, items: list[str]) -> None:
    for index, item in enumerate(items, start=1):
        doc.add_paragraph(item, style="List Number")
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
            if p.runs:
                p.runs[0].bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph()
    md("| " + " | ".join(headers) + " |")
    md("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        md("| " + " | ".join(row) + " |")
    md()


def add_picture(doc: Document, title: str, path: Path, width: float = 6.45) -> None:
    doc.add_paragraph(title, style="Caption")
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        md(f"![{title}]({path.as_posix()})")
    else:
        doc.add_paragraph(f"[图片缺失] {path}")
        md(f"[图片缺失] {path.as_posix()}")
    md()


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "Caption"]:
        style = doc.styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    doc.styles["Normal"].font.size = Pt(10.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("果蔬个体重识别中期汇报：高频可靠性约束与跨域验证")
    set_font(run, 18, True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(subtitle.add_run("实验阶段总结 | 2026-06-15"), 10, False)

    md("# 果蔬个体重识别中期汇报：高频可靠性约束与跨域验证")
    md("实验阶段总结 | 2026-06-15")
    md()

    add_heading(doc, "一、研究背景与当前问题", 1)
    add_para(
        doc,
        "课题目标是面向果蔬个体重识别，重点场景包括苹果和沃柑。实验过程中发现，普通苹果数据集背景干净、视角受控，基线模型已接近饱和；仅依赖苹果难以充分证明算法有效性。因此，实验逐步扩展到沃柑、野生动物个体重识别数据集，并设计 open-set 和多随机种子实验检验方法稳定性。",
    )
    add_bullets(
        doc,
        [
            "苹果 normal split 上基线已非常高，适合作为边界分析，不适合作为唯一主结论。",
            "沃柑数据更接近果蔬细粒度识别的实际困难：个体差异弱、反光和背景残留明显、高频线索容易被噪声干扰。",
            "野生动物数据集用于验证算法是否具备跨物种、跨纹理场景的通用性，尤其关注 Zebra 和 Seal。",
            "当前主线不是简单融合两个模型，而是提出训练阶段的高频可靠性约束机制，并以推理阶段 ARF-MC 作为扩展探索。",
        ],
    )

    add_heading(doc, "二、算法主线：HF reliability only", 1)
    add_para(
        doc,
        "当前最适合作为论文主方法的是 HF reliability only，即在 RotTrans 主干上加入高频辅助分支，并对高频辅助损失进行可靠性加权。它不是 AdaFreq 主干，而是在 RotTrans 框架中引入高频 mask 分支和高频一致性/分类/三元组辅助监督。",
    )
    add_heading(doc, "2.1 高频分支与可靠性分数", 2)
    add_para(
        doc,
        "对输入图像或特征响应计算高频区域，按照 HF_MASK_RATIO=0.50 选取高频响应较强的网格区域，形成高频 mask。可靠性分数主要由高频区域面积与连通性构成，可概括为：R_hf = sqrt(area) x connectivity。其中 area 表示被选中高频区域比例，connectivity 表示最大连通区域占所有选中区域的比例。",
    )
    add_heading(doc, "2.2 损失加权机制", 2)
    add_para(
        doc,
        "高频辅助损失按可靠性缩放：scale = min_scale + (1 - min_scale) x R_hf，当前 min_scale=0.25。高可靠样本保留更强高频监督，低可靠样本降低高频监督强度，避免模型过度学习反光、边缘和背景高频。",
    )
    add_bullets(
        doc,
        [
            "HF no region：有高频辅助分支，但没有 reliability 加权，是最重要的内部对照。",
            "HF reliability only：在 HF no region 基础上加入高频可靠性加权，是当前主方法。",
            "rotation reliability only / dual reliability：用于验证区域旋转一致性分量是否有额外贡献。",
            "AdaFreq：提供“高频细节有价值”的启发，但在沃柑上训练波动较大，说明单纯增强高频并不稳定。",
        ],
    )

    add_heading(doc, "三、实验内容与数据设置", 1)
    add_table(
        doc,
        ["实验组", "数据集", "设置", "目的"],
        [
            ["Apple", "普通苹果 + 少量困难苹果", "Normal / Hard / Mixed", "验证果蔬主场景，但结果接近饱和，主要作为边界分析"],
            ["Wogan closed-set", "扩充后沃柑 139 ID", "同 ID 训练/查询/图库", "观察 YOLO 裁剪后果蔬细粒度识别难度"],
            ["Wogan open-set", "97 train ID / 21 val ID / 21 test ID", "test 内 2 gallery / rest query，train/test ID 不重叠", "检验训练未见过沃柑个体上的泛化能力"],
            ["Wildlife 5Seed", "Zebra / Seal", "HF no region vs HF reliability only，5 seeds", "验证可靠性机制是否降低高频分支训练方差"],
            ["ARF-MC 扩展", "Apple / Wogan / Wildlife", "RotTrans 与 AdaFreq 距离级多度量组合", "探索推理阶段可靠性校准机制"],
            ["可视化分析", "Wogan / Zebra / Seal", "FFT high / selected mask / masked high / removed high", "解释 mask 选择与可靠性分数含义"],
        ],
    )

    add_heading(doc, "四、主要实验结果", 1)
    add_heading(doc, "4.1 Wogan open-set 5Seed", 2)
    add_para(
        doc,
        "该实验是目前最严格的沃柑设置：训练 ID 与测试 ID 不重叠，测试集中每个 ID 取 2 张 gallery，其余作为 query。结果显示 HF 系列显著优于 RotTrans 和 AdaFreq，说明高频辅助机制对未见过沃柑个体有较强泛化能力。",
    )
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_OPEN_5)
    add_bullets(
        doc,
        [
            "HF no region 在 open-set 上取得 95.45 mAP，明显高于 RotTrans 的 92.72 和 AdaFreq 的 76.17。",
            "HF reliability only 与 HF no region 非常接近，但在该设置下未超过 HF no region，说明 Wogan open-set 中“高频辅助本身”是主要收益来源。",
            "AdaFreq 方差较大，说明单纯依赖高频专家在沃柑上不稳定。",
        ],
    )

    add_heading(doc, "4.2 Wildlife 5Seed 稳定性", 2)
    add_para(
        doc,
        "为了证明 reliability 不是偶然涨点，在 Zebra 和 Seal 上补充 5 seeds，只比较 HF no region 与 HF reliability only。结果表明 reliability 不仅提高平均性能，而且明显降低标准差。",
    )
    add_table(doc, ["数据集", "方法", "mAP", "Rank-1", "mINP"], WILDLIFE_5)
    add_bullets(
        doc,
        [
            "Zebra：mAP 从 60.41+/-1.28 提升到 61.16+/-0.22，标准差大幅下降。",
            "Seal：mAP 从 27.64+/-5.31 提升到 31.94+/-2.42，Rank-1 标准差从 11.47 降到 1.80。",
            "该结果强力支持“高频可靠性加权降低训练波动”的论点。",
        ],
    )

    add_heading(doc, "4.3 Wogan YOLO 裁剪与扩充数据", 2)
    add_para(doc, "初始 27 个沃柑样本经 YOLO 裁剪后，HF reliability only 表现较好；扩充到 139 ID 后，任务难度明显提升，AdaFreq 下降明显。")
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_YOLO_27)
    add_table(doc, ["方法", "mAP", "Rank-1", "mINP"], WOGAN_MERGED_SINGLE)
    add_bullets(
        doc,
        [
            "27 ID 设置中，HF reliability only 为 82.04 mAP，高于 RotTrans 79.44 和 AdaFreq 74.54。",
            "139 ID 扩充后，HF no region / HF reliability / rotation reliability 均优于 AdaFreq，说明沃柑对 AdaFreq 的高频增强假设并不完全友好。",
            "沃柑中存在反光、果蒂、边缘和背景残留等非身份高频，容易干扰纯高频专家。",
        ],
    )

    add_heading(doc, "4.4 Apple 与推理阶段融合探索", 2)
    add_para(
        doc,
        "Apple 普通样本基线已经接近饱和，因此 Apple 更适合作为果蔬场景边界分析。推理融合实验表明 RotTrans 与 AdaFreq 确有互补性，但作为论文主贡献会偏弱，更适合作为扩展分析。",
    )
    add_table(
        doc,
        ["策略", "Normal mAP", "Normal R1", "Normal mINP", "Hard mAP", "Hard R1", "Hard mINP", "Mixed mAP", "Mixed R1", "Mixed mINP"],
        APPLE_FUSION,
    )
    add_para(doc, "在 wildlife 上，ARF-MC 和 learnable global alpha 也能超过单模型平均结果，但它依赖两个专家模型，推理成本较高，因此目前定位为“可靠性校准的推理扩展”，不是主方法。")
    add_table(doc, ["策略", "mAP", "Rank-1", "mINP"], WILDLIFE_ARF)

    add_heading(doc, "4.5 RotTrans 与 AdaFreq 互补性", 2)
    add_para(doc, "互补性分析统计每个 query 中两类专家谁能 Top-1 正确。Seal 上 AdaFreq 能补充 RotTrans 的比例最高，说明高频细节对斑点/纹理类数据更重要。")
    add_table(doc, ["数据集", "两者都对", "RotTrans 对/AdaFreq 错", "RotTrans 错/AdaFreq 对", "两者都错"], COMPLEMENT)

    add_heading(doc, "五、可视化分析", 1)
    add_para(
        doc,
        "可视化采用五列展示：original、FFT high、selected mask、masked high、removed high。其中 selected mask 中黑色表示未选中区域，白色/灰色表示被选中的高频区域，绿色表示最大连通区域。masked high 和 removed high 与 FFT high 使用同一归一化尺度，因此能直观看到 mask 保留与去除的高频能量。",
    )
    add_bullets(
        doc,
        [
            "Wogan：removed high 常包含边缘、反光和背景残留，说明沃柑高频并不总是可靠身份线索。",
            "Zebra：可靠高频通常沿条纹成片分布，connectivity 高，符合高频可靠性假设。",
            "Seal：可靠性加权能降低分散噪声高频的影响，和 5Seed 稳定性结果一致。",
        ],
    )
    for title, path in VISUALS[:3]:
        add_picture(doc, title, path)
    add_para(doc, "此外，Top-k 检索案例图用于展示 HF reliability 相对 HF no region 的成功/失败样本，以及 AdaFreq 在沃柑上受到光斑、边缘和外观相似区域干扰的情况。")
    for title, path in VISUALS[3:]:
        add_picture(doc, title, path)

    add_heading(doc, "六、阶段性结论", 1)
    add_numbered(
        doc,
        [
            "HF reliability only 可以作为当前论文主方法：它是单模型训练阶段机制，不依赖双专家推理，创新点比简单融合更清晰。",
            "在 Wogan open-set 中，HF 系列显著优于 RotTrans 和 AdaFreq，证明高频辅助机制对未见过果蔬个体有效。",
            "在 Zebra 和 Seal 的 5Seed 实验中，HF reliability only 同时提升均值并降低方差，直接支撑“可靠性降低高频训练波动”。",
            "Apple 数据集结果接近饱和，应作为果蔬主场景和边界分析，不宜单独作为算法有效性的核心证据。",
            "AdaFreq 在沃柑上不稳定，说明果蔬高频中混有反光、边缘、果蒂和背景残留等非身份线索，可靠性校准是必要的。",
            "ARF-MC/learnable alpha 证明 RotTrans 与 AdaFreq 存在互补性，但目前更适合作为扩展实验，而不是主方法。",
        ],
    )

    add_heading(doc, "七、下一步计划", 1)
    add_bullets(
        doc,
        [
            "补齐 Wogan 2gallery/rest-query 设置下 HF no region、HF reliability only、rotation reliability only、dual reliability 的多 seed 汇总表。",
            "进一步做 HF_MASK_RATIO、min_scale、area-only/connectivity-only/full reliability 的参数和公式消融。",
            "整理 Wogan open-set 和 Wildlife 5Seed 为论文主表，Apple 与 ARF-MC 放入扩展分析。",
            "从 Wogan 中筛选高相似普通沃柑/苹果子集，作为更正式的果蔬困难子集。",
            "继续完善可视化：成功案例、失败案例、高/低 reliability 对比，以及 removed high 对反光/背景高频的解释。",
        ],
    )

    add_heading(doc, "附录：关键文件路径", 1)
    add_table(
        doc,
        ["内容", "路径"],
        [
            ["Wogan open-set 5Seed", "outputs/RotTrans/wogan_open_set_stage19_multiseed_4090, outputs/RotTrans/wogan_open_set_stage19_multiseed_3090"],
            ["Wildlife 5Seed", "outputs/RotTrans/wildlife_hf_reliability_5seed_stage20_4090_zebra, outputs/RotTrans/wildlife_hf_reliability_5seed_stage20_3090_seal"],
            ["高频 removed high 可视化", "outputs/analysis/hf_removed_high_visuals"],
            ["Wogan Top-k 可视化", "outputs/analysis/wogan_hf_reliability_visuals_stage17"],
            ["ARF-MC fruit", "outputs/RotTrans/fruit_arf_mc_stage19_3090"],
            ["ARF-MC wildlife", "outputs/RotTrans/arf_mc_stage19fast_4090"],
        ],
    )

    doc.save(DOCX)
    MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(DOCX)
    print(MD)


if __name__ == "__main__":
    build()

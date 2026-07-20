from __future__ import annotations

import fnmatch
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = Path(r"D:\REID_code_proj")
STAMP = "20260710"

RESULT_SUFFIXES = {
    ".json",
    ".tsv",
    ".csv",
    ".md",
    ".log",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".svg",
}

MODEL_SUFFIXES = {".pt", ".pth"}

SKIP_DIR_NAMES = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    "wandb",
}

SKIP_FILE_PATTERNS = {
    "*.pyc",
    "*.pyo",
    "*.tmp",
    "*.bak",
    "events.out.tfevents*",
}


@dataclass
class ManifestRow:
    kind: str
    category: str
    source: str
    destination: str
    files: int
    bytes: int
    status: str
    note: str = ""


manifest: list[ManifestRow] = []


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def should_skip_dir(name: str) -> bool:
    return name in SKIP_DIR_NAMES


def should_skip_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in SKIP_FILE_PATTERNS)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_manifest() -> None:
    out = DEST / f"EXPORT_MANIFEST_{STAMP}.tsv"
    ensure_parent(out)
    lines = [
        "\t".join(
            [
                "timestamp",
                "kind",
                "category",
                "source",
                "destination",
                "files",
                "bytes",
                "status",
                "note",
            ]
        )
    ]
    now = datetime.now().isoformat(timespec="seconds")
    for row in manifest:
        lines.append(
            "\t".join(
                [
                    now,
                    row.kind,
                    row.category,
                    row.source,
                    row.destination,
                    str(row.files),
                    str(row.bytes),
                    row.status,
                    row.note.replace("\t", " ").replace("\n", " "),
                ]
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_file(src: Path, dst: Path, category: str, note: str = "") -> tuple[int, int]:
    if not src.exists():
        manifest.append(
            ManifestRow("file", category, rel(src), str(dst), 0, 0, "missing", note)
        )
        return 0, 0
    ensure_parent(dst)
    shutil.copy2(src, dst)
    size = src.stat().st_size
    manifest.append(
        ManifestRow("file", category, rel(src), str(dst), 1, size, "copied", note)
    )
    return 1, size


def copy_tree(
    src: Path,
    dst: Path,
    category: str,
    note: str = "",
    include_suffixes: set[str] | None = None,
    exclude_suffixes: set[str] | None = None,
    exclude_path_patterns: set[str] | None = None,
) -> tuple[int, int]:
    if not src.exists():
        manifest.append(
            ManifestRow("tree", category, rel(src), str(dst), 0, 0, "missing", note)
        )
        return 0, 0

    files = 0
    bytes_total = 0
    for root, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d)]
        root_path = Path(root)
        rel_dir = root_path.relative_to(src)
        for filename in filenames:
            if should_skip_file(filename):
                continue
            in_file = root_path / filename
            rel_file = str((rel_dir / filename)).replace("\\", "/").lower()
            if exclude_path_patterns and any(fnmatch.fnmatch(rel_file, pat.lower()) for pat in exclude_path_patterns):
                continue
            suffix = in_file.suffix.lower()
            if include_suffixes is not None and suffix not in include_suffixes:
                continue
            if exclude_suffixes is not None and suffix in exclude_suffixes:
                continue
            out_file = dst / rel_dir / filename
            ensure_parent(out_file)
            shutil.copy2(in_file, out_file)
            files += 1
            bytes_total += in_file.stat().st_size

    manifest.append(
        ManifestRow(
            "tree",
            category,
            rel(src),
            str(dst),
            files,
            bytes_total,
            "copied" if files else "empty",
            note,
        )
    )
    return files, bytes_total


def method_name_for_result(path: Path, source_label: str = "") -> str:
    text = str(path).lower().replace("\\", "/")
    name = path.name.lower()
    label = source_label.lower()

    if "editor" in label or "/outputs/editor/" in text or "editor_" in name:
        return "EDITOR"
    if "oasch" in label or "spatial" in label or "oasch" in text or "color_spatial" in text or "spatial_color" in text:
        return "OASCH"
    if "vit_plain" in name or "plain_vit" in name:
        return "ViT_Plain"
    if "hfa_rw_cdeltae" in name or "cdeltae" in text or "ccr" in text:
        return "HFA_RW_Color"
    if "hfa_norw" in name or "hfa_no_rw" in name or "norw" in name:
        return "HFA_NoRW"
    if "hfa_rw" in name:
        return "HFA_RW"
    if "adafreq" in label or "adafreq" in name or "/outputs/adafreq/" in text:
        return "AdaFreq"
    if "transreid" in label or "transreid" in name or "/outputs/transreid/" in text:
        return "TransReID"
    if "rottrans" in name:
        return "RotTrans"
    return "Summary_Mixed"


def copy_results_by_algorithm(src: Path, source_label: str) -> None:
    if not src.exists():
        manifest.append(
            ManifestRow(
                "result_split",
                "results/reid/by_algorithm",
                rel(src),
                "",
                0,
                0,
                "missing",
                source_label,
            )
        )
        return

    copied: dict[str, tuple[int, int]] = {}
    for root, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d)]
        root_path = Path(root)
        rel_dir = root_path.relative_to(src)
        for filename in filenames:
            in_file = root_path / filename
            if should_skip_file(filename):
                continue
            if in_file.suffix.lower() not in RESULT_SUFFIXES:
                continue
            method = method_name_for_result(in_file, source_label)
            out_file = DEST / "results" / "reid" / method / source_label / rel_dir / filename
            ensure_parent(out_file)
            shutil.copy2(in_file, out_file)
            old_files, old_bytes = copied.get(method, (0, 0))
            copied[method] = (old_files + 1, old_bytes + in_file.stat().st_size)

    for method, (files, bytes_total) in sorted(copied.items()):
        manifest.append(
            ManifestRow(
                "result_split",
                f"results/reid/{method}",
                rel(src),
                str(DEST / "results" / "reid" / method / source_label),
                files,
                bytes_total,
                "copied",
                source_label,
            )
        )


def copy_datasets() -> None:
    dataset_maps = [
        ("datasets/apple/raw_apple350", ROOT / "data" / "apple350", "Apple raw/source dataset"),
        ("datasets/apple/mixed_reid", ROOT / "data_fastreid_mixed", "Apple mixed ReID input"),
        (
            "datasets/wogan/yolo_raw_bbox",
            ROOT / "data" / "wogan_merged_yolo_bbox_v1",
            "Wogan YOLO/raw bbox ReID input",
        ),
        ("datasets/corn/raw_reid", ROOT / "data" / "玉米dataset", "Corn raw ReID dataset"),
        (
            "datasets/corn/yolo_box_crop",
            ROOT / "data" / "corn_yolo_box_reid_rotated_v1",
            "Corn YOLO-box crop ReID input",
        ),
        (
            "datasets/corn/yolo_seg_white",
            ROOT / "data" / "corn_yolo_box_seg_full_yumi_v5_seg_merged_img960",
            "Corn YOLO-box + YOLO-seg white ReID input",
        ),
        (
            "datasets/corn/yolo_box_training_dataset",
            ROOT / "data" / "corn_yolo_box_from_visible_v3_dataset",
            "Corn YOLO box training dataset",
        ),
        (
            "datasets/corn/yolo_seg_training_dataset",
            ROOT / "data" / "corn_yolo_visible_merged_v5_dataset",
            "Corn visible YOLO-seg training dataset",
        ),
        (
            "datasets/corn/yolo_seg_annotations",
            ROOT / "data" / "corn_yolo_visible_merged_v5_annotations",
            "Corn visible YOLO-seg annotation source",
        ),
    ]
    for dst_rel, src, note in dataset_maps:
        copy_tree(src, DEST / dst_rel, "datasets", note)


def copy_code() -> None:
    paper_script_excludes = {
        "*wildlife*",
        "*panda*",
        "*tiger*",
        "*seal*",
        "*zebra*",
        "*leopard*",
        "*giraffe*",
        "*whaleshark*",
        "*kaggle*",
        "*arf*",
        "*animal*",
        "*prai*",
        "*debug*",
        "*smoke*",
        "__pycache__/*",
        "*/__pycache__/*",
    }
    copy_tree(
        ROOT / "scripts",
        DEST / "code" / "core" / "scripts",
        "code/core",
        "Project experiment scripts, filtered for paper fruit/vegetable experiments",
        exclude_path_patterns=paper_script_excludes,
    )
    copy_tree(ROOT / "tools", DEST / "code" / "core" / "tools", "code/core", "Annotation and diagnostic tools")
    copy_tree(ROOT / "docs", DEST / "code" / "core" / "docs", "code/core", "Project docs")
    copy_tree(
        ROOT / "tests",
        DEST / "code" / "core" / "tests",
        "code/core",
        "Project tests, filtered for paper fruit/vegetable experiments",
        exclude_path_patterns=paper_script_excludes,
    )

    for name in ["TransReID", "RotTrans", "AdaFreq", "EDITOR", "fast-reid"]:
        copy_tree(
            ROOT / "third_party" / name,
            DEST / "code" / "third_party" / name,
            "code/third_party",
            f"Baseline project: {name}",
        )

    visual_groups = {
        "paper_figures": [
            "make_paper_oasch_visuals_cn.py",
            "make_corn60_color_case_final_cn.py",
            "make_corn82_color_case_cn.py",
            "make_corn82_hist_case_cn.py",
            "make_corn82_hist_case_cn_clean.py",
            "make_lab_hsv_hist_selected_cases.py",
            "make_color_hist_candidate_sheet.py",
        ],
        "diagnostics": [
            "visualize_ccr_region_improvements.py",
            "visualize_corn_reid_good_bad_stage55.py",
            "visualize_corn_cdeltae_stage.py",
            "visualize_wogan_interpretability.py",
            "visualize_wogan_hf_reliability.py",
            "visualize_wogan_attention_regions.py",
            "visualize_wogan_adafreq_pigment_attention.py",
            "visualize_hf_mask_removed_high.py",
            "analyze_wogan_lab_color_nonhf_stage47.py",
            "analyze_wogan_c4_k25_diagnostics_stage48.py",
            "analyze_wogan_c4_candidate_stage49.py",
            "analyze_wogan_lab_darkspot_stage50.py",
            "evaluate_wogan_darkspot_annotation_alignment.py",
        ],
        "segmentation_quality": [
            "make_corn_yolo_seg_prediction_sheet.py",
            "make_corn_yolo_seg_v1_v2_compare_sheet.py",
            "make_corn_pipeline_case_sheets.py",
            "make_corn_box_seg_quality_sheets.py",
            "analyze_corn_yolo_seg_versions.py",
            "compare_corn_seg_versions.py",
            "evaluate_corn_sam_vs_yoloseg.py",
            "evaluate_corn_yolo_box_on_visible_annotations.py",
        ],
    }
    for group, names in visual_groups.items():
        for name in names:
            copy_file(
                ROOT / "scripts" / name,
                DEST / "code" / "paper_visualization_scripts" / group / name,
                "code/paper_visualization_scripts",
                f"Visualization script group: {group}",
            )


def copy_models() -> None:
    copy_tree(ROOT / "weights", DEST / "models" / "pretrained" / "weights", "models/pretrained", "Pretrained ReID weights")
    for name in ["yolo11n.pt", "yolo11n-seg.pt", "yolo26n.pt"]:
        copy_file(ROOT / name, DEST / "models" / "yolo_base" / name, "models/yolo_base", "YOLO base weight")

    yolo_runs = [
        (
            ROOT
            / "runs"
            / "detect"
            / "runs"
            / "detect"
            / "runs"
            / "corn_yolo_box"
            / "corn_yolo_box_from_visible_v3_cuda",
            DEST / "models" / "yolo_trained" / "corn_yolo_box_from_visible_v3_cuda",
            "Corn YOLO-box trained run",
        ),
        (
            ROOT
            / "runs"
            / "segment"
            / "runs"
            / "segment"
            / "runs"
            / "corn_yolo_seg"
            / "visible_yolo11n_seg_v5_merged_img960",
            DEST / "models" / "yolo_trained" / "corn_yolo_seg_visible_v5_merged_img960",
            "Corn YOLO-seg trained run",
        ),
    ]
    for src, dst, note in yolo_runs:
        copy_tree(src, dst, "models/yolo_trained", note)

    reid_checkpoint_files = [
        (
            ROOT / "outputs" / "RotTrans" / "apple350_vit_rottrans_stride_b8_e20" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "RotTrans" / "apple350_vit_rottrans_stride_b8_e20" / "transformer_20.pth",
            "Apple RotTrans checkpoint",
        ),
        (
            ROOT / "outputs" / "RotTrans" / "apple350_hard_mixed_vit_rottrans_stride_b8_e20" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "RotTrans" / "apple350_hard_mixed_vit_rottrans_stride_b8_e20" / "transformer_20.pth",
            "Apple mixed RotTrans checkpoint",
        ),
        (
            ROOT / "outputs" / "RotTrans" / "apple350_vit_rottrans_hf_consistency_b8_e20" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "HFA_RW" / "apple350_vit_rottrans_hf_consistency_b8_e20" / "transformer_20.pth",
            "Apple HFA checkpoint",
        ),
        (
            ROOT / "outputs" / "AdaFreq" / "apple350_vit_adafreq_stride_b8_e20" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "AdaFreq" / "apple350_vit_adafreq_stride_b8_e20" / "transformer_20.pth",
            "Apple AdaFreq checkpoint",
        ),
        (
            ROOT / "outputs" / "TransReID" / "apple350_vit_transreid_stride_b8" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "TransReID" / "apple350_vit_transreid_stride_b8" / "transformer_20.pth",
            "Apple TransReID checkpoint",
        ),
        (
            ROOT / "outputs" / "TransReID" / "apple350_hard_mixed_vit_transreid_stride_e30" / "transformer_20.pth",
            DEST / "models" / "reid_checkpoints" / "TransReID" / "apple350_hard_mixed_vit_transreid_stride_e30" / "transformer_20.pth",
            "Apple mixed TransReID checkpoint",
        ),
    ]
    for src, dst, note in reid_checkpoint_files:
        copy_file(src, dst, "models/reid_checkpoints", note)

    for src in (ROOT / "outputs" / "EDITOR").glob("fruit_selfremoval_stage57_*/*/seed*/EDITOR_20.pth"):
        rel_part = src.relative_to(ROOT / "outputs" / "EDITOR")
        copy_file(
            src,
            DEST / "models" / "reid_checkpoints" / "EDITOR" / rel_part,
            "models/reid_checkpoints/EDITOR",
            "EDITOR trained checkpoint",
        )


def copy_results() -> None:
    copy_tree(ROOT / "outputs" / "reports", DEST / "results" / "reports", "results/reports", "Merged result reports")

    for method in [
        "TransReID",
        "RotTrans",
        "AdaFreq",
        "HFA_NoRW",
        "HFA_RW",
        "HFA_RW_Color",
        "OASCH",
        "ViT_Plain",
        "EDITOR",
        "Summary_Mixed",
    ]:
        (DEST / "results" / "reid" / method).mkdir(parents=True, exist_ok=True)

    result_sources = [
        (ROOT / "outputs" / "TransReID", "direct_transreid_outputs"),
        (ROOT / "outputs" / "AdaFreq", "direct_adafreq_outputs"),
        (ROOT / "outputs" / "RotTrans" / "apple_mixed_selfremoval_stage58_4090", "apple_mixed_stage58"),
        (ROOT / "outputs" / "RotTrans" / "corn_yolobox_selfremoval_stage56_4090", "corn_yolobox_stage56"),
        (
            ROOT / "outputs" / "RotTrans" / "corn_yolobox_selfremoval_stage56_4090_hfa_norw_only_3090",
            "corn_yolobox_stage56_hfa_norw_only",
        ),
        (ROOT / "outputs" / "RotTrans" / "corn_yoloseg_selfremoval_stage55_4090", "corn_yoloseg_stage55"),
        (
            ROOT / "outputs" / "RotTrans" / "corn_yoloseg_selfremoval_stage55_4090_hfa_norw_only",
            "corn_yoloseg_stage55_hfa_norw_only",
        ),
        (ROOT / "outputs" / "RotTrans" / "corn_yoloseg_color_spatial_stage61_4090", "corn_oasch_stage61"),
        (ROOT / "outputs" / "RotTrans" / "wogan_open_set_self_removal_stage25_combined", "wogan_raw_hfa_stage25"),
        (
            ROOT
            / "outputs"
            / "RotTrans"
            / "wogan_object_aware_hfa_rw_stage30_sam_3seed_full_selfremoval",
            "wogan_sam_hfa_stage30",
        ),
        (ROOT / "outputs" / "RotTrans" / "wogan_raw_selfremoval_stage59_transreid_3090", "wogan_raw_transreid_stage59"),
        (
            ROOT / "outputs" / "RotTrans" / "wogan_sam_preproc_baselines_stage42_3090_selfremoval_baselines",
            "wogan_sam_baselines_stage42",
        ),
        (ROOT / "outputs" / "RotTrans" / "wogan_raw_cdeltae_stage60_combined", "wogan_raw_color_stage60"),
        (ROOT / "outputs" / "RotTrans" / "wogan_samwhite_color_spatial_stage61_4090", "wogan_oasch_stage61"),
        (ROOT / "outputs" / "EDITOR" / "fruit_selfremoval_stage57_3090", "editor_stage57_3090"),
        (ROOT / "outputs" / "EDITOR" / "fruit_selfremoval_stage57_4090", "editor_stage57_4090"),
    ]

    for src, label in result_sources:
        copy_tree(
            src,
            DEST / "results" / "source_selected" / label,
            "results/source_selected",
            f"Filtered source snapshot: {label}",
            include_suffixes=RESULT_SUFFIXES,
        )
        copy_results_by_algorithm(src, label)

    visual_dirs = [
        "paper_oasch_visuals",
        "paper_color_branch_visuals",
        "spatial_color_stage66_aligned_4090",
        "spatial_color_stage66_aligned_wogan_4090",
        "spatial_color_stage67_yolobox_auto_fgmask_4090",
        "spatial_color_stage67_yolobox_nomask_4090",
        "corn_ccr_region_improvement_visuals_seed1234_stage64",
        "ccr_region_stage63_3seed_4090",
        "wogan44_color_branch_check",
        "corn_sam_vs_yoloseg_v1_4090",
        "corn_yolo_box_seg_v4_vs_v5_merged_img960",
        "corn_yolo_box_seg_full_yumi_v5_seg_merged_img960",
        "wogan_stage47_lab_color_nonhf",
        "wogan_stage48_c4_k25_diagnostics",
        "wogan_stage49_c4_candidate_diagnostics",
        "wogan_stage50_lab_darkspot",
        "wogan_stage51_annotation_alignment_sam_fine",
    ]
    for name in visual_dirs:
        copy_tree(
            ROOT / "outputs" / "analysis" / name,
            DEST / "results" / "visualizations" / name,
            "results/visualizations",
            f"Analysis/figure directory: {name}",
            include_suffixes=RESULT_SUFFIXES,
        )


def write_readme() -> None:
    text = f"""# REID_code_proj clean export ({STAMP})

This directory is a clean archive copied from:

`{ROOT}`

The original experiment workspace was not deleted or modified. This export is organized by dataset and algorithm so paper materials are easier to inspect.

## Main structure

- `datasets/apple`: Apple raw and mixed ReID inputs.
- `datasets/wogan`: Wogan YOLO/raw bbox ReID input.
- `datasets/corn`: Corn raw, YOLO-box crop, YOLO-seg white, and YOLO training/annotation data.
- `code/core`: Local experiment scripts, tools, docs, and tests.
- `code/third_party`: Baseline projects: TransReID, RotTrans, AdaFreq, EDITOR, and fast-reid.
- `models/pretrained`: ReID pretrained weights.
- `models/yolo_base`: YOLO base weights.
- `models/yolo_trained`: Corn YOLO-box and YOLO-seg trained runs.
- `models/reid_checkpoints`: Locally available trained ReID checkpoints.
- `results/reports`: Merged tables and experiment reports.
- `results/reid`: Results split by algorithm name instead of the original `outputs/RotTrans` bucket.
- `results/source_selected`: Filtered snapshots of selected source result directories.
- `results/visualizations`: Paper figures and key diagnostic visualizations.

## Algorithm result folders

- `results/reid/TransReID`
- `results/reid/RotTrans`
- `results/reid/AdaFreq`
- `results/reid/HFA_NoRW`
- `results/reid/HFA_RW`
- `results/reid/HFA_RW_Color`
- `results/reid/OASCH`
- `results/reid/ViT_Plain`
- `results/reid/EDITOR`
- `results/reid/Summary_Mixed`

`Summary_Mixed` stores merged summary files that contain multiple algorithms in one table.

## Notes

- This export copies files. It does not remove the original files from `D:\\Fruit_reid_transformer`.
- Large unrelated historical outputs for animals, vehicles, and public benchmark debugging are intentionally excluded.
- Remote server experiments that have not been synced to this local workspace are not included yet.
- Full copy details are recorded in `EXPORT_MANIFEST_{STAMP}.tsv`.
"""
    out = DEST / f"README_{STAMP}.md"
    ensure_parent(out)
    out.write_text(text, encoding="utf-8")
    manifest.append(
        ManifestRow("file", "readme", "", str(out), 1, len(text.encode("utf-8")), "written", "Clean export README")
    )


def write_start_here() -> None:
    text = """REID_code_proj clean export - 20260710

本次新整理的入口：
- datasets\\apple, datasets\\wogan, datasets\\corn：论文用数据集，已按数据集拆分。
- code\\core：本项目脚本、工具、文档、测试。
- code\\third_party：TransReID / RotTrans / AdaFreq / EDITOR / fast-reid baseline 工程。
- models\\pretrained：ReID 预训练权重。
- models\\yolo_base：YOLO 基础权重。
- models\\yolo_trained：玉米 YOLO-box / YOLO-seg 训练权重。
- models\\reid_checkpoints：本地已有训练模型。
- results\\reid：按算法重新拆分后的实验结果。
- results\\reports：汇总表和实验报告。
- results\\visualizations：论文图和关键诊断图。
- results\\source_selected：选中的原始结果目录快照，仅用于追溯。

注意：根目录下旧的 data、以及 code/scripts、code/tools、models/pretrained_weights、results/analysis 等是之前导出的遗留目录。本次清理后的主入口请以上面的目录为准。
详细复制清单见：EXPORT_MANIFEST_20260710.tsv
"""
    out = DEST / "00_START_HERE_20260710.txt"
    ensure_parent(out)
    out.write_text(text, encoding="utf-8")
    manifest.append(
        ManifestRow("file", "readme", "", str(out), 1, len(text.encode("utf-8")), "written", "Start-here note")
    )


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    copy_datasets()
    copy_code()
    copy_models()
    copy_results()
    write_readme()
    write_start_here()
    write_manifest()

    total_files = sum(row.files for row in manifest if row.status in {"copied", "written"})
    total_bytes = sum(row.bytes for row in manifest if row.status in {"copied", "written"})
    print(f"Export destination: {DEST}")
    print(f"Manifest: {DEST / f'EXPORT_MANIFEST_{STAMP}.tsv'}")
    print(f"Copied/written files recorded: {total_files}")
    print(f"Total copied/written bytes: {total_bytes / (1024 ** 3):.2f} GiB")


if __name__ == "__main__":
    main()

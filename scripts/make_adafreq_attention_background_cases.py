from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop AdaFreq background-attention leakage cases from Wogan attention sheet.")
    parser.add_argument(
        "--attention-dir",
        type=Path,
        default=Path("outputs/analysis/wogan_attention_core_stage40"),
    )
    parser.add_argument("--num-cases", type=int, default=4)
    parser.add_argument("--cell", type=int, default=192)
    parser.add_argument("--label-h", type=int, default=28)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def select_adafreq_leakage_cases(rows: list[dict[str, str]], num_cases: int) -> list[dict[str, object]]:
    by_case: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_index"]][row["method"]] = row

    candidates: list[dict[str, object]] = []
    for case_index, methods in by_case.items():
        if not {"AdaFreq", "HFA-RW", "RA-v1"}.issubset(methods):
            continue
        ada = methods["AdaFreq"]
        hfa = methods["HFA-RW"]
        ra = methods["RA-v1"]
        ada_out = float(ada["outside_ratio"])
        hfa_out = float(hfa["outside_ratio"])
        ra_out = float(ra["outside_ratio"])
        candidates.append(
            {
                "case_index": int(case_index),
                "pid": ada["pid"],
                "path": ada["path"],
                "adafreq_inside_ratio": float(ada["inside_ratio"]),
                "adafreq_edge_ratio": float(ada["edge_ratio"]),
                "adafreq_outside_ratio": ada_out,
                "hfa_rw_outside_ratio": hfa_out,
                "ra_v1_outside_ratio": ra_out,
                "adafreq_minus_hfa_rw_outside": ada_out - hfa_out,
                "adafreq_minus_ra_v1_outside": ada_out - ra_out,
            }
        )

    # Prioritize strong background leakage, then cases where AdaFreq leaks more
    # than the two HFA variants.
    candidates.sort(
        key=lambda r: (
            float(r["adafreq_outside_ratio"]),
            float(r["adafreq_minus_hfa_rw_outside"]),
            float(r["adafreq_minus_ra_v1_outside"]),
        ),
        reverse=True,
    )
    return candidates[:num_cases]


def crop_full_comparison(sheet: Image.Image, cases: list[dict[str, object]], cell: int, label_h: int, out_path: Path) -> None:
    block_h = cell + label_h
    header_h = label_h
    columns = [
        ("Original", 0),
        ("HFA-RW", 2),
        ("RA-v1", 3),
        ("AdaFreq", 4),
    ]
    width = len(columns) * cell
    out = Image.new("RGB", (width, header_h + len(cases) * block_h), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    for out_col, (label, _src_col) in enumerate(columns):
        draw.text((out_col * cell + 5, 7), label, fill=(0, 0, 0))
    for row_idx, case in enumerate(cases):
        src_y = (int(case["case_index"]) + 1) * block_h
        dst_y = header_h + row_idx * block_h
        caption = (
            f"{case['pid']} | AdaFreq outside={float(case['adafreq_outside_ratio']):.3f}, "
            f"inside={float(case['adafreq_inside_ratio']):.3f}"
        )
        draw.rectangle((0, dst_y, width, dst_y + label_h), fill=(255, 255, 255))
        draw.text((5, dst_y + 7), caption, fill=(0, 0, 0))
        for out_col, (_label, src_col) in enumerate(columns):
            crop = sheet.crop((src_col * cell, src_y + label_h, (src_col + 1) * cell, src_y + block_h))
            out.paste(crop, (out_col * cell, dst_y + label_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, quality=95)


def crop_adafreq_only(sheet: Image.Image, cases: list[dict[str, object]], cell: int, label_h: int, out_path: Path) -> None:
    block_h = cell + label_h
    columns = [
        ("Original", 0),
        ("AdaFreq attention", 4),
    ]
    width = len(columns) * cell
    out = Image.new("RGB", (width, label_h + len(cases) * block_h), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    for out_col, (label, _src_col) in enumerate(columns):
        draw.text((out_col * cell + 5, 7), label, fill=(0, 0, 0))
    for row_idx, case in enumerate(cases):
        src_y = (int(case["case_index"]) + 1) * block_h
        dst_y = label_h + row_idx * block_h
        draw.rectangle((0, dst_y, width, dst_y + label_h), fill=(255, 255, 255))
        caption = (
            f"{case['pid']} | outside={float(case['adafreq_outside_ratio']):.3f}, "
            f"edge={float(case['adafreq_edge_ratio']):.3f}"
        )
        draw.text((5, dst_y + 7), caption, fill=(0, 0, 0))
        for out_col, (_label, src_col) in enumerate(columns):
            crop = sheet.crop((src_col * cell, src_y + label_h, (src_col + 1) * cell, src_y + block_h))
            out.paste(crop, (out_col * cell, dst_y + label_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    stats_path = args.attention_dir / "wogan_attention_region_stats.tsv"
    sheet_path = args.attention_dir / "wogan_attention_core_contact.jpg"
    rows = read_rows(stats_path)
    cases = select_adafreq_leakage_cases(rows, args.num_cases)
    sheet = Image.open(sheet_path).convert("RGB")

    out_full = args.attention_dir / "adafreq_attention_background_leak_cases.jpg"
    out_ada = args.attention_dir / "adafreq_attention_background_leak_adafreq_only.jpg"
    out_tsv = args.attention_dir / "adafreq_attention_background_leak_cases.tsv"
    crop_full_comparison(sheet, cases, args.cell, args.label_h, out_full)
    crop_adafreq_only(sheet, cases, args.cell, args.label_h, out_ada)
    write_rows(out_tsv, cases)
    print(
        {
            "full_comparison": str(out_full),
            "adafreq_only": str(out_ada),
            "cases": str(out_tsv),
            "num_cases": len(cases),
        }
    )


if __name__ == "__main__":
    main()

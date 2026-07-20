from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


NAME_RE = re.compile(r"(?P<protocol>[^_]+)__(?P<method>[^_].*?)__seed(?P<seed>\d+)\.json$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Wogan masked-input variant eval JSON files.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def read_rows(path: Path) -> list[dict[str, object]]:
    match = NAME_RE.match(path.name)
    if not match:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for result in payload.get("results", []):
        row = dict(match.groupdict())
        row["source"] = str(path)
        for key, value in result.items():
            row[key] = value
        rows.append(row)
    return rows


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = []
    for path in sorted(args.root.rglob("*.json")):
        rows.extend(read_rows(path))

    seed_fields = [
        "protocol",
        "method",
        "seed",
        "variant",
        "eval_mode",
        "num_query",
        "num_gallery",
        "same_image_removed",
        "mAP",
        "rank1",
        "mINP",
        "rank5",
        "rank10",
        "mAP_drop",
        "rank1_drop",
        "mINP_drop",
        "source",
    ]
    seed_path = args.out.with_name(args.out.stem + "_seed_rows.tsv")
    write_tsv(seed_path, rows, seed_fields)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["protocol"], row["method"], row["variant"])].append(row)

    summary_rows = []
    for (protocol, method, variant), items in sorted(grouped.items()):
        out = {
            "protocol": protocol,
            "method": method,
            "variant": variant,
            "n": len(items),
            "seeds": ",".join(sorted({str(item["seed"]) for item in items}, key=int)),
        }
        for metric in ("mAP", "rank1", "mINP", "mAP_drop", "rank1_drop", "mINP_drop"):
            vals = [float(item[metric]) for item in items if item.get(metric) not in ("", None)]
            m, s = mean_std(vals)
            out[f"{metric}_mean"] = m
            out[f"{metric}_std"] = s
        summary_rows.append(out)

    summary_fields = [
        "protocol",
        "method",
        "variant",
        "n",
        "seeds",
        "mAP_mean",
        "mAP_std",
        "rank1_mean",
        "rank1_std",
        "mINP_mean",
        "mINP_std",
        "mAP_drop_mean",
        "mAP_drop_std",
        "rank1_drop_mean",
        "rank1_drop_std",
        "mINP_drop_mean",
        "mINP_drop_std",
    ]
    write_tsv(args.out, summary_rows, summary_fields)
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

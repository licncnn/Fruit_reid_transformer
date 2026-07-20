from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def norm_path(value: str) -> str:
    return str(Path(value)).replace("\\", "/")


def check_manifest(manifest: Path, split: str) -> dict[str, object]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload.get("eval", {})
    if split not in eval_payload:
        raise KeyError(f"split {split!r} not in {manifest}; available={list(eval_payload)}")
    query = eval_payload[split].get("query", [])
    gallery = eval_payload[split].get("gallery", [])
    gallery_paths = {norm_path(item["path"]) for item in gallery}
    before = sum(1 for item in query if norm_path(item["path"]) in gallery_paths)
    query_pairs = {(str(item["pid"]), norm_path(item["path"])) for item in query}
    gallery_pairs = {(str(item["pid"]), norm_path(item["path"])) for item in gallery}
    self_removal = query_pairs == gallery_pairs and len(query) == len(gallery)
    if self_removal:
        after = 0
        effective_gallery = max(len(gallery) - 1, 0)
        removal_rule = "per-query diagonal path removal"
    else:
        after = before
        effective_gallery = len(gallery)
        removal_rule = "registered-gallery; manifest should already exclude query image"
    return {
        "protocol": manifest.stem,
        "split": split,
        "query_num": len(query),
        "gallery_num": len(gallery),
        "same_image_pairs_before_removal": before,
        "same_image_pairs_after_removal": after,
        "self_removal_detected": self_removal,
        "effective_gallery_per_query": effective_gallery,
        "removal_rule": removal_rule,
        "manifest": str(manifest),
    }


def parse_manifest_arg(value: str) -> tuple[Path, str, str]:
    parts = value.split("|")
    if len(parts) == 1:
        path = Path(parts[0])
        return path, "normal", path.stem
    if len(parts) == 2:
        path = Path(parts[0])
        return path, parts[1], path.stem
    path = Path(parts[0])
    return path, parts[1], parts[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity check same-image leakage in ReID manifests.")
    parser.add_argument("--manifest", action="append", required=True, help="path or path|split or path|split|label")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for raw in args.manifest:
        path, split, label = parse_manifest_arg(raw)
        row = check_manifest(path, split)
        row["label"] = label
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "label",
        "protocol",
        "split",
        "query_num",
        "gallery_num",
        "same_image_pairs_before_removal",
        "same_image_pairs_after_removal",
        "self_removal_detected",
        "effective_gallery_per_query",
        "removal_rule",
        "manifest",
    ]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

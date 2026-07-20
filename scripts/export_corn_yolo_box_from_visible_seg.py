from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def bbox_from_visible_polygons(
    polygons: list[dict],
    width: int,
    height: int,
    pad_ratio: float = 0.0,
) -> tuple[int, int, int, int]:
    xs: list[float] = []
    ys: list[float] = []
    for polygon in polygons:
        if polygon.get("label") != "corn_visible":
            continue
        points = polygon.get("points") or []
        if len(points) < 3:
            continue
        for x, y in points:
            xs.append(float(x))
            ys.append(float(y))
    if not xs or not ys:
        raise ValueError("No valid corn_visible polygon points.")
    pad = float(max(width, height)) * float(pad_ratio)
    x1 = max(0, int(round(min(xs) - pad)))
    y1 = max(0, int(round(min(ys) - pad)))
    x2 = min(width, int(round(max(xs) + pad)))
    y2 = min(height, int(round(max(ys) + pad)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox from polygons: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def normalize_box_yolo(box: tuple[int, int, int, int], width: int, height: int, class_id: int = 0) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / float(width)
    cy = ((y1 + y2) / 2.0) / float(height)
    bw = (x2 - x1) / float(width)
    bh = (y2 - y1) / float(height)
    values = [max(0.0, min(1.0, value)) for value in (cx, cy, bw, bh)]
    return f"{class_id} " + " ".join(f"{value:.6f}" for value in values)


def load_records(path: Path, manual_only: bool) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("skipped"):
            continue
        polygons = [poly for poly in record.get("polygons", []) if poly.get("label") == "corn_visible"]
        if not polygons:
            continue
        if manual_only and not any(poly.get("source") == "manual" for poly in polygons):
            continue
        rows.append(record)
    if not rows:
        raise ValueError(f"No valid records loaded from {path}")
    return rows


def split_by_pid(records: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    by_pid: dict[str, list[dict]] = {}
    for record in records:
        by_pid.setdefault(str(record.get("pid") or Path(record["image_path"]).parent.name), []).append(record)
    pids = sorted(by_pid)
    random.Random(seed).shuffle(pids)
    val_count = int(round(len(pids) * float(val_ratio)))
    if val_ratio > 0 and val_count == 0 and len(pids) > 1:
        val_count = 1
    val_pids = set(pids[:val_count])
    train: list[dict] = []
    val: list[dict] = []
    for pid in sorted(by_pid):
        target = val if pid in val_pids else train
        target.extend(sorted(by_pid[pid], key=lambda item: str(item["image_path"])))
    if not train and val:
        train.append(val.pop())
    return train, val


def unique_image_name(record: dict) -> str:
    image_path = Path(record["image_path"])
    pid = str(record.get("pid") or image_path.parent.name).replace("/", "_").replace("\\", "_")
    if pid.lower() in image_path.stem.lower():
        return image_path.name
    return f"{pid}__{image_path.stem}{image_path.suffix.lower()}"


def export_dataset(records: list[dict], out_root: Path, val_ratio: float, pad_ratio: float, seed: int) -> dict[str, object]:
    train, val = split_by_pid(records, val_ratio=val_ratio, seed=seed)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for split_name, split_records in (("train", train), ("val", val)):
        image_dir = out_root / "images" / split_name
        label_dir = out_root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for record in split_records:
            try:
                image_path = Path(record["image_path"])
                width = int(record["width"])
                height = int(record["height"])
                box = bbox_from_visible_polygons(record.get("polygons", []), width, height, pad_ratio=pad_ratio)
                image_name = unique_image_name(record)
                image_out = image_dir / image_name
                label_out = label_dir / f"{Path(image_name).stem}.txt"
                shutil.copy2(image_path, image_out)
                label_out.write_text(normalize_box_yolo(box, width, height, class_id=0) + "\n", encoding="utf-8")
                payload = {
                    "image_path": str(image_path),
                    "pid": str(record.get("pid") or image_path.parent.name),
                    "width": width,
                    "height": height,
                    "box_xyxy": list(box),
                    "split": split_name,
                    "yolo_image": str(image_out),
                    "yolo_label": str(label_out),
                    "polygon_sources": sorted({str(poly.get("source", "")) for poly in record.get("polygons", []) if poly.get("label") == "corn_visible"}),
                }
                metadata.append(payload)
            except Exception as exc:
                skipped.append({"image_path": str(record.get("image_path", "")), "error": str(exc)})
    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "corn"},
        "corn_task": "corn_box_from_visible_segmentation",
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with (out_root / "corn_box_from_visible_annotations.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_root / "skipped.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in skipped:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "records": len(records),
        "exported": len(metadata),
        "skipped": len(skipped),
        "train": sum(1 for row in metadata if row["split"] == "train"),
        "val": sum(1 for row in metadata if row["split"] == "val"),
        "ids": len({row["pid"] for row in metadata}),
        "pad_ratio": pad_ratio,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO box labels from corn_visible segmentation polygons.")
    parser.add_argument("--annotation-path", type=Path, default=Path("data/corn_yolo_visible_v3_annotations/corn_visible_v3_annotations.jsonl"))
    parser.add_argument("--out-root", type=Path, default=Path("data/corn_yolo_box_from_visible_v3_dataset"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--pad-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--manual-only", action="store_true")
    args = parser.parse_args()

    records = load_records(args.annotation_path, manual_only=args.manual_only)
    summary = export_dataset(records, args.out_root, val_ratio=args.val_ratio, pad_ratio=args.pad_ratio, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

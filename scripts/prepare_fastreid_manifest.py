from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def copy_or_link(src: Path, dst: Path, *, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def make_name(pid: int, camid: int, index: int, src: Path) -> str:
    return f"{pid:04d}_c{camid}s1_{index:06d}_{safe_name(src.stem)}{src.suffix.lower()}"


def write_records(records, out_dir: Path, pid_to_label: dict[str, int], *, mode: str, camid: int) -> None:
    per_pid_counts: dict[str, int] = {}
    for record in records:
        src = Path(record["path"])
        pid = str(record["pid"])
        index = per_pid_counts.get(pid, 0)
        per_pid_counts[pid] = index + 1
        dst = out_dir / make_name(pid_to_label[pid], camid, index, src)
        copy_or_link(src, dst, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a FastReID Market1501-style dataset from a manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["copy", "hardlink"], default="hardlink")
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_records = payload["train"]
    normal_query = payload["eval"]["normal"]["query"]
    normal_gallery = payload["eval"]["normal"]["gallery"]
    hard_query = payload["eval"]["hard"]["query"]
    hard_gallery = payload["eval"]["hard"]["gallery"]

    all_pids = sorted({str(record["pid"]) for record in train_records + normal_query + normal_gallery + hard_query + hard_gallery})
    pid_to_label = {pid: idx + 1 for idx, pid in enumerate(all_pids)}

    dirs = {
        "train": args.output_root / "bounding_box_train",
        "query": args.output_root / "query",
        "gallery": args.output_root / "bounding_box_test",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    write_records(train_records, dirs["train"], pid_to_label, mode=args.mode, camid=1)
    write_records(normal_query + hard_query, dirs["query"], pid_to_label, mode=args.mode, camid=1)
    write_records(normal_gallery + hard_gallery, dirs["gallery"], pid_to_label, mode=args.mode, camid=2)

    metadata = {
        "manifest": str(args.manifest.resolve()),
        "num_train": len(train_records),
        "num_query": len(normal_query) + len(hard_query),
        "num_gallery": len(normal_gallery) + len(hard_gallery),
        "pid_to_label": pid_to_label,
    }
    (args.output_root / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {args.output_root}")
    for name, path in dirs.items():
        print(name, len([item for item in path.iterdir() if item.is_file()]))


if __name__ == "__main__":
    main()

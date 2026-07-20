from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(value: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def image_paths(identity_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(identity_dir.iterdir(), key=lambda p: natural_key(p.name))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def copy_or_link(src: Path, dst: Path, *, mode: str):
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


def make_name(pid: int, camid: int, index: int, suffix: str) -> str:
    return f"{pid:04d}_c{camid}s1_{index:06d}_00{suffix.lower()}"


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare folder-per-ID apples in Market1501-like layout for FastReID.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--support-shots", type=int, default=1)
    parser.add_argument("--mode", choices=["copy", "hardlink"], default="hardlink")
    return parser.parse_args()


def main():
    args = parse_args()
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    for split_name in ("train", "val", "test"):
        if split_name not in split or not split[split_name]:
            raise RuntimeError(f"Missing non-empty split: {split_name}")

    dirs = {
        "train": args.output_root / "bounding_box_train",
        "query": args.output_root / "query",
        "gallery": args.output_root / "bounding_box_test",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    id_to_pid = {identity: idx + 1 for idx, identity in enumerate(sorted(split["train"] + split["test"], key=natural_key))}
    manifest = {}

    for identity in sorted(split["train"], key=natural_key):
        paths = image_paths(args.source_root / identity)
        if not paths:
            continue
        pid = id_to_pid[identity]
        manifest[identity] = {"pid": pid, "split": "train", "images": len(paths)}
        for index, src in enumerate(paths):
            dst = dirs["train"] / make_name(pid, camid=(index % 2) + 1, index=index, suffix=src.suffix)
            copy_or_link(src, dst, mode=args.mode)

    for identity in sorted(split["test"], key=natural_key):
        paths = image_paths(args.source_root / identity)
        if len(paths) <= args.support_shots:
            continue
        pid = id_to_pid[identity]
        manifest[identity] = {"pid": pid, "split": "test", "images": len(paths)}
        support_paths = paths[: args.support_shots]
        query_paths = paths[args.support_shots :]
        for index, src in enumerate(support_paths):
            dst = dirs["gallery"] / make_name(pid, camid=2, index=index, suffix=src.suffix)
            copy_or_link(src, dst, mode=args.mode)
        for index, src in enumerate(query_paths):
            dst = dirs["query"] / make_name(pid, camid=1, index=index, suffix=src.suffix)
            copy_or_link(src, dst, mode=args.mode)

    (args.output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {args.output_root}")
    for name, path in dirs.items():
        print(name, len(list(path.glob('*'))))


if __name__ == "__main__":
    main()

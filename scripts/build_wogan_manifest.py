from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def list_images(identity_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(identity_dir.iterdir(), key=lambda p: natural_key(p.name))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def maybe_remote_path(path: Path, local_root: Path, remote_root: str | None) -> str:
    if not remote_root:
        return str(path.resolve())
    rel = path.resolve().relative_to(local_root.resolve()).as_posix()
    return f"{remote_root.rstrip('/')}/{rel}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a small Wogan ReID manifest.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remote-root", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-shots", type=int, default=3)
    parser.add_argument("--gallery-shots", type=int, default=1)
    parser.add_argument(
        "--derange-gallery",
        action="store_true",
        help="Rotate gallery order so same-ID query/gallery pairs are not on the distance-matrix diagonal.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train: list[dict[str, str]] = []
    query: list[dict[str, str]] = []
    gallery: list[dict[str, str]] = []
    per_id_counts: dict[str, int] = {}

    identity_dirs = [path for path in args.root.iterdir() if path.is_dir()]
    for identity_dir in sorted(identity_dirs, key=lambda p: natural_key(p.name)):
        paths = list_images(identity_dir)
        per_id_counts[identity_dir.name] = len(paths)
        need = args.train_shots + args.gallery_shots + 1
        if len(paths) < need:
            continue
        rng.shuffle(paths)
        pid = identity_dir.name if identity_dir.name.startswith("wogan_") else f"wogan_{identity_dir.name}"
        train_paths = paths[: args.train_shots]
        gallery_paths = paths[args.train_shots : args.train_shots + args.gallery_shots]
        query_paths = paths[args.train_shots + args.gallery_shots :]

        for image_path in train_paths:
            train.append({"path": maybe_remote_path(image_path, args.root, args.remote_root), "pid": pid, "domain": "wogan"})
        for image_path in gallery_paths:
            gallery.append({"path": maybe_remote_path(image_path, args.root, args.remote_root), "pid": pid, "domain": "wogan"})
        for image_path in query_paths:
            query.append({"path": maybe_remote_path(image_path, args.root, args.remote_root), "pid": pid, "domain": "wogan"})

    if args.derange_gallery and len(gallery) > 1:
        gallery = gallery[1:] + gallery[:1]

    payload = {
        "protocol": {
            "name": f"wogan_closed_set_{args.train_shots}train_{args.gallery_shots}gallery_restquery",
            "seed": args.seed,
            "train_shots": args.train_shots,
            "gallery_shots": args.gallery_shots,
            "derange_gallery": args.derange_gallery,
            "local_root": str(args.root.resolve()),
            "remote_root": args.remote_root,
            "per_id_counts": per_id_counts,
        },
        "train": train,
        "eval": {
            "normal": {"query": query, "gallery": gallery},
            "hard": {"query": query, "gallery": gallery},
            "mixed": {"query": query, "gallery": gallery},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {args.out}")
    print(f"ids={len({item['pid'] for item in train})}")
    print(f"train={len(train)} query={len(query)} gallery={len(gallery)}")


if __name__ == "__main__":
    main()

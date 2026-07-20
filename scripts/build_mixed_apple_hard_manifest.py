from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(value: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def list_images(identity_dir: Path) -> list[str]:
    return [
        str(path.resolve())
        for path in sorted(identity_dir.iterdir(), key=lambda p: natural_key(p.name))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a manifest for apple350 train plus held-out hard apple eval.")
    parser.add_argument("--apple-root", type=Path, default=Path("data/apple350"))
    parser.add_argument("--apple-split", type=Path, default=Path("data/apple350/splits/apple350_metric_split_seed42.json"))
    parser.add_argument(
        "--hard-root",
        type=Path,
        default=Path(r"C:\Users\Administrator\Desktop\fruit_reid_CNN\hard_examples_preprocessed_yolo11x_nostrict_noperson_r2_port"),
    )
    parser.add_argument("--hard-train-shots", type=int, default=3)
    parser.add_argument("--hard-gallery-shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/apple350/splits/apple350_hard_mixed_seed42.json"))
    args = parser.parse_args()

    split = json.loads(args.apple_split.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    train: list[dict[str, object]] = []
    normal_query: list[dict[str, object]] = []
    normal_gallery: list[dict[str, object]] = []
    hard_query: list[dict[str, object]] = []
    hard_gallery: list[dict[str, object]] = []

    apple_images_root = args.apple_root / "images"
    for identity in split["train"]:
        pid = f"apple_{identity}"
        for image_path in list_images(apple_images_root / str(identity)):
            train.append({"path": image_path, "pid": pid, "domain": "normal"})

    for identity in split["test"]:
        pid = f"apple_{identity}"
        paths = list_images(apple_images_root / str(identity))
        if len(paths) <= 1:
            continue
        rng.shuffle(paths)
        normal_gallery.append({"path": paths[0], "pid": pid, "domain": "normal"})
        for image_path in paths[1:]:
            normal_query.append({"path": image_path, "pid": pid, "domain": "normal"})

    for identity_dir in sorted([path for path in args.hard_root.iterdir() if path.is_dir()], key=lambda p: natural_key(p.name)):
        pid = f"hard_{identity_dir.name}"
        paths = list_images(identity_dir)
        if len(paths) <= args.hard_train_shots + args.hard_gallery_shots:
            raise RuntimeError(f"{identity_dir} does not have enough images for train/gallery/query split")
        rng.shuffle(paths)
        train_paths = paths[: args.hard_train_shots]
        gallery_paths = paths[args.hard_train_shots : args.hard_train_shots + args.hard_gallery_shots]
        query_paths = paths[args.hard_train_shots + args.hard_gallery_shots :]
        for image_path in train_paths:
            train.append({"path": image_path, "pid": pid, "domain": "hard"})
        for image_path in gallery_paths:
            hard_gallery.append({"path": image_path, "pid": pid, "domain": "hard"})
        for image_path in query_paths:
            hard_query.append({"path": image_path, "pid": pid, "domain": "hard"})

    payload = {
        "protocol": {
            "seed": args.seed,
            "hard_train_shots": args.hard_train_shots,
            "hard_gallery_shots": args.hard_gallery_shots,
            "normal_test_support_per_id": 1,
            "apple_split": str(args.apple_split.resolve()),
            "hard_root": str(args.hard_root.resolve()),
        },
        "train": train,
        "eval": {
            "normal": {"query": normal_query, "gallery": normal_gallery},
            "hard": {"query": hard_query, "gallery": hard_gallery},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {args.out}")
    print(f"train images={len(train)} ids={len(set(item['pid'] for item in train))}")
    print(f"normal query={len(normal_query)} gallery={len(normal_gallery)} ids={len(set(item['pid'] for item in normal_gallery))}")
    print(f"hard query={len(hard_query)} gallery={len(hard_gallery)} ids={len(set(item['pid'] for item in hard_gallery))}")


if __name__ == "__main__":
    main()

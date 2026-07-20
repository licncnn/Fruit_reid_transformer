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
        for path in sorted(identity_dir.iterdir(), key=lambda p: p.name)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normal-train plus normal+hard mixed-test manifest.")
    parser.add_argument("--apple-root", type=Path, default=Path("data/apple350"))
    parser.add_argument("--apple-split", type=Path, default=Path("data/apple350/splits/apple350_metric_split_seed42.json"))
    parser.add_argument(
        "--hard-root",
        type=Path,
        default=Path(r"C:\Users\Administrator\Desktop\fruit_reid_CNN\hard_examples_preprocessed_yolo11x_nostrict_noperson_r2_port"),
    )
    parser.add_argument("--support-shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/apple350/splits/apple350_normal_hard_eval_seed42.json"))
    args = parser.parse_args()

    split = json.loads(args.apple_split.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    train: list[dict[str, object]] = []
    normal_query: list[dict[str, object]] = []
    normal_gallery: list[dict[str, object]] = []
    hard_query: list[dict[str, object]] = []
    hard_gallery: list[dict[str, object]] = []

    apple_images_root = args.apple_root / "images"
    for identity in sorted(split["train"], key=natural_key):
        pid = f"apple_{identity}"
        for image_path in list_images(apple_images_root / str(identity)):
            train.append({"path": image_path, "pid": pid, "domain": "normal"})

    for identity in sorted(split["test"], key=natural_key):
        pid = f"apple_{identity}"
        paths = list_images(apple_images_root / str(identity))
        if len(paths) <= args.support_shots:
            continue
        rng.shuffle(paths)
        for image_path in paths[: args.support_shots]:
            normal_gallery.append({"path": image_path, "pid": pid, "domain": "normal"})
        for image_path in paths[args.support_shots :]:
            normal_query.append({"path": image_path, "pid": pid, "domain": "normal"})

    for identity_dir in sorted([path for path in args.hard_root.iterdir() if path.is_dir()], key=lambda p: natural_key(p.name)):
        pid = f"hard_{identity_dir.name}"
        paths = list_images(identity_dir)
        if len(paths) <= args.support_shots:
            continue
        rng.shuffle(paths)
        for image_path in paths[: args.support_shots]:
            hard_gallery.append({"path": image_path, "pid": pid, "domain": "hard"})
        for image_path in paths[args.support_shots :]:
            hard_query.append({"path": image_path, "pid": pid, "domain": "hard"})

    payload = {
        "protocol": {
            "name": "normal_train_normal_plus_hard_mixed_test",
            "seed": args.seed,
            "support_shots": args.support_shots,
            "apple_split": str(args.apple_split.resolve()),
            "hard_root": str(args.hard_root.resolve()),
            "hard_in_train": False,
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

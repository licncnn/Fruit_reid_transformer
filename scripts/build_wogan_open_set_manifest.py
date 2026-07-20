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
        for path in sorted(identity_dir.iterdir(), key=lambda item: natural_key(item.name))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def maybe_remote_path(path: Path, local_root: Path, remote_root: str | None) -> str:
    if not remote_root:
        return str(path.resolve())
    rel = path.resolve().relative_to(local_root.resolve()).as_posix()
    return f"{remote_root.rstrip('/')}/{rel}"


def pid_from_dir(identity_dir: Path) -> str:
    return identity_dir.name if identity_dir.name.startswith("wogan_") else f"wogan_{identity_dir.name}"


def make_eval_records(
    pid_to_paths: dict[str, list[Path]],
    ids: list[str],
    root: Path,
    remote_root: str | None,
    rng: random.Random,
    gallery_shots: int,
    derange_gallery: bool,
) -> dict[str, list[dict[str, str]]]:
    query: list[dict[str, str]] = []
    gallery: list[dict[str, str]] = []
    for pid in ids:
        paths = list(pid_to_paths[pid])
        rng.shuffle(paths)
        if len(paths) < gallery_shots + 1:
            continue
        gallery_paths = paths[:gallery_shots]
        query_paths = paths[gallery_shots:]
        for image_path in gallery_paths:
            gallery.append({"path": maybe_remote_path(image_path, root, remote_root), "pid": pid, "domain": "wogan"})
        for image_path in query_paths:
            query.append({"path": maybe_remote_path(image_path, root, remote_root), "pid": pid, "domain": "wogan"})

    if derange_gallery and len(gallery) > 1:
        gallery = gallery[1:] + gallery[:1]
    return {"query": query, "gallery": gallery}


def build_payload(
    root: Path,
    remote_root: str | None,
    seed: int,
    train_ids: int,
    val_ids: int,
    test_ids: int,
    gallery_shots: int,
    eval_group: str,
    derange_gallery: bool,
) -> dict[str, object]:
    rng = random.Random(seed)
    identity_dirs = [path for path in root.iterdir() if path.is_dir()]
    pid_to_paths: dict[str, list[Path]] = {}
    per_id_counts: dict[str, int] = {}
    for identity_dir in sorted(identity_dirs, key=lambda item: natural_key(item.name)):
        pid = pid_from_dir(identity_dir)
        paths = list_images(identity_dir)
        if len(paths) < gallery_shots + 1:
            continue
        pid_to_paths[pid] = paths
        per_id_counts[pid] = len(paths)

    all_ids = sorted(pid_to_paths, key=natural_key)
    rng.shuffle(all_ids)
    required = train_ids + val_ids + test_ids
    if len(all_ids) < required:
        raise RuntimeError(f"Need {required} IDs, found {len(all_ids)} usable IDs")

    train_pid_list = sorted(all_ids[:train_ids], key=natural_key)
    val_pid_list = sorted(all_ids[train_ids : train_ids + val_ids], key=natural_key)
    test_pid_list = sorted(all_ids[train_ids + val_ids : train_ids + val_ids + test_ids], key=natural_key)

    train: list[dict[str, str]] = []
    for pid in train_pid_list:
        for image_path in pid_to_paths[pid]:
            train.append({"path": maybe_remote_path(image_path, root, remote_root), "pid": pid, "domain": "wogan"})

    eval_rng = random.Random(seed + (1000 if eval_group == "test" else 500))
    eval_ids = test_pid_list if eval_group == "test" else val_pid_list
    eval_split = make_eval_records(
        pid_to_paths,
        eval_ids,
        root,
        remote_root,
        eval_rng,
        gallery_shots,
        derange_gallery,
    )

    return {
        "protocol": {
            "name": f"wogan_open_set_{train_ids}trainIDs_{val_ids}valIDs_{test_ids}testIDs_{gallery_shots}gallery_restquery_{eval_group}",
            "seed": seed,
            "id_split": "disjoint_open_set",
            "eval_group": eval_group,
            "train_id_count": len(train_pid_list),
            "val_id_count": len(val_pid_list),
            "test_id_count": len(test_pid_list),
            "gallery_shots": gallery_shots,
            "derange_gallery": derange_gallery,
            "train_ids": train_pid_list,
            "val_ids": val_pid_list,
            "test_ids": test_pid_list,
            "local_root": str(root.resolve()),
            "remote_root": remote_root,
            "per_id_counts": per_id_counts,
        },
        "train": train,
        "eval": {
            "normal": eval_split,
            "hard": eval_split,
            "mixed": eval_split,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ID-disjoint Wogan open-set ReID manifests.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-train", type=Path, required=True)
    parser.add_argument("--out-test", type=Path, required=True)
    parser.add_argument("--remote-root", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ids", type=int, default=97)
    parser.add_argument("--val-ids", type=int, default=21)
    parser.add_argument("--test-ids", type=int, default=21)
    parser.add_argument("--gallery-shots", type=int, default=2)
    parser.add_argument("--derange-gallery", action="store_true")
    args = parser.parse_args()

    train_payload = build_payload(
        args.root,
        args.remote_root,
        args.seed,
        args.train_ids,
        args.val_ids,
        args.test_ids,
        args.gallery_shots,
        "val",
        args.derange_gallery,
    )
    test_payload = build_payload(
        args.root,
        args.remote_root,
        args.seed,
        args.train_ids,
        args.val_ids,
        args.test_ids,
        args.gallery_shots,
        "test",
        args.derange_gallery,
    )

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_test.parent.mkdir(parents=True, exist_ok=True)
    args.out_train.write_text(json.dumps(train_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out_test.write_text(json.dumps(test_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def describe(payload: dict[str, object], out_path: Path) -> None:
        train_records = payload["train"]
        eval_split = payload["eval"]["normal"]
        print(f"wrote {out_path}")
        print(
            "train_ids={train_ids} val_ids={val_ids} test_ids={test_ids} eval={eval_group} train={train} query={query} gallery={gallery}".format(
                train_ids=payload["protocol"]["train_id_count"],
                val_ids=payload["protocol"]["val_id_count"],
                test_ids=payload["protocol"]["test_id_count"],
                eval_group=payload["protocol"]["eval_group"],
                train=len(train_records),
                query=len(eval_split["query"]),
                gallery=len(eval_split["gallery"]),
            )
        )

    describe(train_payload, args.out_train)
    describe(test_payload, args.out_test)


if __name__ == "__main__":
    main()

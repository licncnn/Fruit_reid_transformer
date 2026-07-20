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


def build_eval_records(
    root: Path,
    remote_root: str | None,
    test_ids: list[str],
    seed: int,
    query_shots: int,
    gallery_shots: int,
    all_gallery: bool,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, object]]:
    rng = random.Random(seed)
    pid_to_paths: dict[str, list[Path]] = {}
    per_id_counts: dict[str, int] = {}
    for identity_dir in sorted([path for path in root.iterdir() if path.is_dir()], key=lambda item: natural_key(item.name)):
        pid = pid_from_dir(identity_dir)
        paths = list_images(identity_dir)
        if paths:
            pid_to_paths[pid] = paths
            per_id_counts[pid] = len(paths)

    query: list[dict[str, str]] = []
    gallery: list[dict[str, str]] = []
    effective_gallery_counts: dict[str, int] = {}
    skipped_ids: list[str] = []
    for pid in test_ids:
        paths = list(pid_to_paths.get(pid, []))
        if len(paths) <= query_shots:
            skipped_ids.append(pid)
            continue
        rng_pid = random.Random(seed * 1000003 + sum(ord(ch) for ch in pid))
        rng_pid.shuffle(paths)
        query_paths = paths[:query_shots]
        remaining = paths[query_shots:]
        gallery_paths = remaining if all_gallery else remaining[: min(gallery_shots, len(remaining))]
        if not gallery_paths:
            skipped_ids.append(pid)
            continue
        effective_gallery_counts[pid] = len(gallery_paths)
        for image_path in query_paths:
            query.append({"path": maybe_remote_path(image_path, root, remote_root), "pid": pid, "domain": "wogan"})
        for image_path in gallery_paths:
            gallery.append({"path": maybe_remote_path(image_path, root, remote_root), "pid": pid, "domain": "wogan"})

    stats = {
        "query_shots": query_shots,
        "requested_gallery_shots": "all" if all_gallery else gallery_shots,
        "effective_gallery_counts": effective_gallery_counts,
        "min_effective_gallery": min(effective_gallery_counts.values()) if effective_gallery_counts else 0,
        "max_effective_gallery": max(effective_gallery_counts.values()) if effective_gallery_counts else 0,
        "skipped_ids": skipped_ids,
        "per_id_counts": per_id_counts,
    }
    return {"query": query, "gallery": gallery}, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed-query Wogan gallery-size sweep manifests.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remote-root", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-shots", type=int, default=1)
    parser.add_argument("--gallery-shots", type=int, default=2)
    parser.add_argument("--all-gallery", action="store_true")
    parser.add_argument("--label", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    protocol = reference.get("protocol", {})
    test_ids = list(protocol.get("test_ids") or protocol.get("test_id_names") or [])
    if not test_ids:
        raise RuntimeError("reference manifest does not contain protocol.test_ids")

    eval_split, stats = build_eval_records(
        args.root,
        args.remote_root,
        test_ids,
        args.seed,
        args.query_shots,
        args.gallery_shots,
        args.all_gallery,
    )
    label = args.label or ("Gall" if args.all_gallery else f"G{args.gallery_shots}")
    payload = {
        "protocol": {
            **protocol,
            "name": f"wogan_open_set_gallery_sweep_{label}",
            "eval_group": "test",
            "gallery_sweep": True,
            "gallery_label": label,
            "gallery_shots": "all" if args.all_gallery else args.gallery_shots,
            "query_shots": args.query_shots,
            "gallery_capped": not args.all_gallery,
            "gallery_stats": stats,
        },
        "train": reference["train"],
        "eval": {
            "normal": eval_split,
            "hard": eval_split,
            "mixed": eval_split,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    print(
        "label={label} query={query} gallery={gallery} min_g={min_g} max_g={max_g} skipped={skipped}".format(
            label=label,
            query=len(eval_split["query"]),
            gallery=len(eval_split["gallery"]),
            min_g=stats["min_effective_gallery"],
            max_g=stats["max_effective_gallery"],
            skipped=len(stats["skipped_ids"]),
        )
    )


if __name__ == "__main__":
    main()

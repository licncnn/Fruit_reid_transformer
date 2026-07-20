from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SAM-preprocessed Wogan image root and matching manifests."
    )
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--remote-out-root", default=None)
    parser.add_argument(
        "--manifest-pair",
        nargs=2,
        action="append",
        metavar=("INPUT_JSON", "OUTPUT_JSON"),
        default=[],
        help="Rewrite one manifest from original image-root paths to out-root paths.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Only process N images for smoke checks.")
    return parser.parse_args()


def iter_images(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def mask_path_for(image_path: Path, image_root: Path, mask_root: Path) -> Path:
    rel = image_path.resolve().relative_to(image_root.resolve())
    return mask_root / rel.parent / f"{image_path.stem}.png"


def read_mask(image: Image.Image, image_path: Path, image_root: Path, mask_root: Path, dilate: int) -> tuple[Image.Image, bool]:
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if mask_path.exists():
        mask = Image.open(mask_path).convert("L").resize(image.size, Image.Resampling.NEAREST)
        found = True
    else:
        mask = Image.new("L", image.size, 255)
        found = False
    mask = mask.point(lambda value: 255 if value > 127 else 0)
    if dilate > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * dilate + 1))
    return mask, found


def parse_variant(variant: str) -> tuple[str, int, bool]:
    dilate = 0
    feather = False
    base = variant
    if variant == "foreground-dilate3-feather-white":
        base = "foreground-white"
        dilate = 3
        feather = True
    elif variant == "foreground-dilate5-feather-white":
        base = "foreground-white"
        dilate = 5
        feather = True
    elif variant == "foreground-dilate3-white":
        base = "foreground-white"
        dilate = 3
    elif variant == "foreground-dilate5-white":
        base = "foreground-white"
        dilate = 5
    elif variant == "foreground-feather-white":
        base = "foreground-white"
        feather = True
    return base, dilate, feather


def apply_variant(image: Image.Image, mask: Image.Image, variant: str) -> Image.Image:
    image = image.convert("RGB")
    base, _dilate, feather = parse_variant(variant)
    if feather:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=5))

    if base == "foreground-white":
        background = Image.new("RGB", image.size, (255, 255, 255))
        return Image.composite(image, background, mask)
    if base == "foreground-gray":
        background = Image.new("RGB", image.size, (128, 128, 128))
        return Image.composite(image, background, mask)
    if base == "foreground-black":
        background = Image.new("RGB", image.size, (0, 0, 0))
        return Image.composite(image, background, mask)
    if base == "foreground-blur":
        background = image.filter(ImageFilter.GaussianBlur(radius=11))
        return Image.composite(image, background, mask)
    if base == "foreground-alpha03-blur":
        blurred = image.filter(ImageFilter.GaussianBlur(radius=11))
        background = Image.blend(Image.new("RGB", image.size, (128, 128, 128)), blurred, 0.30)
        return Image.composite(image, background, mask)
    raise ValueError(f"Unsupported SAM preprocessing variant: {variant}")


def save_image(image: Image.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(out_path, quality=95, subsampling=0)
    else:
        image.save(out_path)


def output_path_for(image_path: Path, image_root: Path, out_root: Path) -> Path:
    rel = image_path.resolve().relative_to(image_root.resolve())
    return out_root / rel


def build_images(args: argparse.Namespace) -> dict[str, Any]:
    base, dilate, feather = parse_variant(args.variant)
    # Validate early.
    _ = apply_variant(Image.new("RGB", (4, 4)), Image.new("L", (4, 4), 255), args.variant)

    images = iter_images(args.image_root)
    if args.limit > 0:
        images = images[: args.limit]

    written = 0
    skipped = 0
    missing_masks = 0
    for image_path in images:
        out_path = output_path_for(image_path, args.image_root, args.out_root)
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        image = Image.open(image_path).convert("RGB")
        mask, found = read_mask(image, image_path, args.image_root, args.mask_root, dilate=dilate)
        if not found:
            missing_masks += 1
        processed = apply_variant(image, mask, args.variant)
        save_image(processed, out_path)
        written += 1

    return {
        "variant": args.variant,
        "base_variant": base,
        "dilate": dilate,
        "feather": feather,
        "image_root": str(args.image_root),
        "mask_root": str(args.mask_root),
        "out_root": str(args.out_root),
        "total_images_seen": len(images),
        "written": written,
        "skipped_existing": skipped,
        "missing_masks": missing_masks,
    }


def path_to_remote(path: str, image_root: Path, out_root: Path, remote_out_root: str) -> str:
    original = Path(path)
    try:
        rel = original.resolve().relative_to(image_root.resolve())
    except Exception:
        marker = "/images/"
        normalized = path.replace("\\", "/")
        if marker not in normalized:
            raise ValueError(f"Cannot rewrite path outside image root: {path}")
        rel = Path(normalized.split(marker, 1)[1])
    return f"{remote_out_root.rstrip('/')}/{rel.as_posix()}"


def rewrite_record_paths(node: Any, image_root: Path, out_root: Path, remote_out_root: str) -> Any:
    if isinstance(node, dict):
        rewritten = {}
        for key, value in node.items():
            if key == "path" and isinstance(value, str):
                rewritten[key] = path_to_remote(value, image_root, out_root, remote_out_root)
            else:
                rewritten[key] = rewrite_record_paths(value, image_root, out_root, remote_out_root)
        return rewritten
    if isinstance(node, list):
        return [rewrite_record_paths(item, image_root, out_root, remote_out_root) for item in node]
    return node


def rewrite_manifest(
    in_path: Path,
    out_path: Path,
    image_root: Path,
    out_root: Path,
    remote_out_root: str,
    variant: str,
) -> dict[str, Any]:
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    rewritten = rewrite_record_paths(payload, image_root, out_root, remote_out_root)
    protocol = rewritten.setdefault("protocol", {})
    if isinstance(protocol, dict):
        protocol["image_preprocessing"] = {
            "type": "sam_preprocessed_dataset",
            "variant": variant,
            "source_image_root": str(image_root),
            "preprocessed_image_root": remote_out_root,
        }
        protocol["local_root"] = str(out_root.resolve())
        protocol["remote_root"] = remote_out_root
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"input": str(in_path), "output": str(out_path)}


def main() -> None:
    args = parse_args()
    args.image_root = args.image_root.resolve()
    args.mask_root = args.mask_root.resolve()
    args.out_root = args.out_root.resolve()
    remote_out_root = args.remote_out_root or str(args.out_root)

    summary = build_images(args)
    manifests = []
    for in_manifest, out_manifest in args.manifest_pair:
        manifests.append(
            rewrite_manifest(
                Path(in_manifest),
                Path(out_manifest),
                args.image_root,
                args.out_root,
                remote_out_root,
                args.variant,
            )
        )
    summary["manifests"] = manifests
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

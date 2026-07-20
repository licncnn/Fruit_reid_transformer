from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an eval-perturbed ReID manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out-image-root", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("gaussian_blur", "copy"), default="gaussian_blur")
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument(
        "--eval-target",
        choices=("query", "gallery", "both"),
        default="both",
        help="Which eval records to perturb. Train records are always left unchanged.",
    )
    return parser.parse_args()


def perturb_image(src: Path, dst: Path, mode: str, radius: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    with Image.open(src) as image:
        image = image.convert("RGB")
        if mode == "gaussian_blur":
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))
        image.save(dst, quality=95)


def remap_path(path_value: str, source_root: Path, out_image_root: Path) -> tuple[Path, Path]:
    src = Path(path_value)
    rel = src.resolve().relative_to(source_root.resolve())
    return src, out_image_root / rel


def main() -> None:
    args = parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))

    replacements: dict[str, str] = {}
    targets = []
    for split_payload in payload.get("eval", {}).values():
        if args.eval_target in ("query", "both"):
            targets.extend(split_payload.get("query", []))
        if args.eval_target in ("gallery", "both"):
            targets.extend(split_payload.get("gallery", []))

    for record in targets:
        src, dst = remap_path(record["path"], args.source_root, args.out_image_root)
        key = str(src)
        if key not in replacements:
            perturb_image(src, dst, args.mode, args.radius)
            replacements[key] = str(dst)

    for split_payload in payload.get("eval", {}).values():
        for subset_name in ("query", "gallery"):
            if args.eval_target not in (subset_name, "both"):
                continue
            for record in split_payload.get(subset_name, []):
                record["path"] = replacements[str(Path(record["path"]))]

    protocol = payload.setdefault("protocol", {})
    protocol["eval_perturbation"] = {
        "source_manifest": str(args.manifest),
        "source_root": str(args.source_root),
        "out_image_root": str(args.out_image_root),
        "mode": args.mode,
        "radius": args.radius,
        "eval_target": args.eval_target,
        "num_unique_images": len(replacements),
    }

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_manifest}")
    print(f"unique_eval_images={len(replacements)}")


if __name__ == "__main__":
    main()

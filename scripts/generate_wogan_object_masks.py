import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def largest_component(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def fallback_cv_mask(image: np.ndarray) -> np.ndarray:
    """Segment the main fruit-like foreground in an already YOLO-cropped image.

    This is a development fallback. Reported SAM experiments should regenerate
    masks with --sam-checkpoint and method=sam_box_prompt in the manifest.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    foreground = ((v > 28) & (s > 20)).astype(np.uint8)

    height, width = foreground.shape
    margin_y = max(2, int(height * 0.03))
    margin_x = max(2, int(width * 0.03))
    foreground[:margin_y, :] = 0
    foreground[-margin_y:, :] = 0
    foreground[:, :margin_x] = 0
    foreground[:, -margin_x:] = 0

    kernel = np.ones((7, 7), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    foreground = largest_component(foreground)

    if foreground.mean() < 0.05:
        yy, xx = np.ogrid[:height, :width]
        cy, cx = height / 2.0, width / 2.0
        ry, rx = height * 0.42, width * 0.42
        foreground = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0).astype(np.uint8)

    return (foreground * 255).astype(np.uint8)


def build_sam_predictor(checkpoint: Path, model_type: str, device: str):
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except Exception as exc:  # pragma: no cover - exercised on servers with SAM installed.
        raise RuntimeError(
            "SAM mask generation requires the segment_anything package. "
            "Install it with `pip install segment-anything` or the official "
            "Meta SAM repository before using --method sam_box_prompt."
        ) from exc

    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamPredictor(sam), device


def sam_box_prompt_mask(
    image: np.ndarray,
    predictor,
    min_coverage: float = 0.03,
    max_coverage: float = 0.98,
) -> np.ndarray:
    """Generate a SAM mask using the YOLO crop as the box prompt.

    The Wogan images used here are already YOLO-cropped, so the full crop is
    the detection-box prompt. Among SAM's multimask candidates we prefer masks
    with reasonable object coverage to avoid selecting an all-frame mask.
    """
    height, width = image.shape[:2]
    predictor.set_image(image)
    box = np.array([0, 0, width - 1, height - 1], dtype=np.float32)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)

    best_idx = None
    best_score = -float("inf")
    for idx, (mask, score) in enumerate(zip(masks, scores)):
        coverage = float(mask.mean())
        penalty = 0.0
        if coverage < min_coverage:
            penalty += (min_coverage - coverage) / max(min_coverage, 1e-6)
        if coverage > max_coverage:
            penalty += (coverage - max_coverage) / max(1.0 - max_coverage, 1e-6)
        adjusted = float(score) - 0.20 * penalty
        if adjusted > best_score:
            best_score = adjusted
            best_idx = idx

    mask = masks[int(best_idx)].astype(np.uint8)
    mask = largest_component(mask)
    if mask.mean() < min_coverage:
        mask = (fallback_cv_mask(image) > 127).astype(np.uint8)
    return (mask * 255).astype(np.uint8)


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Wogan object masks for object-aware HFA-RW.")
    parser.add_argument("--image-root", type=Path, default=Path("data/wogan_merged_yolo_bbox_v1/images"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/wogan_merged_yolo_bbox_v1/object_masks"))
    parser.add_argument(
        "--method",
        choices=("fallback_cv", "sam_box_prompt"),
        default="fallback_cv",
        help="Mask generator. Use sam_box_prompt for reported SAM experiments.",
    )
    parser.add_argument("--sam-checkpoint", type=Path, default=None)
    parser.add_argument("--sam-model-type", default="vit_b", choices=("vit_b", "vit_l", "vit_h"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    image_root = args.image_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = None
    device = None
    if args.method == "sam_box_prompt":
        if args.sam_checkpoint is None:
            raise ValueError("--sam-checkpoint is required when --method sam_box_prompt")
        predictor, device = build_sam_predictor(args.sam_checkpoint, args.sam_model_type, args.device)

    rows = []
    for image_path in iter_images(image_root):
        rel = image_path.relative_to(image_root)
        mask_path = out_dir / rel.parent / f"{image_path.stem}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        if not mask_path.exists() or args.force:
            image = np.asarray(Image.open(image_path).convert("RGB"))
            if args.method == "sam_box_prompt":
                mask = sam_box_prompt_mask(image, predictor)
            else:
                mask = fallback_cv_mask(image)
            Image.fromarray(mask).save(mask_path)
        else:
            mask = np.asarray(Image.open(mask_path).convert("L"))
        rows.append(
            {
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "method": args.method,
                "coverage": float((mask > 127).mean()),
            }
        )

    manifest = {
        "image_root": str(image_root),
        "mask_root": str(out_dir),
        "method": args.method,
        "sam_checkpoint": str(args.sam_checkpoint.resolve()) if args.sam_checkpoint else "",
        "sam_model_type": args.sam_model_type if args.method == "sam_box_prompt" else "",
        "device": device or "",
        "count": len(rows),
        "rows": rows,
    }
    manifest_path = out_dir / "mask_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    coverages = [row["coverage"] for row in rows]
    summary = {
        "count": len(rows),
        "coverage_mean": float(np.mean(coverages)) if coverages else 0.0,
        "coverage_min": float(np.min(coverages)) if coverages else 0.0,
        "coverage_max": float(np.max(coverages)) if coverages else 0.0,
        "manifest": str(manifest_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

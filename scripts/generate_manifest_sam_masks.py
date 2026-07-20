from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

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


def build_sam_predictor(checkpoint: Path, model_type: str, device: str):
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamPredictor(sam), device


def choose_center_foreground(mask: np.ndarray) -> tuple[np.ndarray, str, dict[str, float]]:
    white = mask > 127
    height, width = white.shape
    y0, y1 = int(height * 0.30), int(height * 0.70)
    x0, x1 = int(width * 0.30), int(width * 0.70)
    border_width = max(2, int(min(height, width) * 0.04))
    border = np.zeros_like(white, dtype=bool)
    border[:border_width, :] = True
    border[-border_width:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True

    best = None
    for candidate, polarity in ((white, "white_is_object"), (~white, "black_is_object_inverted")):
        center_occupancy = float(candidate[y0:y1, x0:x1].mean())
        border_occupancy = float(candidate[border].mean())
        coverage = float(candidate.mean())
        coverage_penalty = 0.0
        if coverage < 0.03:
            coverage_penalty += (0.03 - coverage) * 10.0
        if coverage > 0.95:
            coverage_penalty += (coverage - 0.95) * 10.0
        score = 3.0 * (1.0 - center_occupancy) + 2.0 * border_occupancy + coverage_penalty
        item = (
            score,
            candidate,
            polarity,
            {
                "center_occupancy": center_occupancy,
                "border_occupancy": border_occupancy,
                "coverage": coverage,
                "score": score,
            },
        )
        if best is None or item[0] < best[0]:
            best = item
    assert best is not None
    return best[1], best[2], best[3]


def sam_box_prompt_mask(
    image: np.ndarray,
    predictor,
    min_coverage: float,
    max_coverage: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    predictor.set_image(image)
    box = np.array([0, 0, width - 1, height - 1], dtype=np.float32)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)

    best_idx = 0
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
    mask = largest_component(masks[int(best_idx)].astype(np.uint8))
    return (mask * 255).astype(np.uint8)


def path_parts_from_any_platform(path_value: str) -> tuple[str, str]:
    parsed = PureWindowsPath(path_value) if "\\" in str(path_value) else PurePosixPath(str(path_value))
    return parsed.parent.name, parsed.stem


def output_mask_path(out_dir: Path, image_path: str) -> Path:
    identity, stem = path_parts_from_any_platform(image_path)
    return out_dir / identity / f"{stem}.png"


def load_records(manifest: Path, split: str | None, include_train: bool, include_eval: bool) -> list[str]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    records: list[dict[str, str]] = []
    if include_train:
        records.extend(payload.get("train", []))
    if include_eval:
        eval_payload = payload.get("eval", {})
        if split:
            records.extend(eval_payload.get(split, {}).get("query", []))
            records.extend(eval_payload.get(split, {}).get("gallery", []))
        else:
            for value in eval_payload.values():
                records.extend(value.get("query", []))
                records.extend(value.get("gallery", []))

    seen: set[str] = set()
    paths: list[str] = []
    for record in records:
        path = str(record.get("path", ""))
        if not path or path in seen:
            continue
        if Path(path).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SAM object masks for manifest-based ReID datasets.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-model-type", default="vit_b", choices=("vit_b", "vit_l", "vit_h"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-train", action="store_true")
    parser.add_argument("--include-eval", action="store_true")
    parser.add_argument("--centerfix", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--min-coverage", type=float, default=0.03)
    parser.add_argument("--max-coverage", type=float, default=0.98)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.include_train and not args.include_eval:
        args.include_train = True
        args.include_eval = True

    paths = load_records(args.manifest, args.split, args.include_train, args.include_eval)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    predictor, device = build_sam_predictor(args.sam_checkpoint, args.sam_model_type, args.device)
    rows: list[dict[str, object]] = []
    polarity_counts: dict[str, int] = {}
    for index, image_path in enumerate(paths, start=1):
        out_path = output_mask_path(args.out_dir, image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and not args.force:
            mask = np.asarray(Image.open(out_path).convert("L"))
            polarity = "existing"
            meta = {
                "center_occupancy": 0.0,
                "border_occupancy": 0.0,
                "coverage": float((mask > 127).mean()),
                "score": 0.0,
            }
        else:
            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = sam_box_prompt_mask(image, predictor, args.min_coverage, args.max_coverage)
            if args.centerfix:
                object_mask, polarity, meta = choose_center_foreground(mask)
                mask = (object_mask.astype(np.uint8) * 255).astype(np.uint8)
            else:
                polarity = "sam_raw_white"
                meta = {"coverage": float((mask > 127).mean())}
            Image.fromarray(mask).save(out_path)
        polarity_counts[polarity] = polarity_counts.get(polarity, 0) + 1
        rows.append(
            {
                "index": index,
                "image_path": image_path,
                "mask_path": str(out_path),
                "polarity": polarity,
                "coverage": float((mask > 127).mean()),
                **meta,
            }
        )
        if index % 100 == 0:
            print(f"[{index}/{len(paths)}] {out_path}", flush=True)

    coverages = [float(row["coverage"]) for row in rows]
    manifest_payload = {
        "manifest": str(args.manifest),
        "split": args.split or "",
        "mask_root": str(args.out_dir),
        "method": "sam_box_prompt_centerfix" if args.centerfix else "sam_box_prompt",
        "foreground_convention": "white_is_object_foreground",
        "sam_checkpoint": str(args.sam_checkpoint),
        "sam_model_type": args.sam_model_type,
        "device": device,
        "count": len(rows),
        "coverage_mean": float(np.mean(coverages)) if coverages else 0.0,
        "coverage_min": float(np.min(coverages)) if coverages else 0.0,
        "coverage_max": float(np.max(coverages)) if coverages else 0.0,
        "polarity_counts": polarity_counts,
        "rows": rows,
    }
    (args.out_dir / "mask_manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: manifest_payload[key] for key in ("mask_root", "method", "count", "coverage_mean", "coverage_min", "coverage_max", "polarity_counts")},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

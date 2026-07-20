from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    split: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    gt_mask: np.ndarray


def iter_samples(dataset_root: Path, split: str, limit: int | None = None) -> list[Sample]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if limit is not None:
        image_paths = image_paths[: max(0, int(limit))]
    samples: list[Sample] = []
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        image = Image.open(image_path).convert("RGB")
        gt_mask = load_yolo_seg_mask(label_path, image.size)
        samples.append(
            Sample(
                split=split,
                image_path=image_path,
                label_path=label_path,
                width=image.width,
                height=image.height,
                gt_mask=gt_mask,
            )
        )
    return samples


def load_yolo_seg_mask(label_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    if not label_path.exists():
        return np.zeros((height, width), dtype=bool)
    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            values = [float(item) for item in parts[1:]]
            points: list[tuple[float, float]] = []
            for index in range(0, len(values) - 1, 2):
                x = max(0.0, min(width - 1.0, values[index] * width))
                y = max(0.0, min(height - 1.0, values[index + 1] * height))
                points.append((x, y))
            if len(points) >= 3:
                draw.polygon(points, fill=255)
    return np.asarray(mask, dtype=np.uint8) > 127


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def inset_box(box: tuple[float, float, float, float], ratio: float, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * ratio
    dy = (y2 - y1) * ratio
    return np.asarray(
        [
            max(0.0, x1 + dx),
            max(0.0, y1 + dy),
            min(float(width - 1), x2 - dx),
            min(float(height - 1), y2 - dy),
        ],
        dtype=np.float32,
    )


def full_box(width: int, height: int) -> tuple[float, float, float, float]:
    return 0.0, 0.0, float(width - 1), float(height - 1)


def center_points(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray([[width / 2.0, height / 2.0]], dtype=np.float32)
    labels = np.asarray([1], dtype=np.int32)
    return coords, labels


def multipoint_prompts(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if height >= width:
        positives = [
            (width * 0.50, height * 0.25),
            (width * 0.50, height * 0.50),
            (width * 0.50, height * 0.75),
        ]
    else:
        positives = [
            (width * 0.25, height * 0.50),
            (width * 0.50, height * 0.50),
            (width * 0.75, height * 0.50),
        ]
    negatives = [
        (width * 0.04, height * 0.04),
        (width * 0.96, height * 0.04),
        (width * 0.04, height * 0.96),
        (width * 0.96, height * 0.96),
    ]
    coords = np.asarray(positives + negatives, dtype=np.float32)
    labels = np.asarray([1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    return coords, labels


def mask_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pred_coverage": float(pred.mean()),
        "gt_coverage": float(gt.mean()),
    }


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray((mask.astype(np.float32) * 255.0).astype(np.uint8), mode="L")
    image = image.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8) > 127


def yolo_seg_mask(model, image: Image.Image, imgsz: int, conf: float, device: str | None) -> np.ndarray:
    width, height = image.size
    result = model.predict(image, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    if result.masks is None or result.boxes is None:
        return np.zeros((height, width), dtype=bool)
    union = np.zeros((height, width), dtype=bool)
    masks = result.masks.data.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    for mask, score in zip(masks, scores):
        if float(score) < conf:
            continue
        union |= resize_mask(mask > 0.5, (width, height))
    return union


def sam_predict_candidates(predictor, sample: Sample, include_oracle: bool = False) -> dict[str, tuple[np.ndarray, float]]:
    width, height = sample.width, sample.height
    box = full_box(width, height)
    candidates: dict[str, tuple[np.ndarray, float]] = {}

    def add_prediction(name: str, prompt_box: np.ndarray, points=None, labels=None) -> None:
        masks, scores, _logits = predictor.predict(
            point_coords=points,
            point_labels=labels,
            box=prompt_box,
            multimask_output=True,
        )
        best = int(np.argmax(scores))
        candidates[name] = (masks[best].astype(bool), float(scores[best]))
        for index, (mask, score) in enumerate(zip(masks, scores)):
            candidates[f"{name}-m{index}"] = (mask.astype(bool), float(score))

    add_prediction("sam-box", inset_box(box, 0.00, width, height))

    c_points, c_labels = center_points(width, height)
    add_prediction("sam-box-center", inset_box(box, 0.00, width, height), c_points, c_labels)

    m_points, m_labels = multipoint_prompts(width, height)
    add_prediction("sam-multipoint", inset_box(box, 0.00, width, height), m_points, m_labels)
    add_prediction("sam-inset02-center", inset_box(box, 0.02, width, height), c_points, c_labels)
    add_prediction("sam-inset05-center", inset_box(box, 0.05, width, height), c_points, c_labels)

    if include_oracle:
        gt_box = mask_bbox(sample.gt_mask)
        if gt_box is not None:
            x1, y1, x2, y2 = gt_box
            gt_points = np.asarray([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]], dtype=np.float32)
            gt_labels = np.asarray([1], dtype=np.int32)
            add_prediction(
                "sam-oracle-gtbox",
                np.asarray([x1, y1, x2 - 1, y2 - 1], dtype=np.float32),
                gt_points,
                gt_labels,
            )
    return candidates


def prior_score(mask: np.ndarray, sam_score: float, prior: dict[str, float]) -> float:
    coverage = float(mask.mean())
    target = prior["coverage_median"]
    lo = prior["coverage_p10"]
    hi = prior["coverage_p90"]
    if coverage < lo:
        coverage_penalty = (lo - coverage) / max(1e-6, target)
    elif coverage > hi:
        coverage_penalty = (coverage - hi) / max(1e-6, target)
    else:
        coverage_penalty = 0.0
    bbox = mask_bbox(mask)
    if bbox is None:
        long_axis = 0.0
    else:
        x1, y1, x2, y2 = bbox
        long_axis = max((x2 - x1) / max(1, mask.shape[1]), (y2 - y1) / max(1, mask.shape[0]))
    long_axis_bonus = min(1.0, long_axis)
    return float(sam_score) + 0.20 * long_axis_bonus - 0.55 * coverage_penalty


def choose_sam_prior(candidates: dict[str, tuple[np.ndarray, float]], prior: dict[str, float]) -> np.ndarray:
    usable = {key: value for key, value in candidates.items() if key.startswith("sam-") and "oracle" not in key}
    name, (mask, _score) = max(usable.items(), key=lambda item: prior_score(item[1][0], item[1][1], prior))
    return mask


def coverage_prior(train_samples: list[Sample]) -> dict[str, float]:
    coverages = sorted(float(sample.gt_mask.mean()) for sample in train_samples)
    if not coverages:
        return {"coverage_median": 0.55, "coverage_p10": 0.30, "coverage_p90": 0.75}
    def percentile(p: float) -> float:
        index = int(round((len(coverages) - 1) * p))
        return float(coverages[max(0, min(len(coverages) - 1, index))])
    return {
        "coverage_median": float(median(coverages)),
        "coverage_p10": percentile(0.10),
        "coverage_p90": percentile(0.90),
    }


def overlay_mask(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha: int = 115) -> Image.Image:
    base = image.convert("RGBA")
    tint = Image.new("RGBA", base.size, (*color, alpha))
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    return Image.composite(tint, base, mask_image).convert("RGB")


def make_thumb(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def build_board(rows: list[dict], predictions: dict[str, dict[str, np.ndarray]], out_path: Path, title: str, limit: int) -> None:
    selected = rows[:limit]
    columns = ["image", "gt", "yoloseg-v5", "sam-box-center", "sam-multipoint", "sam-prior", "sam-oracle-gtbox"]
    thumb = (150, 220)
    label_h = 64
    header_h = 56
    sheet_w = len(columns) * thumb[0]
    sheet_h = header_h + max(1, len(selected)) * (thumb[1] + label_h)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), title, fill=(0, 0, 0))
    for col, name in enumerate(columns):
        draw.text((col * thumb[0] + 4, 32), name[:18], fill=(0, 0, 0))
    for row_index, row in enumerate(selected):
        y = header_h + row_index * (thumb[1] + label_h)
        image = Image.open(row["image_path"]).convert("RGB")
        gt = predictions[row["image_key"]]["gt"]
        method_masks = predictions[row["image_key"]]
        images = {
            "image": image,
            "gt": overlay_mask(image, gt, (40, 210, 80)),
        }
        for name in columns[2:]:
            if name in method_masks:
                color = (40, 180, 255) if not name.startswith("sam") else (255, 150, 40)
                images[name] = overlay_mask(image, method_masks[name], color)
            else:
                images[name] = Image.new("RGB", image.size, (245, 245, 245))
        for col, name in enumerate(columns):
            sheet.paste(make_thumb(images[name], thumb), (col * thumb[0], y))
        label = (
            f"{Path(row['image_path']).name[:64]}  "
            f"YOLO={row.get('iou_yoloseg-v5', 0):.3f}  "
            f"SAMprior={row.get('iou_sam-prior', 0):.3f}  "
            f"Oracle={row.get('iou_sam-oracle-gtbox', 0):.3f}"
        )
        draw.text((4, y + thumb[1] + 6), label, fill=(0, 0, 0))
        draw.text((4, y + thumb[1] + 28), f"split={row['split']}", fill=(80, 80, 80))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def summarize(records: list[dict]) -> dict[str, dict[str, float]]:
    methods = sorted({str(row["method"]) for row in records})
    splits = sorted({str(row["split"]) for row in records})
    summary: dict[str, dict[str, float]] = {}
    for split in splits:
        for method in methods:
            rows = [row for row in records if row["split"] == split and row["method"] == method]
            if not rows:
                continue
            key = f"{split}/{method}"
            summary[key] = {
                "count": len(rows),
                "iou_mean": mean(float(row["iou"]) for row in rows),
                "iou_median": median(float(row["iou"]) for row in rows),
                "dice_mean": mean(float(row["dice"]) for row in rows),
                "precision_mean": mean(float(row["precision"]) for row in rows),
                "recall_mean": mean(float(row["recall"]) for row in rows),
                "pred_coverage_mean": mean(float(row["pred_coverage"]) for row in rows),
                "gt_coverage_mean": mean(float(row["gt_coverage"]) for row in rows),
                "runtime_sec_mean": mean(float(row["runtime_sec"]) for row in rows),
                "runtime_img_per_sec": 1.0 / max(1e-9, mean(float(row["runtime_sec"]) for row in rows)),
            }
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_split(
    split: str,
    samples: list[Sample],
    yolo_model,
    predictor,
    prior: dict[str, float],
    args: argparse.Namespace,
    predictions_for_board: dict[str, dict[str, np.ndarray]],
) -> list[dict]:
    records: list[dict] = []
    methods = ["yoloseg-v5", "sam-box", "sam-box-center", "sam-multipoint", "sam-prior", "sam-oracle-gtbox"]
    for index, sample in enumerate(samples, start=1):
        image = Image.open(sample.image_path).convert("RGB")
        image_key = str(sample.image_path)
        method_masks: dict[str, np.ndarray] = {"gt": sample.gt_mask}
        runtime: dict[str, float] = {}

        start = time.perf_counter()
        method_masks["yoloseg-v5"] = yolo_seg_mask(yolo_model, image, args.yolo_imgsz, args.yolo_conf, args.device)
        runtime["yoloseg-v5"] = time.perf_counter() - start

        image_np = np.asarray(image)
        start = time.perf_counter()
        predictor.set_image(image_np)
        encoder_time = time.perf_counter() - start

        start = time.perf_counter()
        candidates = sam_predict_candidates(predictor, sample, include_oracle=True)
        decoder_total = time.perf_counter() - start
        decoder_unit = decoder_total / max(1, len(candidates))

        for name in ["sam-box", "sam-box-center", "sam-multipoint", "sam-oracle-gtbox"]:
            if name in candidates:
                method_masks[name] = candidates[name][0]
                runtime[name] = encoder_time + decoder_unit
        method_masks["sam-prior"] = choose_sam_prior(candidates, prior)
        runtime["sam-prior"] = encoder_time + decoder_unit

        predictions_for_board[image_key] = method_masks

        for method in methods:
            if method not in method_masks:
                continue
            metrics = mask_metrics(method_masks[method], sample.gt_mask)
            records.append(
                {
                    "split": split,
                    "image_path": str(sample.image_path),
                    "method": method,
                    "runtime_sec": runtime.get(method, 0.0),
                    **metrics,
                }
            )
        if index % 25 == 0:
            print(f"{split}: processed {index}/{len(samples)}", flush=True)
    return records


def rows_for_board(records: list[dict], split: str) -> list[dict]:
    grouped: dict[str, dict] = {}
    for record in records:
        if record["split"] != split:
            continue
        key = str(record["image_path"])
        grouped.setdefault(key, {"image_path": key, "image_key": key, "split": split})
        grouped[key][f"iou_{record['method']}"] = float(record["iou"])
    return list(grouped.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAM prompt variants against trained YOLO-seg on corn visible masks.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/corn_yolo_visible_merged_v5_dataset"))
    parser.add_argument("--yoloseg-weights", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-model-type", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_sam_vs_yoloseg_v1"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--yolo-imgsz", type=int, default=960)
    parser.add_argument("--yolo-conf", type=float, default=0.03)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--board-limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    train_samples = iter_samples(args.dataset_root, "train", args.limit_train or None)
    val_samples = iter_samples(args.dataset_root, "val", args.limit_val or None)
    prior = coverage_prior(train_samples)
    print(f"train={len(train_samples)} val={len(val_samples)} coverage_prior={prior}", flush=True)

    from ultralytics import YOLO
    from segment_anything import SamPredictor, sam_model_registry
    import torch

    yolo_model = YOLO(str(args.yoloseg_weights))
    sam = sam_model_registry[args.sam_model_type](checkpoint=str(args.sam_checkpoint))
    sam.to(device=args.device)
    predictor = SamPredictor(sam)

    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize()

    predictions_for_board: dict[str, dict[str, np.ndarray]] = {}
    records: list[dict] = []
    records.extend(evaluate_split("train", train_samples, yolo_model, predictor, prior, args, predictions_for_board))
    records.extend(evaluate_split("val", val_samples, yolo_model, predictor, prior, args, predictions_for_board))

    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "metrics_per_image.csv", records)
    summary = summarize(records)
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset_root": str(args.dataset_root),
                "yoloseg_weights": str(args.yoloseg_weights),
                "sam_checkpoint": str(args.sam_checkpoint),
                "sam_model_type": args.sam_model_type,
                "prior": prior,
                "device": args.device,
                "yolo_imgsz": args.yolo_imgsz,
                "yolo_conf": args.yolo_conf,
                "limit_train": args.limit_train,
                "limit_val": args.limit_val,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    val_rows = rows_for_board(records, "val")
    random_rows = val_rows[:]
    random.shuffle(random_rows)
    build_board(random_rows, predictions_for_board, args.out_dir / "val_random_compare.jpg", "Corn val: random SAM vs YOLO-seg comparison", args.board_limit)

    build_board(
        sorted(val_rows, key=lambda row: row.get("iou_yoloseg-v5", 0.0) - row.get("iou_sam-prior", 0.0), reverse=True),
        predictions_for_board,
        args.out_dir / "val_yoloseg_better.jpg",
        "Corn val: YOLO-seg better than SAM-prior",
        args.board_limit,
    )
    build_board(
        sorted(val_rows, key=lambda row: row.get("iou_sam-prior", 0.0) - row.get("iou_yoloseg-v5", 0.0), reverse=True),
        predictions_for_board,
        args.out_dir / "val_sam_better.jpg",
        "Corn val: SAM-prior better than YOLO-seg",
        args.board_limit,
    )
    build_board(
        sorted(val_rows, key=lambda row: max(row.get("iou_yoloseg-v5", 0.0), row.get("iou_sam-prior", 0.0))),
        predictions_for_board,
        args.out_dir / "val_low_iou_cases.jpg",
        "Corn val: hardest cases",
        args.board_limit,
    )
    print(f"Wrote results to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

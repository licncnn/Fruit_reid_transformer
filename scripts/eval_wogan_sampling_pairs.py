from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Record:
    index: int
    path: str
    pid: str


@dataclass(frozen=True)
class MethodSpec:
    name: str
    key: str
    template: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wogan fixed-checkpoint repeated query sampling, paired AP/INP analysis, and RA-v1 visualization."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--framework", choices=("rottrans", "adafreq"), default="rottrans")
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--sampling-seed", type=int, default=20260624)
    parser.add_argument("--seeds", nargs="+", default=["1234", "2027", "777"])
    parser.add_argument("--gallery-labels", nargs="+", default=["G2", "G4", "Gall"])
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--visual-cases", type=int, default=4)
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        help="Method spec in 'Name|key|weight_template' format. Template may contain {seed}.",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def load_method_specs(args: argparse.Namespace) -> list[MethodSpec]:
    if args.method:
        specs = []
        for raw in args.method:
            parts = raw.split("|", 2)
            if len(parts) != 3:
                raise ValueError(f"--method must be 'Name|key|template', got: {raw}")
            specs.append(MethodSpec(parts[0], parts[1], parts[2]))
        return specs
    return [
        MethodSpec(
            "HFA-NoRW",
            "hfa_no_rw",
            "outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_2gallery/hfa_no_rw_seed{seed}/transformer_20.pth",
        ),
        MethodSpec(
            "HFA-RW",
            "hfa_rw",
            "outputs/RotTrans/wogan_object_aware_hfa_rw_stage31_sam_oldaug_3seed_2gallery/hfa_rw_old_seed{seed}/transformer_20.pth",
        ),
        MethodSpec(
            "SAM + old reliability",
            "sam_old_reliability",
            "outputs/RotTrans/wogan_sam_centerfix_stage35_2gallery_all/sam_old_reliability_seed{seed}/transformer_20.pth",
        ),
        MethodSpec(
            "RA-v1 outside penalty",
            "ra_v1_outside_penalty",
            "outputs/RotTrans/wogan_sam_centerfix_stage35_2gallery_all/ra_v1_outside_penalty_seed{seed}/transformer_20.pth",
        ),
    ]


def resolve_repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path


def records_from_manifest(args: argparse.Namespace) -> list[Record]:
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    test_ids = list(payload.get("protocol", {}).get("test_ids") or [])
    if not test_ids:
        raise RuntimeError("manifest protocol does not contain test_ids")
    records: list[Record] = []
    index = 0
    for pid in sorted(test_ids, key=natural_key):
        identity_dir = args.image_root / pid
        if not identity_dir.exists():
            raise FileNotFoundError(f"missing identity dir: {identity_dir}")
        for image_path in sorted(identity_dir.iterdir(), key=lambda item: natural_key(item.name)):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(Record(index=index, path=str(image_path), pid=pid))
                index += 1
    if not records:
        raise RuntimeError("no test records found")
    return records


def build_eval_dataset(records: list[Record], camid: int) -> list[tuple[str, int, int, int]]:
    pid_to_label = {pid: idx for idx, pid in enumerate(sorted({record.pid for record in records}, key=natural_key))}
    return [(record.path, pid_to_label[record.pid], camid, 1) for record in records]


@torch.no_grad()
def extract_features(
    *,
    cfg,
    make_model,
    records: list[Record],
    weight: Path,
    pretrain: Path,
    num_classes: int,
    batch_size: int,
    camid: int,
) -> np.ndarray:
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn

    cfg.defrost()
    cfg.MODEL.PRETRAIN_PATH = str(pretrain)
    cfg.TEST.WEIGHT = str(weight)
    cfg.TEST.IMS_PER_BATCH = int(batch_size)
    cfg.freeze()

    model = make_model(cfg, num_class=num_classes, camera_num=2, view_num=1)
    model.load_param(str(weight))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    loader = torch.utils.data.DataLoader(
        ImageDataset(build_eval_dataset(records, camid), transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )

    chunks: list[torch.Tensor] = []
    for images, _pid, _camid, camids, viewids, _paths in loader:
        images = images.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(images, cam_label=camids, view_label=viewids)
        feat = torch.nn.functional.normalize(feat, dim=1, p=2)
        chunks.append(feat.cpu())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0).numpy().astype(np.float32)


def squared_euclidean(qf: np.ndarray, gf: np.ndarray) -> np.ndarray:
    return (
        np.sum(qf * qf, axis=1, keepdims=True)
        + np.sum(gf * gf, axis=1, keepdims=True).T
        - 2.0 * (qf @ gf.T)
    ).astype(np.float32)


def label_to_gallery_shots(label: str) -> int | None:
    if label.lower() in {"gall", "all"}:
        return None
    match = re.fullmatch(r"[Gg](\d+)", label)
    if not match:
        raise ValueError(f"unsupported gallery label: {label}")
    return int(match.group(1))


def sample_query_gallery(
    records_by_pid: dict[str, list[Record]],
    *,
    gallery_label: str,
    repeat: int,
    sampling_seed: int,
) -> tuple[list[int], list[int]]:
    gallery_shots = label_to_gallery_shots(gallery_label)
    query_indices: list[int] = []
    gallery_indices: list[int] = []
    for pid in sorted(records_by_pid, key=natural_key):
        records = list(records_by_pid[pid])
        rng = random.Random(sampling_seed + repeat * 1_000_003 + sum(ord(ch) for ch in pid))
        rng.shuffle(records)
        if len(records) < 2:
            continue
        query = records[0]
        remaining = records[1:]
        selected_gallery = remaining if gallery_shots is None else remaining[: min(gallery_shots, len(remaining))]
        if not selected_gallery:
            continue
        query_indices.append(query.index)
        gallery_indices.extend(record.index for record in selected_gallery)
    return query_indices, gallery_indices


def per_query_metrics(
    distmat: np.ndarray,
    q_pids: list[str],
    g_pids: list[str],
    *,
    q_paths: list[str],
    g_paths: list[str],
    max_rank: int = 50,
) -> tuple[dict[str, float], list[dict[str, object]], np.ndarray]:
    orders = np.argsort(distmat, axis=1)
    cmc_rows: list[np.ndarray] = []
    aps: list[float] = []
    inps: list[float] = []
    rows: list[dict[str, object]] = []
    for q_idx, q_pid in enumerate(q_pids):
        order = orders[q_idx]
        matches = np.asarray([g_pids[int(g_idx)] == q_pid for g_idx in order], dtype=np.int32)
        if not np.any(matches):
            continue
        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inp = float(cumulative[hardest_positive] / (hardest_positive + 1.0))
        precision_at_k = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        ap = float((precision_at_k * matches).sum() / matches.sum())
        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])
        aps.append(ap)
        inps.append(inp)
        rows.append(
            {
                "query_local_index": q_idx,
                "query_pid": q_pid,
                "query_path": q_paths[q_idx],
                "AP": ap,
                "INP": inp,
                "rank1": float(matches[0]),
                "first_positive_rank": int(positive_indexes[0]) + 1,
                "hardest_positive_rank": hardest_positive + 1,
                "top1_pid": g_pids[int(order[0])],
                "top1_path": g_paths[int(order[0])],
            }
        )
    if not rows:
        raise RuntimeError("no valid queries for sampled split")
    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    metrics = {
        "valid_queries": float(len(rows)),
        "mAP": float(np.mean(aps)),
        "mINP": float(np.mean(inps)),
        "rank1": float(cmc_mean[0]),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }
    return metrics, rows, orders


def self_removal_metrics(features: np.ndarray, records: list[Record]) -> dict[str, float]:
    distmat = squared_euclidean(features, features)
    pids = np.asarray([record.pid for record in records])
    orders = np.argsort(distmat, axis=1)
    cmc_rows: list[np.ndarray] = []
    aps: list[float] = []
    inps: list[float] = []
    max_rank = 50
    for query_index in range(len(records)):
        order = orders[query_index]
        order = order[order != query_index]
        matches = (pids[order] == pids[query_index]).astype(np.int32)
        if not np.any(matches):
            continue
        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inps.append(float(cumulative[hardest_positive] / (hardest_positive + 1.0)))
        precision_at_k = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        aps.append(float((precision_at_k * matches).sum() / matches.sum()))
        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])
    if not cmc_rows:
        raise RuntimeError("no valid self-removal queries")
    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return {
        "valid_queries": float(len(cmc_rows)),
        "mAP": float(np.mean(aps)),
        "mINP": float(np.mean(inps)),
        "rank1": float(cmc_mean[0]),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def std(values) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((value - m) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize_sampling(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["gallery"]), str(row["method"]), str(row["key"]))].append(row)
    output = []
    for (gallery, method, key), items in sorted(groups.items(), key=lambda item: (item[0][0], item[0][2])):
        def repeat_key(value: str) -> tuple[int, int | str]:
            return (0, int(value)) if value.isdigit() else (1, value)

        output.append(
            {
                "gallery": gallery,
                "method": method,
                "key": key,
                "n": len(items),
                "seeds": ",".join(sorted({str(item["seed"]) for item in items}, key=natural_key)),
                "repeats": ",".join(sorted({str(item["repeat"]) for item in items}, key=repeat_key)),
                "mAP_mean": mean(float(item["mAP"]) for item in items),
                "mAP_std": std(float(item["mAP"]) for item in items),
                "rank1_mean": mean(float(item["rank1"]) for item in items),
                "rank1_std": std(float(item["rank1"]) for item in items),
                "mINP_mean": mean(float(item["mINP"]) for item in items),
                "mINP_std": std(float(item["mINP"]) for item in items),
            }
        )
    return output


def summarize_pairs(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for gallery in sorted({str(row["gallery"]) for row in rows}, key=natural_key):
        items = [row for row in rows if str(row["gallery"]) == gallery]
        for metric in ("AP", "INP"):
            deltas = np.asarray([float(row[f"delta_{metric}"]) for row in items], dtype=np.float64)
            output.append(
                {
                    "gallery": gallery,
                    "metric": metric,
                    "n_queries": len(items),
                    "mean_delta": float(np.mean(deltas)),
                    "median_delta": float(np.median(deltas)),
                    "win_rate": float(np.mean(deltas > 1e-12)),
                    "tie_rate": float(np.mean(np.abs(deltas) <= 1e-12)),
                    "loss_rate": float(np.mean(deltas < -1e-12)),
                    "p25_delta": float(np.percentile(deltas, 25)),
                    "p75_delta": float(np.percentile(deltas, 75)),
                }
            )
    return output


def mask_path_for(image_path: str, image_root: Path, mask_root: Path) -> Path:
    path = Path(image_path)
    rel = path.resolve().relative_to(image_root.resolve())
    return mask_root / rel.parent / f"{path.stem}.png"


def fit_image(path: str, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)


def high_map(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    h, w = gray.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass))).astype(np.float32)
    high -= float(high.min())
    return high


def diagnostic_images(image_path: str, image_root: Path, mask_root: Path, size: int = 128) -> tuple[Image.Image, Image.Image, Image.Image]:
    original = Image.open(image_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if mask_path.exists():
        mask = Image.open(mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    else:
        mask = Image.new("L", (size, size), 255)
    mask_arr = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)
    high = high_map(original)
    outside = high * (1.0 - mask_arr)
    max_value = max(float(high.max()), 1e-6)
    outside_img = Image.fromarray(np.clip(outside / max_value * 255.0, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    mask_rgb = Image.new("RGB", (size, size), (20, 20, 20))
    fruit = Image.new("RGB", (size, size), (245, 245, 245))
    mask_rgb.paste(fruit, (0, 0), Image.fromarray((mask_arr * 255).astype(np.uint8), mode="L"))
    return original, mask_rgb, outside_img


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(20, 20, 20)) -> None:
    draw.text(xy, text, fill=fill)


def make_case_board(
    *,
    case: dict[str, object],
    records: list[Record],
    image_root: Path,
    mask_root: Path,
    out_path: Path,
    topk: int,
) -> None:
    q_path = str(case["query_path"])
    hfa_top = list(case["hfa_top_paths"])[:topk]
    ra_top = list(case["ra_top_paths"])[:topk]
    hfa_pids = list(case["hfa_top_pids"])[:topk]
    ra_pids = list(case["ra_top_pids"])[:topk]
    q_pid = str(case["query_pid"])

    tile = 126
    gap = 10
    label_h = 24
    left_cols = 3
    top_cols = topk
    width = gap + (left_cols + top_cols) * (tile + gap)
    row_h = tile + label_h + gap
    header_h = 62
    height = header_h + row_h * 3 + gap
    board = Image.new("RGB", (width, height), (248, 248, 248))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, width, header_h], fill=(34, 36, 44))
    title = (
        f"{case['case_type']} | {case['gallery']} seed={case['seed']} repeat={case['repeat']} "
        f"query={q_pid} dINP={float(case['delta_INP']):+.3f} dAP={float(case['delta_AP']):+.3f}"
    )
    draw_label(draw, (8, 8), title[:170], fill=(255, 255, 255))
    draw_label(draw, (8, 32), Path(q_path).name, fill=(225, 225, 225))

    q_img, mask_img, outside_img = diagnostic_images(q_path, image_root, mask_root, size=tile)
    left_items = [("Query", q_img), ("SAM mask", mask_img), ("outside-HF", outside_img)]
    for col, (label, image) in enumerate(left_items):
        x = gap + col * (tile + gap)
        y = header_h + label_h
        draw_label(draw, (x, header_h + 3), label)
        board.paste(image, (x, y))

    def draw_top_row(row: int, title: str, paths: list[str], pids: list[str]) -> None:
        y0 = header_h + row * row_h
        draw_label(draw, (gap, y0 + 3), title)
        for idx, path in enumerate(paths):
            x = gap + (left_cols + idx) * (tile + gap)
            image = fit_image(path, (tile, tile))
            canvas = Image.new("RGB", (tile, tile), (235, 235, 235))
            canvas.paste(image, ((tile - image.width) // 2, (tile - image.height) // 2))
            board.paste(canvas, (x, y0 + label_h))
            ok = str(pids[idx]) == q_pid
            color = (0, 120, 40) if ok else (180, 30, 30)
            draw_label(draw, (x, y0 + 3), f"top{idx + 1} {pids[idx]}", fill=color)

    draw_top_row(1, "HFA-RW Top-5", hfa_top, hfa_pids)
    draw_top_row(2, "RA-v1 Top-5", ra_top, ra_pids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=94)


def select_unique_cases(cases: list[dict[str, object]], *, gallery: str, reverse: bool, limit: int) -> list[dict[str, object]]:
    selected = []
    seen_paths = set()
    candidates = [case for case in cases if str(case["gallery"]) == gallery]
    candidates.sort(key=lambda row: float(row["delta_INP"]), reverse=reverse)
    for case in candidates:
        path = str(case["query_path"])
        if path in seen_paths:
            continue
        selected.append(case)
        seen_paths.add(path)
        if len(selected) >= limit:
            break
    return selected


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    args.repo_root = args.repo_root.resolve()
    args.config_file = resolve_repo_path(args.repo_root, args.config_file)
    args.manifest = resolve_repo_path(args.repo_root, args.manifest)
    args.image_root = resolve_repo_path(args.repo_root, args.image_root)
    args.mask_root = resolve_repo_path(args.repo_root, args.mask_root)
    args.pretrain = resolve_repo_path(args.repo_root, args.pretrain)
    args.out_dir = resolve_repo_path(args.repo_root, args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    framework_dir = "RotTrans" if args.framework == "rottrans" else "AdaFreq"
    sys.path.insert(0, str((args.repo_root / "third_party" / framework_dir).resolve()))
    from config import cfg
    from model import make_model

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.freeze()

    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    num_classes = int(manifest_payload.get("protocol", {}).get("train_id_count") or len(manifest_payload["protocol"]["train_ids"]))
    records = records_from_manifest(args)
    records_by_pid: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        records_by_pid[record.pid].append(record)
    for items in records_by_pid.values():
        items.sort(key=lambda record: natural_key(Path(record.path).name))

    method_specs = load_method_specs(args)
    features: dict[tuple[str, str, int], np.ndarray] = {}
    for spec in method_specs:
        for seed in args.seeds:
            weight = resolve_repo_path(args.repo_root, spec.template.format(seed=seed))
            if not weight.exists():
                raise FileNotFoundError(f"missing weight for {spec.name} seed={seed}: {weight}")
            for camid in (0, 1):
                cache_path = args.out_dir / "feature_cache" / f"{spec.key}_seed{seed}_cam{camid}.npz"
                if cache_path.exists():
                    payload = np.load(cache_path, allow_pickle=False)
                    feat = payload["features"].astype(np.float32)
                else:
                    print(f"EXTRACT {spec.name} seed={seed} camid={camid} weight={weight}", flush=True)
                    feat = extract_features(
                        cfg=cfg,
                        make_model=make_model,
                        records=records,
                        weight=weight,
                        pretrain=args.pretrain,
                        num_classes=num_classes,
                        batch_size=args.batch_size,
                        camid=camid,
                    )
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        cache_path,
                        features=feat,
                        paths=np.asarray([record.path for record in records]),
                        pids=np.asarray([record.pid for record in records]),
                    )
                features[(spec.key, str(seed), camid)] = feat

    sampling_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    visual_cases: list[dict[str, object]] = []
    per_query_by_key: dict[tuple[str, str, str, int, str], list[dict[str, object]]] = {}

    for seed in args.seeds:
        for repeat in range(args.repeats):
            for gallery_label in args.gallery_labels:
                query_indices, gallery_indices = sample_query_gallery(
                    records_by_pid,
                    gallery_label=gallery_label,
                    repeat=repeat,
                    sampling_seed=args.sampling_seed,
                )
                q_pids = [records[index].pid for index in query_indices]
                g_pids = [records[index].pid for index in gallery_indices]
                q_paths = [records[index].path for index in query_indices]
                g_paths = [records[index].path for index in gallery_indices]

                for spec in method_specs:
                    qf = features[(spec.key, str(seed), 0)][query_indices]
                    gf = features[(spec.key, str(seed), 1)][gallery_indices]
                    distmat = squared_euclidean(qf, gf)
                    metrics, query_rows, orders = per_query_metrics(
                        distmat,
                        q_pids,
                        g_pids,
                        q_paths=q_paths,
                        g_paths=g_paths,
                    )
                    sampling_rows.append(
                        {
                            "gallery": gallery_label,
                            "method": spec.name,
                            "key": spec.key,
                            "seed": seed,
                            "repeat": repeat,
                            "num_query": len(query_indices),
                            "num_gallery": len(gallery_indices),
                            "mAP": metrics["mAP"] * 100.0,
                            "rank1": metrics["rank1"] * 100.0,
                            "mINP": metrics["mINP"] * 100.0,
                            "rank5": metrics["rank5"] * 100.0,
                            "rank10": metrics["rank10"] * 100.0,
                        }
                    )
                    for row in query_rows:
                        row.update({"gallery": gallery_label, "method": spec.name, "key": spec.key, "seed": seed, "repeat": repeat})
                    per_query_by_key[(spec.key, str(seed), gallery_label, repeat, "rows")] = query_rows
                    per_query_by_key[(spec.key, str(seed), gallery_label, repeat, "orders")] = [
                        {
                            "orders": orders,
                            "gallery_indices": gallery_indices,
                            "g_pids": g_pids,
                            "g_paths": g_paths,
                        }
                    ]

                hfa_rows = per_query_by_key[("hfa_rw", str(seed), gallery_label, repeat, "rows")]
                ra_rows = per_query_by_key[("ra_v1_outside_penalty", str(seed), gallery_label, repeat, "rows")]
                hfa_by_path = {str(row["query_path"]): row for row in hfa_rows}
                ra_by_path = {str(row["query_path"]): row for row in ra_rows}
                hfa_orders_info = per_query_by_key[("hfa_rw", str(seed), gallery_label, repeat, "orders")][0]
                ra_orders_info = per_query_by_key[("ra_v1_outside_penalty", str(seed), gallery_label, repeat, "orders")][0]

                for local_q_idx, query_path in enumerate(q_paths):
                    if query_path not in hfa_by_path or query_path not in ra_by_path:
                        continue
                    hfa = hfa_by_path[query_path]
                    ra = ra_by_path[query_path]
                    delta_ap = float(ra["AP"]) - float(hfa["AP"])
                    delta_inp = float(ra["INP"]) - float(hfa["INP"])
                    paired_rows.append(
                        {
                            "gallery": gallery_label,
                            "seed": seed,
                            "repeat": repeat,
                            "query_pid": q_pids[local_q_idx],
                            "query_path": query_path,
                            "hfa_AP": hfa["AP"],
                            "ra_AP": ra["AP"],
                            "delta_AP": delta_ap,
                            "hfa_INP": hfa["INP"],
                            "ra_INP": ra["INP"],
                            "delta_INP": delta_inp,
                            "hfa_rank1": hfa["rank1"],
                            "ra_rank1": ra["rank1"],
                            "hfa_first_positive_rank": hfa["first_positive_rank"],
                            "ra_first_positive_rank": ra["first_positive_rank"],
                            "hfa_hardest_positive_rank": hfa["hardest_positive_rank"],
                            "ra_hardest_positive_rank": ra["hardest_positive_rank"],
                        }
                    )
                    hfa_order = hfa_orders_info["orders"][local_q_idx]
                    ra_order = ra_orders_info["orders"][local_q_idx]
                    visual_cases.append(
                        {
                            "gallery": gallery_label,
                            "seed": seed,
                            "repeat": repeat,
                            "query_pid": q_pids[local_q_idx],
                            "query_path": query_path,
                            "delta_AP": delta_ap,
                            "delta_INP": delta_inp,
                            "hfa_top_paths": [g_paths[int(idx)] for idx in hfa_order[: args.topk]],
                            "hfa_top_pids": [g_pids[int(idx)] for idx in hfa_order[: args.topk]],
                            "ra_top_paths": [g_paths[int(idx)] for idx in ra_order[: args.topk]],
                            "ra_top_pids": [g_pids[int(idx)] for idx in ra_order[: args.topk]],
                        }
                    )

    for seed in args.seeds:
        for spec in method_specs:
            metrics = self_removal_metrics(features[(spec.key, str(seed), 0)], records)
            sampling_rows.append(
                {
                    "gallery": "self-removal",
                    "method": spec.name,
                    "key": spec.key,
                    "seed": seed,
                    "repeat": "full",
                    "num_query": len(records),
                    "num_gallery": len(records),
                    "mAP": metrics["mAP"] * 100.0,
                    "rank1": metrics["rank1"] * 100.0,
                    "mINP": metrics["mINP"] * 100.0,
                    "rank5": metrics["rank5"] * 100.0,
                    "rank10": metrics["rank10"] * 100.0,
                }
            )

    sampling_fields = [
        "gallery",
        "method",
        "key",
        "seed",
        "repeat",
        "num_query",
        "num_gallery",
        "mAP",
        "rank1",
        "mINP",
        "rank5",
        "rank10",
    ]
    write_tsv(args.out_dir / "wogan_query_sampling_seed_repeat_rows.tsv", sampling_rows, sampling_fields)
    summary_rows = summarize_sampling(sampling_rows)
    write_tsv(
        args.out_dir / "wogan_query_sampling_mean_std.tsv",
        summary_rows,
        ["gallery", "method", "key", "n", "seeds", "repeats", "mAP_mean", "mAP_std", "rank1_mean", "rank1_std", "mINP_mean", "mINP_std"],
    )
    paired_fields = [
        "gallery",
        "seed",
        "repeat",
        "query_pid",
        "query_path",
        "hfa_AP",
        "ra_AP",
        "delta_AP",
        "hfa_INP",
        "ra_INP",
        "delta_INP",
        "hfa_rank1",
        "ra_rank1",
        "hfa_first_positive_rank",
        "ra_first_positive_rank",
        "hfa_hardest_positive_rank",
        "ra_hardest_positive_rank",
    ]
    write_tsv(args.out_dir / "wogan_ra_v1_vs_hfa_rw_per_query.tsv", paired_rows, paired_fields)
    pair_summary = summarize_pairs(paired_rows)
    write_tsv(
        args.out_dir / "wogan_ra_v1_vs_hfa_rw_paired_summary.tsv",
        pair_summary,
        ["gallery", "metric", "n_queries", "mean_delta", "median_delta", "win_rate", "tie_rate", "loss_rate", "p25_delta", "p75_delta"],
    )

    visual_rows: list[dict[str, object]] = []
    for gallery_label in args.gallery_labels:
        for case_type, reverse in (("gain", True), ("drop", False)):
            selected = select_unique_cases(visual_cases, gallery=gallery_label, reverse=reverse, limit=args.visual_cases)
            for rank, case in enumerate(selected, start=1):
                case = dict(case)
                case["case_type"] = case_type
                out_path = args.out_dir / "visuals" / gallery_label / case_type / f"{rank:02d}_{Path(str(case['query_path'])).stem}_dinp_{float(case['delta_INP']):+.3f}.jpg"
                make_case_board(
                    case=case,
                    records=records,
                    image_root=args.image_root,
                    mask_root=args.mask_root,
                    out_path=out_path,
                    topk=args.topk,
                )
                visual_rows.append(
                    {
                        "gallery": gallery_label,
                        "case_type": case_type,
                        "rank": rank,
                        "query_pid": case["query_pid"],
                        "query_path": case["query_path"],
                        "delta_AP": case["delta_AP"],
                        "delta_INP": case["delta_INP"],
                        "image": str(out_path),
                    }
                )
    write_tsv(args.out_dir / "wogan_ra_v1_visual_cases.tsv", visual_rows)

    payload = {
        "manifest": str(args.manifest),
        "image_root": str(args.image_root),
        "mask_root": str(args.mask_root),
        "records": len(records),
        "ids": len(records_by_pid),
        "seeds": args.seeds,
        "repeats": args.repeats,
        "gallery_labels": args.gallery_labels,
        "methods": [spec.__dict__ for spec in method_specs],
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print((args.out_dir / "wogan_query_sampling_mean_std.tsv").read_text(encoding="utf-8"))
    print((args.out_dir / "wogan_ra_v1_vs_hfa_rw_paired_summary.tsv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

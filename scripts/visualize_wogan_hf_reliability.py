from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Wogan HF reliability masks and retrieval cases.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--rottrans-config", type=Path, required=True)
    parser.add_argument("--hf-config", type=Path, required=True)
    parser.add_argument("--adafreq-config", type=Path, required=True)
    parser.add_argument("--hf-no-region-weight", type=Path, required=True)
    parser.add_argument("--hf-reliability-weight", type=Path, required=True)
    parser.add_argument("--adafreq-weight", type=Path, required=True)
    parser.add_argument("--rottrans-weight", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    parser.add_argument("--max-success", type=int, default=6)
    parser.add_argument("--max-failure", type=int, default=4)
    parser.add_argument("--max-reliability", type=int, default=6)
    return parser.parse_args()


def load_records(manifest: Path, split: str) -> tuple[dict[str, object], list[dict[str, str]], list[dict[str, str]]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    return payload, eval_payload["query"], eval_payload["gallery"]


def activate_framework(repo_root: Path, framework: str) -> None:
    root_name = "RotTrans" if framework == "rottrans" else "AdaFreq"
    root = (repo_root / "third_party" / root_name).resolve()
    third_party_roots = {
        str((repo_root / "third_party" / "RotTrans").resolve()),
        str((repo_root / "third_party" / "AdaFreq").resolve()),
    }
    sys.path[:] = [entry for entry in sys.path if entry not in third_party_roots]
    for module_name in list(sys.modules):
        if module_name.split(".", 1)[0] in {"config", "datasets", "model", "utils", "processor", "solver", "loss", "layers"}:
            del sys.modules[module_name]
    sys.path.insert(0, str(root))


def cache_path(cache_dir: Path | None, tag: str, weight: Path, split: str) -> Path | None:
    if cache_dir is None:
        return None
    safe = f"{tag}_{weight.parent.name}_{weight.stem}_{split}.npz"
    return cache_dir / safe


def extract_features(
    repo_root: Path,
    manifest_payload: dict[str, object],
    records: list[dict[str, str]],
    framework: str,
    config_file: Path,
    weight: Path,
    pretrain: Path,
    opts: list[str],
    batch_size: int,
    device_id: str,
    cache_dir: Path | None,
    split: str,
    tag: str,
) -> np.ndarray:
    cpath = cache_path(cache_dir, tag, weight, split)
    if cpath is not None and cpath.exists():
        return np.load(cpath, allow_pickle=False)["features"]

    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    import torch
    import torchvision.transforms as T

    activate_framework(repo_root, framework)
    from config import cfg as base_cfg
    from model import make_model

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(config_file))
    if opts:
        cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(device_id)
    cfg.MODEL.PRETRAIN_PATH = str(pretrain)
    cfg.TEST.WEIGHT = str(weight)
    cfg.TEST.IMS_PER_BATCH = batch_size
    cfg.freeze()

    train_ids = sorted({str(item["pid"]) for item in manifest_payload["train"]})
    num_classes = len(train_ids)
    model = make_model(cfg, num_class=num_classes, camera_num=1, view_num=1)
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

    class RecordDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, str]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int):
            item = self.items[index]
            image = Image.open(item["path"]).convert("RGB")
            return transform(image), index

    loader = torch.utils.data.DataLoader(
        RecordDataset(records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    features: list[np.ndarray] = []
    with torch.no_grad():
        for images, _indices in loader:
            images = images.to(device)
            camids = torch.zeros(images.size(0), dtype=torch.long, device=device)
            viewids = torch.zeros(images.size(0), dtype=torch.long, device=device)
            output = model(images, cam_label=camids, view_label=viewids)
            if isinstance(output, (tuple, list)):
                output = output[0]
            output = torch.nn.functional.normalize(output, p=2, dim=1)
            features.append(output.detach().cpu().numpy().astype(np.float32))

    all_features = np.concatenate(features, axis=0)
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cpath, features=all_features)
    return all_features


def euclidean_square(qf: np.ndarray, gf: np.ndarray) -> np.ndarray:
    q2 = np.sum(qf * qf, axis=1, keepdims=True)
    g2 = np.sum(gf * gf, axis=1, keepdims=True).T
    return (q2 + g2 - 2.0 * qf @ gf.T).astype(np.float32)


def correct_rank(order: np.ndarray, q_pid: str, gallery: list[dict[str, str]]) -> int:
    for rank, gidx in enumerate(order, start=1):
        if str(gallery[int(gidx)]["pid"]) == str(q_pid):
            return rank
    return len(order) + 1


def top1_ok(order: np.ndarray, q_pid: str, gallery: list[dict[str, str]]) -> bool:
    return str(gallery[int(order[0])]["pid"]) == str(q_pid)


def contain_image(path: str, size: tuple[int, int], fill=(246, 246, 246)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, fill)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, float]:
    total = int(mask.sum())
    if total <= 0:
        return np.zeros_like(mask, dtype=np.uint8), 0.0
    visited = np.zeros_like(mask, dtype=bool)
    best_cells: list[tuple[int, int]] = []
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            if visited[y, x] or mask[y, x] == 0:
                continue
            cells: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                cells.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            if len(cells) > len(best_cells):
                best_cells = cells
    component = np.zeros_like(mask, dtype=np.uint8)
    for y, x in best_cells:
        component[y, x] = 1
    return component, len(best_cells) / float(total)


def hf_views(path: str, size: int = 224, keep_ratio: float = 0.50):
    original = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    gray = np.asarray(original.convert("L"), dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    center = (size - 1) / 2.0
    dist2 = (yy - center) ** 2 + (xx - center) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    high = (high - high.min()) / max(float(high.max() - high.min()), 1e-6)

    grid_size = 21
    grid = np.asarray(
        Image.fromarray((high * 255).astype(np.uint8)).resize((grid_size, grid_size), Image.Resampling.BOX),
        dtype=np.float32,
    )
    flat = grid.reshape(-1)
    keep = max(1, min(flat.size, int(math.ceil(flat.size * keep_ratio))))
    threshold = np.partition(flat, flat.size - keep)[flat.size - keep]
    mask_grid = (grid >= threshold).astype(np.uint8)
    component_grid, connectivity = largest_component(mask_grid)
    selected_ratio = float(mask_grid.mean())
    reliability = math.sqrt(selected_ratio) * connectivity

    mask = np.asarray(
        Image.fromarray(mask_grid * 255).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0
    component = np.asarray(
        Image.fromarray(component_grid * 255).resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0

    high_img = Image.fromarray((high * 255).astype(np.uint8)).convert("RGB")
    overlay = original.copy()
    red = Image.new("RGB", (size, size), (245, 50, 35))
    green = Image.new("RGB", (size, size), (35, 190, 80))
    overlay.paste(red, (0, 0), Image.fromarray((mask * 82).astype(np.uint8), mode="L"))
    overlay.paste(green, (0, 0), Image.fromarray((component * 120).astype(np.uint8), mode="L"))
    masked = Image.fromarray((high * mask * 255).astype(np.uint8)).convert("RGB")
    return {
        "original": original,
        "high": high_img,
        "overlay": overlay,
        "masked": masked,
        "selected_ratio": selected_ratio,
        "connectivity": connectivity,
        "reliability": reliability,
    }


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(30, 30, 30)) -> None:
    draw.text(xy, text, fill=fill)


def make_retrieval_board(
    title: str,
    q_idx: int,
    query: list[dict[str, str]],
    gallery: list[dict[str, str]],
    orders: dict[str, np.ndarray],
    method_rows: list[tuple[str, str, tuple[int, int, int]]],
    out_path: Path,
    topk: int,
) -> None:
    cell_w = 150
    cell_h = 172
    header_h = 52
    board = Image.new("RGB", (cell_w * (topk + 1), header_h + cell_h * len(method_rows)), (248, 248, 248))
    draw = ImageDraw.Draw(board)
    q = query[q_idx]
    draw.rectangle([0, 0, board.width, header_h], fill=(34, 36, 44))
    draw_label(draw, (8, 8), title[:150], fill=(255, 255, 255))
    draw_label(draw, (8, 29), f"query={q['pid']}", fill=(225, 225, 225))
    q_img = contain_image(str(q["path"]), (128, 128))

    for row_idx, (label, key, bg) in enumerate(method_rows):
        y = header_h + row_idx * cell_h
        draw.rectangle([0, y, board.width, y + cell_h], fill=bg)
        board.paste(q_img, (10, y + 30))
        draw_label(draw, (10, y + 8), f"Query {q['pid']}")
        order = orders[key][q_idx][:topk]
        for col_idx, gidx in enumerate(order, start=1):
            x = col_idx * cell_w
            g = gallery[int(gidx)]
            image = contain_image(str(g["path"]), (128, 128))
            board.paste(image, (x + 10, y + 30))
            ok = str(g["pid"]) == str(q["pid"])
            fill = (0, 120, 45) if ok else (190, 35, 35)
            draw_label(draw, (x + 10, y + 8), f"{label} top{col_idx}")
            draw_label(draw, (x + 10, y + 140), str(g["pid"]), fill=fill)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def make_mask_board(title: str, records: list[dict[str, str]], out_path: Path, keep_ratio: float) -> list[dict[str, object]]:
    cell_w = 168
    cell_h = 188
    header_h = 52
    board = Image.new("RGB", (cell_w * 4, header_h + cell_h * len(records)), (248, 248, 248))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(34, 36, 44))
    draw_label(draw, (8, 8), title, fill=(255, 255, 255))
    for col, label in enumerate(("original", "FFT high", "mask + largest CC", "masked high")):
        draw_label(draw, (col * cell_w + 8, 30), label, fill=(230, 230, 230))

    rows = []
    for row_idx, record in enumerate(records):
        views = hf_views(str(record["path"]), size=144, keep_ratio=keep_ratio)
        y = header_h + row_idx * cell_h
        for col, key in enumerate(("original", "high", "overlay", "masked")):
            board.paste(views[key], (col * cell_w + 12, y + 34))
        label = (
            f"{record['pid']}  R={views['reliability']:.3f}  "
            f"conn={views['connectivity']:.3f}"
        )
        draw_label(draw, (8, y + 8), label, fill=(25, 25, 25))
        rows.append(
            {
                "pid": record["pid"],
                "path": record["path"],
                "reliability": f"{views['reliability']:.6f}",
                "connectivity": f"{views['connectivity']:.6f}",
                "selected_ratio": f"{views['selected_ratio']:.6f}",
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)
    return rows


def make_contact(paths: list[Path], out_path: Path, columns: int = 1) -> None:
    images = [Image.open(path).convert("RGB") for path in paths if path.exists()]
    if not images:
        return
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    rows = int(math.ceil(len(images) / columns))
    sheet = Image.new("RGB", (width * columns, height * rows), (245, 245, 245))
    for idx, image in enumerate(images):
        sheet.paste(image, ((idx % columns) * width, (idx // columns) * height))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or (args.out_dir / "feature_cache")
    payload, query, gallery = load_records(args.manifest, args.split)
    records = query + gallery
    num_query = len(query)

    common_data_opts = [
        "DATASETS.NAMES",
        "apple_manifest_reid",
        "DATASETS.ROOT_DIR",
        str(args.repo_root / "data"),
        "DATASETS.SPLIT_FILE",
        str(args.manifest),
        "DATASETS.EVAL_SPLIT",
        args.split,
    ]
    hf_base_opts = [
        "MODEL.HF_BRANCH",
        "True",
        "MODEL.HF_MASK_BRANCH",
        "True",
        "MODEL.HF_ATTENTION_MASK_BRANCH",
        "False",
        "MODEL.HF_MASK_STRATEGY",
        "frequency",
        "MODEL.HF_MASK_RATIO",
        str(args.mask_ratio),
        "MODEL.HF_MASK_GRID",
        "[21, 21]",
        "MODEL.HF_ID_WEIGHT",
        "0.05",
        "MODEL.HF_TRIPLET_WEIGHT",
        "0.05",
        "MODEL.HF_EXTRA_WEIGHT",
        "0.05",
        "MODEL.HF_CONSISTENCY_WEIGHT",
        "0.03",
        "MODEL.HF_CONSISTENCY_DETACH",
        "True",
    ]
    hf_no_region_opts = hf_base_opts + [
        "MODEL.HF_RELIABILITY_WEIGHTING",
        "False",
        "MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT",
        "0.0",
        "MODEL.HF_REGION_ROT_TEXTURE_MODE",
        "off",
    ]
    hf_rel_opts = hf_base_opts + [
        "MODEL.HF_RELIABILITY_WEIGHTING",
        "True",
        "MODEL.HF_RELIABILITY_SCORE_MODE",
        "sqrt_area_x_connectivity",
        "MODEL.HF_RELIABILITY_MIN_SCALE",
        "0.25",
        "MODEL.HF_RELIABILITY_GATE_MODE",
        "off",
        "MODEL.HF_REGION_ROT_CONSISTENCY_WEIGHT",
        "0.0",
        "MODEL.HF_REGION_ROT_TEXTURE_MODE",
        "off",
    ]
    adafreq_opts = [
        "DATASETS.NAMES",
        "apple_manifest_reid",
        "DATASETS.ROOT_DIR",
        str(args.repo_root / "data"),
        "DATASETS.SPLIT_FILE",
        str(args.manifest),
        "DATASETS.EVAL_SPLIT",
        args.split,
        "MODEL.SIE_CAMERA",
        "False",
        "MODEL.SIE_VIEW",
        "False",
    ]
    rottrans_opts = common_data_opts + ["MODEL.HF_BRANCH", "False", "MODEL.HF_MASK_BRANCH", "False"]

    features = {}
    for tag, framework, config, weight, opts in [
        ("hf_no_region", "rottrans", args.hf_config, args.hf_no_region_weight, common_data_opts + hf_no_region_opts),
        ("hf_reliability", "rottrans", args.hf_config, args.hf_reliability_weight, common_data_opts + hf_rel_opts),
        ("adafreq", "adafreq", args.adafreq_config, args.adafreq_weight, adafreq_opts),
    ]:
        features[tag] = extract_features(
            args.repo_root,
            payload,
            records,
            framework,
            config,
            weight,
            args.pretrain,
            opts,
            args.batch_size,
            args.device_id,
            cache_dir,
            args.split,
            tag,
        )
    if args.rottrans_weight is not None:
        features["rottrans"] = extract_features(
            args.repo_root,
            payload,
            records,
            "rottrans",
            args.rottrans_config,
            args.rottrans_weight,
            args.pretrain,
            rottrans_opts,
            args.batch_size,
            args.device_id,
            cache_dir,
            args.split,
            "rottrans",
        )

    orders: dict[str, np.ndarray] = {}
    case_metrics: dict[str, list[dict[str, object]]] = {}
    for tag, feats in features.items():
        dist = euclidean_square(feats[:num_query], feats[num_query:])
        order = np.argsort(dist, axis=1)
        orders[tag] = order
        rows = []
        for q_idx, q in enumerate(query):
            q_pid = str(q["pid"])
            rows.append(
                {
                    "q_idx": q_idx,
                    "pid": q_pid,
                    "top1_ok": top1_ok(order[q_idx], q_pid, gallery),
                    "rank": correct_rank(order[q_idx], q_pid, gallery),
                }
            )
        case_metrics[tag] = rows

    summary_rows: list[dict[str, object]] = []
    for q_idx, q in enumerate(query):
        row = {"q_idx": q_idx, "pid": q["pid"], "path": q["path"]}
        for tag in orders:
            row[f"{tag}_top1_ok"] = case_metrics[tag][q_idx]["top1_ok"]
            row[f"{tag}_rank"] = case_metrics[tag][q_idx]["rank"]
            row[f"{tag}_top1_pid"] = gallery[int(orders[tag][q_idx][0])]["pid"]
        summary_rows.append(row)
    write_tsv(args.out_dir / "query_case_summary.tsv", summary_rows)

    success_pool = [
        r
        for r in summary_rows
        if (not bool(r["hf_no_region_top1_ok"])) and bool(r["hf_reliability_top1_ok"])
    ]
    success_pool.sort(key=lambda r: (int(r["hf_no_region_rank"]) - int(r["hf_reliability_rank"])), reverse=True)
    failure_pool = [
        r
        for r in summary_rows
        if bool(r["hf_no_region_top1_ok"]) and (not bool(r["hf_reliability_top1_ok"]))
    ]
    failure_pool.sort(key=lambda r: int(r["hf_reliability_rank"]), reverse=True)

    topk_paths: list[Path] = []
    selected_rows: list[dict[str, object]] = []
    method_rows = [
        ("HF no region", "hf_no_region", (255, 240, 232)),
        ("HF reliability", "hf_reliability", (232, 250, 238)),
    ]
    if "rottrans" in orders:
        method_rows.insert(0, ("RotTrans", "rottrans", (232, 244, 255)))
    for group_name, pool, limit in [
        ("reliability_success", success_pool, args.max_success),
        ("reliability_failure", failure_pool, args.max_failure),
    ]:
        for index, row in enumerate(pool[:limit], start=1):
            q_idx = int(row["q_idx"])
            out = args.out_dir / "topk_hf_reliability" / f"{group_name}_{index:02d}_q{q_idx:03d}_{row['pid']}.jpg"
            title = (
                f"{group_name}: no_region rank={row['hf_no_region_rank']} "
                f"reliability rank={row['hf_reliability_rank']}"
            )
            make_retrieval_board(title, q_idx, query, gallery, orders, method_rows, out, args.topk)
            topk_paths.append(out)
            selected_rows.append({"case_group": group_name, **row})
    make_contact(topk_paths, args.out_dir / "topk_hf_reliability_contact.jpg", columns=1)
    write_tsv(args.out_dir / "selected_topk_cases.tsv", selected_rows)

    adafreq_pool = [
        r
        for r in summary_rows
        if (not bool(r["adafreq_top1_ok"])) and bool(r["hf_reliability_top1_ok"])
    ]
    adafreq_pool.sort(key=lambda r: int(r["adafreq_rank"]), reverse=True)
    adafreq_paths: list[Path] = []
    adafreq_rows: list[dict[str, object]] = []
    ada_rows = [("AdaFreq", "adafreq", (255, 236, 232)), ("HF reliability", "hf_reliability", (232, 250, 238))]
    if "rottrans" in orders:
        ada_rows.insert(0, ("RotTrans", "rottrans", (232, 244, 255)))
    for index, row in enumerate(adafreq_pool[: args.max_success], start=1):
        q_idx = int(row["q_idx"])
        out = args.out_dir / "topk_adafreq_failure" / f"adafreq_failure_{index:02d}_q{q_idx:03d}_{row['pid']}.jpg"
        title = f"AdaFreq failure: AdaFreq rank={row['adafreq_rank']} HF reliability rank={row['hf_reliability_rank']}"
        make_retrieval_board(title, q_idx, query, gallery, orders, ada_rows, out, args.topk)
        adafreq_paths.append(out)
        adafreq_rows.append({"case_group": "adafreq_failure_hf_reliability_success", **row})
    make_contact(adafreq_paths, args.out_dir / "topk_adafreq_failure_contact.jpg", columns=1)
    write_tsv(args.out_dir / "selected_adafreq_failure_cases.tsv", adafreq_rows)

    reliability_rows = []
    scored = []
    for idx, record in enumerate(query):
        views = hf_views(record["path"], size=144, keep_ratio=args.mask_ratio)
        scored.append((float(views["reliability"]), idx, record))
    high_records = [item[2] for item in sorted(scored, reverse=True)[: args.max_reliability]]
    low_records = [item[2] for item in sorted(scored, key=lambda item: item[0])[: args.max_reliability]]
    reliability_rows.extend(
        {"group": "high_reliability", **row}
        for row in make_mask_board(
            "High HF reliability examples", high_records, args.out_dir / "hf_reliability_masks_high.jpg", args.mask_ratio
        )
    )
    reliability_rows.extend(
        {"group": "low_reliability", **row}
        for row in make_mask_board(
            "Low HF reliability examples", low_records, args.out_dir / "hf_reliability_masks_low.jpg", args.mask_ratio
        )
    )
    make_contact(
        [args.out_dir / "hf_reliability_masks_high.jpg", args.out_dir / "hf_reliability_masks_low.jpg"],
        args.out_dir / "hf_reliability_masks_contact.jpg",
        columns=1,
    )
    write_tsv(args.out_dir / "selected_reliability_mask_cases.tsv", reliability_rows)

    report = {
        "split": args.split,
        "num_query": len(query),
        "num_gallery": len(gallery),
        "success_cases": len(success_pool),
        "failure_cases": len(failure_pool),
        "adafreq_failure_hf_success_cases": len(adafreq_pool),
        "outputs": {
            "hf_mask_contact": str(args.out_dir / "hf_reliability_masks_contact.jpg"),
            "topk_hf_contact": str(args.out_dir / "topk_hf_reliability_contact.jpg"),
            "adafreq_failure_contact": str(args.out_dir / "topk_adafreq_failure_contact.jpg"),
        },
    }
    (args.out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

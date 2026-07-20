from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc CCR color-map score fusion for self-removal ReID."
    )
    parser.add_argument("--framework", choices=("rottrans", "transreid", "adafreq"), default="rottrans")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--kernel", type=int, default=33)
    parser.add_argument("--inner-erode", type=int, default=8)
    parser.add_argument("--edge-radius", type=int, default=8)
    parser.add_argument("--top-percentile", type=float, default=90.0)
    parser.add_argument("--min-component-area", type=float, default=0.00025)
    parser.add_argument("--max-component-area", type=float, default=0.12)
    parser.add_argument("--min-active-area", type=float, default=0.0005)
    parser.add_argument("--max-active-area", type=float, default=0.12)
    parser.add_argument("--dark-weight", type=float, default=0.20)
    parser.add_argument("--light-weight", type=float, default=0.25)
    parser.add_argument("--ab-weight", type=float, default=0.40)
    parser.add_argument("--sat-weight", type=float, default=0.15)
    parser.add_argument("--feature-grid", type=int, default=16)
    parser.add_argument("--alphas", default="0,0.02,0.05,0.10,0.20,0.30,0.50,0.80,1.00")
    parser.add_argument("--gate-modes", default="none,pair,query")
    parser.add_argument("--save-matrices", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


# 计算逐图像留一检索指标：每张图像依次作为查询，并从候选库中排除查询自身。
# 返回 mAP、Rank-1、mINP 等汇总结果以及用于分析正确/错误匹配的逐查询记录。
def compute_self_removal_metrics(
    distmat: np.ndarray,
    pids: list[int],
    records: list[dict[str, str]] | None = None,
    max_rank: int = 50,
    topk: int = 10,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    if distmat.shape[0] != distmat.shape[1]:
        raise ValueError("self-removal expects a square distance matrix")
    ranked = np.argsort(distmat.copy(), axis=1)
    pids_array = np.asarray(pids)
    cmc_rows, aps, inps, per_query = [], [], [], []
    for query_index in range(distmat.shape[0]):
        order = ranked[query_index]
        order = order[order != query_index]
        matches = (pids_array[order] == pids_array[query_index]).astype(np.int32)
        if not np.any(matches):
            continue
        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inps.append(float(cumulative[hardest_positive] / (hardest_positive + 1.0)))
        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])
        precision_at_k = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        ap = float((precision_at_k * matches).sum() / matches.sum())
        aps.append(ap)
        if records is not None:
            top_items = []
            for rank, gallery_index in enumerate(order[:topk], start=1):
                gallery_record = records[int(gallery_index)]
                top_items.append(
                    {
                        "rank": rank,
                        "index": int(gallery_index),
                        "pid": str(gallery_record["pid"]),
                        "path": str(gallery_record["path"]),
                        "distance": float(distmat[query_index, int(gallery_index)]),
                        "match": bool(pids_array[int(gallery_index)] == pids_array[query_index]),
                    }
                )
            positive_ranks = [int(index) + 1 for index in np.where(matches == 1)[0]]
            query_record = records[query_index]
            per_query.append(
                {
                    "index": int(query_index),
                    "pid": str(query_record["pid"]),
                    "path": str(query_record["path"]),
                    "ap": ap,
                    "inp": float(cumulative[hardest_positive] / (hardest_positive + 1.0)),
                    "rank1": bool(matches[0] == 1),
                    "first_positive_rank": int(positive_ranks[0]) if positive_ranks else None,
                    "hardest_positive_rank": int(positive_ranks[-1]) if positive_ranks else None,
                    "positive_ranks": positive_ranks,
                    "topk": top_items,
                }
            )
    if not cmc_rows:
        raise RuntimeError("No valid query identity appears more than once")
    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return {
        "valid_queries": float(len(cmc_rows)),
        "mAP": float(np.mean(aps)),
        "mINP": float(np.mean(inps)),
        "rank1": float(cmc_mean[0]),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }, per_query


def records_for_split(manifest: Path, split: str) -> tuple[dict[str, object], list[dict[str, str]]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    query = eval_payload["query"]
    gallery = eval_payload["gallery"]
    query_pairs = {(str(item["pid"]), str(item["path"])) for item in query}
    gallery_pairs = {(str(item["pid"]), str(item["path"])) for item in gallery}
    if query_pairs != gallery_pairs:
        raise ValueError("self-removal expects query and gallery to contain the same pid/path pairs")
    return payload, query


def build_eval_transform(cfg) -> T.Compose:
    return T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )


@torch.no_grad()
def extract_model_features(args: argparse.Namespace, payload: dict[str, object], records: list[dict[str, str]]):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    framework_dirs = {"transreid": "TransReID", "rottrans": "RotTrans", "adafreq": "AdaFreq"}
    framework_root = args.repo_root / "third_party" / framework_dirs[args.framework]
    sys.path.insert(0, str(framework_root.resolve()))
    from config import cfg
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model

    pid_names = sorted({str(record["pid"]) for record in records})
    pid_to_label = {pid: index for index, pid in enumerate(pid_names)}
    dataset = [(record["path"], pid_to_label[str(record["pid"])], 0, 1) for record in records]

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = args.device_id
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.freeze()

    num_classes = args.num_classes if args.num_classes > 0 else int(payload["protocol"]["train_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    camera_num = 2 if bool(getattr(cfg.MODEL, "SIE_CAMERA", False)) else 1
    view_num = 2 if bool(getattr(cfg.MODEL, "SIE_VIEW", False)) else 1
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    model.load_param(str(args.weight))
    model.to(device)
    model.eval()

    loader = torch.utils.data.DataLoader(
        ImageDataset(dataset, build_eval_transform(cfg)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )
    features, pids = [], []
    for images, pid, _camid, camids, viewids, _paths in loader:
        images = images.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(images, cam_label=camids, view_label=viewids)
        feat = torch.nn.functional.normalize(feat, dim=1, p=2)
        features.append(feat.cpu())
        pids.extend(pid)
    feat_matrix = torch.cat(features, dim=0)
    distmat = (
        torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix))
        + torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix)).t()
    )
    distmat.addmm_(feat_matrix, feat_matrix.t(), beta=1, alpha=-2)
    return distmat.numpy().astype(np.float32), pids


def normalize_map(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = values.astype(np.float32)
    if mask is not None and mask.any():
        sample = values[mask]
    else:
        sample = values.reshape(-1)
    lo = float(np.percentile(sample, 1))
    hi = float(np.percentile(sample, 99))
    return np.clip((values - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def fft_high(gray: np.ndarray, filter_d: float = 45.0) -> np.ndarray:
    h, w = gray.shape
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * filter_d**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    return normalize_map(high)


# 根据数据清单记录定位并读取对应前景掩码；没有掩码时退化为整图有效区域。
# 掩码会使用最近邻插值调整到统一输入尺寸，避免类别边界被灰度插值污染。
def mask_for_record(record: dict[str, str], mask_root: Path | None, shape: tuple[int, int], image_size: int) -> np.ndarray:
    if mask_root is None:
        return np.ones((image_size, image_size), dtype=bool)
    image_path = Path(str(record["path"]))
    mask_path = mask_root / str(record["pid"]) / f"{image_path.stem}.png"
    if not mask_path.exists():
        return np.ones((image_size, image_size), dtype=bool)
    mask = np.asarray(Image.open(mask_path).convert("L"))
    mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    return mask > 10


# 对前景掩码进行轻量腐蚀，减少主体边缘、包装边界和分割毛刺对颜色统计的干扰。
def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def ccr_feature_for_record(record: dict[str, str], args: argparse.Namespace) -> tuple[np.ndarray, dict[str, float]]:
    image = Image.open(record["path"]).convert("RGB").resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    mask = mask_for_record(record, args.mask_root, rgb.shape[:2], args.image_size)
    if mask.sum() < 32:
        mask = np.ones(rgb.shape[:2], dtype=bool)
    inner = erode_mask(mask, args.inner_erode)
    edge = mask & ~erode_mask(mask, args.edge_radius)

    kernel = max(3, int(args.kernel) | 1)
    blur = cv2.blur(rgb, (kernel, kernel), borderType=cv2.BORDER_REFLECT)
    light = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    base_l = 0.299 * blur[:, :, 0] + 0.587 * blur[:, :, 1] + 0.114 * blur[:, :, 2]
    a = rgb[:, :, 0] - rgb[:, :, 1]
    b = 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]
    base_a = blur[:, :, 0] - blur[:, :, 1]
    base_b = 0.5 * (blur[:, :, 0] + blur[:, :, 1]) - blur[:, :, 2]
    max_v = rgb.max(axis=2)
    min_v = rgb.min(axis=2)
    sat = (max_v - min_v) / np.maximum(max_v, 1e-6)
    base_max = blur.max(axis=2)
    base_min = blur.min(axis=2)
    base_sat = (base_max - base_min) / np.maximum(base_max, 1e-6)

    dark = normalize_map(np.maximum(base_l - light, 0.0), inner)
    pale = normalize_map(np.maximum(light - base_l, 0.0), inner)
    ab = normalize_map(np.sqrt((a - base_a) ** 2 + (b - base_b) ** 2 + 1e-8), inner)
    sat_delta = normalize_map(np.abs(sat - base_sat), inner)
    raw = normalize_map(
        args.dark_weight * dark
        + args.light_weight * pale
        + args.ab_weight * ab
        + args.sat_weight * sat_delta,
        inner,
    )

    high = fft_high(light)
    high_values = high[inner] if inner.any() else high[mask]
    low = float(np.percentile(high_values, 85))
    high_q = float(np.percentile(high_values, 98))
    non_hf = 1.0 - np.clip((high - low) / (high_q - low + 1e-6), 0.0, 1.0)
    raw = normalize_map(raw * (0.25 + 0.75 * non_hf), inner)

    highlight = np.zeros(mask.shape, dtype=bool)
    if inner.any():
        v_thr = float(np.percentile(max_v[inner], 95))
        highlight = (max_v >= v_thr) & (sat < 0.35) & mask

    valid = inner & ~highlight
    clean = np.zeros_like(raw, dtype=np.float32)
    if valid.any():
        threshold = float(np.percentile(raw[valid], args.top_percentile))
        binary = (raw >= threshold) & valid
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
        mask_area = max(1, int(mask.sum()))
        for label in range(1, count):
            area_ratio = float(stats[label, cv2.CC_STAT_AREA] / mask_area)
            if args.min_component_area <= area_ratio <= args.max_component_area:
                clean[labels == label] = raw[labels == label]
    clean = normalize_map(clean, clean > 0) if np.any(clean > 0) else clean

    active = clean > 0
    mask_area = max(1, int(mask.sum()))
    active_area = float(active.sum() / mask_area)
    edge_ratio = float((clean[edge].sum() / (clean.sum() + 1e-8))) if clean.sum() > 0 else 1.0
    highlight_ratio = float((clean[highlight].sum() / (clean.sum() + 1e-8))) if clean.sum() > 0 else 0.0
    if args.min_active_area <= active_area <= args.max_active_area:
        gate = 1.0
    else:
        gate = 0.0
    gate *= max(0.0, 1.0 - edge_ratio)
    gate *= max(0.0, 1.0 - highlight_ratio)

    grid = cv2.resize(clean, (args.feature_grid, args.feature_grid), interpolation=cv2.INTER_AREA).reshape(-1)
    if clean.sum() > 1e-8:
        yy, xx = np.mgrid[: clean.shape[0], : clean.shape[1]]
        weight = clean / (clean.sum() + 1e-8)
        cx = float((weight * xx).sum() / max(1, clean.shape[1] - 1))
        cy = float((weight * yy).sum() / max(1, clean.shape[0] - 1))
        sx = float(np.sqrt((weight * (xx / max(1, clean.shape[1] - 1) - cx) ** 2).sum()))
        sy = float(np.sqrt((weight * (yy / max(1, clean.shape[0] - 1) - cy) ** 2).sum()))
        color_stats = [
            float((weight * light).sum()),
            float((weight * a).sum()),
            float((weight * b).sum()),
            float((weight * sat).sum()),
            cx,
            cy,
            sx,
            sy,
            active_area,
            gate,
        ]
    else:
        color_stats = [0.0] * 10
    feature = np.concatenate([grid, np.asarray(color_stats, dtype=np.float32) * 0.5]).astype(np.float32)
    norm = float(np.linalg.norm(feature))
    if norm > 1e-8:
        feature = feature / norm
    meta = {
        "active_area": active_area,
        "edge_ratio": edge_ratio,
        "highlight_ratio": highlight_ratio,
        "gate": float(gate),
        "energy": float(clean.sum() / mask_area),
    }
    return feature, meta


# 对距离矩阵逐查询行执行归一化，并排除对角线上的查询自身距离。
# 统一不同距离分量的数值尺度后，HFA-RW 距离与颜色距离才能稳定加权融合。
def row_normalize_dist(dist: np.ndarray) -> np.ndarray:
    dist = dist.astype(np.float32).copy()
    n = dist.shape[0]
    out = np.zeros_like(dist)
    for i in range(n):
        row = dist[i].copy()
        valid = np.ones(n, dtype=bool)
        valid[i] = False
        vals = row[valid]
        lo = float(vals.min())
        hi = float(vals.max())
        out[i] = (row - lo) / (hi - lo + 1e-8)
        out[i, i] = 0.0
    return out


def gate_matrix(gates: np.ndarray, mode: str) -> np.ndarray:
    mode = mode.lower()
    if mode == "none":
        return np.ones((len(gates), len(gates)), dtype=np.float32)
    if mode == "query":
        return gates[:, None].astype(np.float32)
    if mode == "pair":
        return np.sqrt(np.maximum(gates[:, None] * gates[None, :], 0.0)).astype(np.float32)
    raise ValueError(f"unknown gate mode: {mode}")


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    payload, records = records_for_split(args.manifest, args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hfa_dist, pids = extract_model_features(args, payload, records)
    hfa_norm = row_normalize_dist(hfa_dist)
    hfa_metrics, hfa_per_query = compute_self_removal_metrics(hfa_dist, pids, records=records)

    ccr_features, metas = [], []
    for record in records:
        feat, meta = ccr_feature_for_record(record, args)
        ccr_features.append(feat)
        metas.append(meta)
    ccr_matrix = np.stack(ccr_features, axis=0)
    ccr_sim = np.clip(ccr_matrix @ ccr_matrix.T, -1.0, 1.0)
    ccr_dist = (1.0 - ccr_sim).astype(np.float32)
    ccr_norm = row_normalize_dist(ccr_dist)
    ccr_metrics, _ = compute_self_removal_metrics(ccr_dist, pids, records=None)

    rows: list[dict[str, object]] = []
    rows.append(
        {
            "method": "HFA baseline",
            "gate_mode": "",
            "alpha": 0.0,
            "mAP": hfa_metrics["mAP"] * 100.0,
            "rank1": hfa_metrics["rank1"] * 100.0,
            "rank5": hfa_metrics["rank5"] * 100.0,
            "rank10": hfa_metrics["rank10"] * 100.0,
            "mINP": hfa_metrics["mINP"] * 100.0,
            "valid_queries": hfa_metrics["valid_queries"],
        }
    )
    rows.append(
        {
            "method": "CCR-only",
            "gate_mode": "",
            "alpha": "",
            "mAP": ccr_metrics["mAP"] * 100.0,
            "rank1": ccr_metrics["rank1"] * 100.0,
            "rank5": ccr_metrics["rank5"] * 100.0,
            "rank10": ccr_metrics["rank10"] * 100.0,
            "mINP": ccr_metrics["mINP"] * 100.0,
            "valid_queries": ccr_metrics["valid_queries"],
        }
    )

    alphas = [float(item) for item in args.alphas.replace(" ", ",").split(",") if item]
    gates = np.asarray([float(meta["gate"]) for meta in metas], dtype=np.float32)
    for gate_mode in [item for item in args.gate_modes.replace(" ", ",").split(",") if item]:
        gm = gate_matrix(gates, gate_mode)
        for alpha in alphas:
            fused = hfa_norm + float(alpha) * gm * ccr_norm
            metrics, _ = compute_self_removal_metrics(fused, pids, records=None)
            rows.append(
                {
                    "method": "HFA + CCR posthoc",
                    "gate_mode": gate_mode,
                    "alpha": alpha,
                    "mAP": metrics["mAP"] * 100.0,
                    "rank1": metrics["rank1"] * 100.0,
                    "rank5": metrics["rank5"] * 100.0,
                    "rank10": metrics["rank10"] * 100.0,
                    "mINP": metrics["mINP"] * 100.0,
                    "valid_queries": metrics["valid_queries"],
                }
            )

    write_tsv(args.out_dir / "ccr_posthoc_fusion_summary.tsv", rows)
    meta_rows = []
    for record, meta in zip(records, metas):
        meta_rows.append({"pid": record["pid"], "path": record["path"], **meta})
    write_tsv(args.out_dir / "ccr_map_quality_rows.tsv", meta_rows)

    best_map = max(rows, key=lambda row: float(row["mAP"]))
    best_inp = max(rows, key=lambda row: float(row["mINP"]))
    result = {
        "protocol": payload.get("protocol", {}),
        "num_images": len(records),
        "num_ids": len(set(pids)),
        "weight": str(args.weight),
        "manifest": str(args.manifest),
        "mask_root": str(args.mask_root) if args.mask_root else "",
        "hfa_metrics": hfa_metrics,
        "ccr_metrics": ccr_metrics,
        "gate_mean": float(gates.mean()) if len(gates) else 0.0,
        "gate_nonzero_ratio": float((gates > 0).mean()) if len(gates) else 0.0,
        "best_mAP": best_map,
        "best_mINP": best_inp,
    }
    (args.out_dir / "ccr_posthoc_fusion_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.save_matrices:
        np.save(args.out_dir / "hfa_dist.npy", hfa_dist)
        np.save(args.out_dir / "ccr_dist.npy", ccr_dist)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

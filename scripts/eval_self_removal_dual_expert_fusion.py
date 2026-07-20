from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-expert distance fusion for self-removal ReID manifests.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--base-framework", choices=("rottrans", "adafreq"), default="rottrans")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--base-weight", type=Path, required=True)
    parser.add_argument("--base-opt", action="append", nargs="+", default=[])
    parser.add_argument("--aux-framework", choices=("rottrans", "adafreq"), default="adafreq")
    parser.add_argument("--aux-config", type=Path, required=True)
    parser.add_argument("--aux-weight", type=Path, required=True)
    parser.add_argument("--aux-opt", action="append", nargs="+", default=[])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--alphas", default="0.0,0.3,0.5,0.7,1.0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _flatten_opts(opts: list[list[str]] | None) -> list[str]:
    if not opts:
        return []
    return [item for group in opts for item in group]


def _framework_root(repo_root: Path, framework: str) -> Path:
    if framework == "rottrans":
        return repo_root / "third_party" / "RotTrans"
    if framework == "adafreq":
        return repo_root / "third_party" / "AdaFreq"
    raise ValueError("framework must be one of rottrans or adafreq")


def _activate_framework(repo_root: Path, framework: str) -> None:
    root = _framework_root(repo_root, framework).resolve()
    third_party_roots = {
        str((repo_root / "third_party" / "RotTrans").resolve()),
        str((repo_root / "third_party" / "AdaFreq").resolve()),
    }
    sys.path[:] = [entry for entry in sys.path if entry not in third_party_roots]
    framework_modules = {"config", "datasets", "model", "utils", "processor", "solver", "loss", "layers"}
    for module_name in list(sys.modules):
        if module_name.split(".", 1)[0] in framework_modules:
            del sys.modules[module_name]
    sys.path.insert(0, str(root))


def _row_minmax(distmat: np.ndarray) -> np.ndarray:
    distmat = np.asarray(distmat, dtype=np.float32)
    row_min = distmat.min(axis=1, keepdims=True)
    row_max = distmat.max(axis=1, keepdims=True)
    return (distmat - row_min) / np.maximum(row_max - row_min, 1e-12)


def fixed_fusion(base: np.ndarray, aux: np.ndarray, alpha: float) -> np.ndarray:
    return ((1.0 - alpha) * _row_minmax(base) + alpha * _row_minmax(aux)).astype(np.float32)


def self_removal_query_margin(distmat: np.ndarray) -> np.ndarray:
    distmat = np.asarray(distmat, dtype=np.float32).copy()
    if distmat.shape[0] != distmat.shape[1]:
        raise ValueError("self-removal query margin expects a square distance matrix")
    np.fill_diagonal(distmat, np.inf)
    sorted_dist = np.sort(distmat, axis=1)
    if sorted_dist.shape[1] < 3:
        return np.zeros(sorted_dist.shape[0], dtype=np.float32)
    return (sorted_dist[:, 1] - sorted_dist[:, 0]).astype(np.float32)


def apply_query_gate(base: np.ndarray, aux: np.ndarray, alpha: float, gate_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    fused = fixed_fusion(base, aux, alpha=alpha)
    result = np.asarray(base, dtype=np.float32).copy()
    margins = self_removal_query_margin(_row_minmax(base))
    fraction = max(0.0, min(1.0, float(gate_fraction)))
    if fraction <= 0.0:
        gated = np.zeros(base.shape[0], dtype=bool)
    elif fraction >= 1.0:
        gated = np.ones(base.shape[0], dtype=bool)
    else:
        threshold = np.quantile(margins, fraction)
        gated = margins <= threshold
    result[gated] = fused[gated]
    return result, gated


def apply_topk_rerank(base: np.ndarray, aux: np.ndarray, alpha: float, topk: int) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    if base.shape[0] != base.shape[1]:
        raise ValueError("self-removal top-k rerank expects a square distance matrix")
    fused = fixed_fusion(base, aux, alpha=alpha)
    num_query = base.shape[0]
    topk = max(1, min(int(topk), max(1, num_query - 1)))
    reranked = np.empty_like(base, dtype=np.float32)

    for query_index in range(num_query):
        base_order = np.argsort(base[query_index])
        base_order = base_order[base_order != query_index]
        top_candidates = base_order[:topk]
        rest = base_order[topk:]
        top_order = top_candidates[np.argsort(fused[query_index, top_candidates])]
        final_order = np.concatenate([[query_index], top_order, rest])
        reranked[query_index, final_order] = np.arange(num_query, dtype=np.float32)
    return reranked


def records_for_split(manifest: Path, split: str) -> tuple[dict[str, object], list[dict[str, str]]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload["eval"][split]
    query = eval_payload["query"]
    gallery = eval_payload["gallery"]
    query_pairs = {(str(item["pid"]), str(item["path"])) for item in query}
    gallery_pairs = {(str(item["pid"]), str(item["path"])) for item in gallery}
    if query_pairs != gallery_pairs:
        raise ValueError("self-removal fusion expects query and gallery to contain the same pid/path pairs")
    return payload, query


def _feature_cache_path(cache_dir: Path | None, tag: str, split: str, weight: Path) -> Path | None:
    if cache_dir is None:
        return None
    safe_weight = weight.parent.name + "_" + weight.stem
    return cache_dir / f"{tag}_{split}_{safe_weight}.npz"


def extract_features(
    repo_root: Path,
    manifest: Path,
    split: str,
    config_file: Path,
    weight: Path,
    pretrain: Path,
    framework: str,
    opts: list[str],
    batch_size: int,
    device_id: str,
    cache_dir: Path | None,
    tag: str,
) -> dict[str, np.ndarray]:
    cache_path = _feature_cache_path(cache_dir, tag, split, weight)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    import torch
    import torchvision.transforms as T

    _activate_framework(repo_root, framework)
    from config import cfg as base_cfg
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model

    payload, records = records_for_split(manifest, split)
    pid_names = sorted({str(record["pid"]) for record in records})
    pid_to_label = {pid: index for index, pid in enumerate(pid_names)}
    dataset = [(record["path"], pid_to_label[str(record["pid"])], 0, 1) for record in records]

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(config_file))
    if opts:
        cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(device_id)
    cfg.MODEL.PRETRAIN_PATH = str(pretrain)
    cfg.TEST.WEIGHT = str(weight)
    cfg.freeze()

    num_classes = int(payload["protocol"]["train_ids"])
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
    loader = torch.utils.data.DataLoader(
        ImageDataset(dataset, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )

    features = []
    pids = []
    with torch.no_grad():
        for images, pid, _camid, camids, viewids, _paths in loader:
            images = images.to(device)
            camids = camids.to(device)
            viewids = viewids.to(device)
            feat = model(images, cam_label=camids, view_label=viewids)
            feat = torch.nn.functional.normalize(feat, dim=1, p=2)
            features.append(feat.cpu().numpy())
            pids.extend(np.asarray(pid))

    payload_np = {
        "features": np.concatenate(features, axis=0).astype(np.float32),
        "pids": np.asarray(pids, dtype=np.int64),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload_np)
    return payload_np


def euclidean_square(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    squared = np.sum(features * features, axis=1, keepdims=True)
    return (squared + squared.T - 2.0 * np.matmul(features, features.T)).astype(np.float32)


def compute_self_removal_metrics(distmat: np.ndarray, pids: np.ndarray, max_rank: int = 50) -> dict[str, float]:
    if distmat.shape[0] != distmat.shape[1]:
        raise ValueError("self-removal evaluation expects a square distance matrix")
    ranked = np.argsort(distmat.copy(), axis=1)
    pids = np.asarray(pids)
    cmc_rows = []
    aps = []
    inps = []

    for query_index in range(distmat.shape[0]):
        order = ranked[query_index]
        order = order[order != query_index]
        matches = (pids[order] == pids[query_index]).astype(np.int32)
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
        aps.append(float((precision_at_k * matches).sum() / matches.sum()))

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
    }


def top1_correct(distmat: np.ndarray, pids: np.ndarray) -> np.ndarray:
    ranked = np.argsort(distmat.copy(), axis=1)
    pids = np.asarray(pids)
    correct = []
    for query_index in range(distmat.shape[0]):
        order = ranked[query_index]
        order = order[order != query_index]
        correct.append(bool(len(order) and pids[order[0]] == pids[query_index]))
    return np.asarray(correct, dtype=bool)


def complementarity(base_dist: np.ndarray, aux_dist: np.ndarray, pids: np.ndarray) -> dict[str, float]:
    base_correct = top1_correct(base_dist, pids)
    aux_correct = top1_correct(aux_dist, pids)
    total = int(base_correct.size)
    counts = {
        "both_correct": int(np.logical_and(base_correct, aux_correct).sum()),
        "base_only_correct": int(np.logical_and(base_correct, ~aux_correct).sum()),
        "aux_only_correct": int(np.logical_and(~base_correct, aux_correct).sum()),
        "both_wrong": int(np.logical_and(~base_correct, ~aux_correct).sum()),
    }
    return {
        "num_queries": total,
        **counts,
        **{f"{key}_ratio": (value / total if total else 0.0) for key, value in counts.items()},
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if args.cache_dir is None:
        args.cache_dir = args.out.parent / "feature_cache"

    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
    base_payload = extract_features(
        args.repo_root,
        args.manifest,
        args.split,
        args.base_config,
        args.base_weight,
        args.pretrain,
        args.base_framework,
        _flatten_opts(args.base_opt),
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "base",
    )
    aux_payload = extract_features(
        args.repo_root,
        args.manifest,
        args.split,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        args.aux_framework,
        _flatten_opts(args.aux_opt),
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "aux",
    )

    base_dist = euclidean_square(base_payload["features"])
    aux_dist = euclidean_square(aux_payload["features"])
    pids = base_payload["pids"]
    rows = []
    for alpha in alphas:
        if abs(alpha) < 1e-12:
            dist = base_dist
            strategy = "base_alpha0.0"
        elif abs(alpha - 1.0) < 1e-12:
            dist = aux_dist
            strategy = "aux_alpha1.0"
        else:
            dist = fixed_fusion(base_dist, aux_dist, alpha)
            strategy = f"fixed_a{alpha:.1f}"
        rows.append(
            {
                "strategy": strategy,
                "alpha": alpha,
                "split": args.split,
                **compute_self_removal_metrics(dist, pids),
            }
        )
    for fraction in (0.2, 0.4, 0.6):
        for alpha in (0.5, 1.0):
            gated_dist, gated = apply_query_gate(base_dist, aux_dist, alpha=alpha, gate_fraction=fraction)
            rows.append(
                {
                    "strategy": f"gate_f{fraction:.1f}_a{alpha:.1f}",
                    "kind": "query_gate",
                    "alpha": alpha,
                    "gate_fraction": fraction,
                    "gated_queries": int(gated.sum()),
                    "split": args.split,
                    **compute_self_removal_metrics(gated_dist, pids),
                }
            )
    for topk in (50, 100):
        for alpha in (0.5, 1.0):
            rows.append(
                {
                    "strategy": f"top{topk}_a{alpha:.1f}",
                    "kind": "topk_rerank",
                    "alpha": alpha,
                    "topk": topk,
                    "split": args.split,
                    **compute_self_removal_metrics(apply_topk_rerank(base_dist, aux_dist, alpha=alpha, topk=topk), pids),
                }
            )

    payload = {
        "config": {
            "manifest": str(args.manifest),
            "split": args.split,
            "base_framework": args.base_framework,
            "base_config": str(args.base_config),
            "base_weight": str(args.base_weight),
            "base_opts": _flatten_opts(args.base_opt),
            "aux_framework": args.aux_framework,
            "aux_config": str(args.aux_config),
            "aux_weight": str(args.aux_weight),
            "aux_opts": _flatten_opts(args.aux_opt),
            "alphas": alphas,
        },
        "rows": rows,
        "complementarity": complementarity(base_dist, aux_dist, pids),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("strategy\tsplit\tmAP\tRank-1\tmINP")
    for row in rows:
        print(f"{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
    print("complementarity", json.dumps(payload["complementarity"], ensure_ascii=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

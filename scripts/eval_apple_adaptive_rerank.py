from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive inference reranking for Apple normal/hard/mixed splits.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--base-framework", choices=("rottrans", "adafreq"), default="rottrans")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--base-weight", type=Path, required=True)
    parser.add_argument(
        "--base-opt",
        action="append",
        nargs="+",
        default=[],
        help="Config override tokens for the base model. Repeat the flag for multiple groups.",
    )
    parser.add_argument("--aux-framework", choices=("rottrans", "adafreq"), default="rottrans")
    parser.add_argument("--aux-config", type=Path, required=True)
    parser.add_argument("--aux-weight", type=Path, required=True)
    parser.add_argument(
        "--aux-opt",
        action="append",
        nargs="+",
        default=[],
        help="Config override tokens for the auxiliary model. Repeat the flag for multiple groups.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--cache-dir", type=Path, default=None)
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


def _activate_framework(repo_root: Path, framework: str) -> Path:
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
    return root


def _row_minmax(distmat: np.ndarray) -> np.ndarray:
    distmat = np.asarray(distmat, dtype=np.float32)
    row_min = distmat.min(axis=1, keepdims=True)
    row_max = distmat.max(axis=1, keepdims=True)
    return (distmat - row_min) / np.maximum(row_max - row_min, 1e-12)


def _maybe_normalize(base: np.ndarray, aux: np.ndarray, normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    if not normalize:
        return base.astype(np.float32), aux.astype(np.float32)
    return _row_minmax(base), _row_minmax(aux)


def apply_fixed_fusion(base: np.ndarray, aux: np.ndarray, alpha: float, normalize: bool = True) -> np.ndarray:
    base_n, aux_n = _maybe_normalize(base, aux, normalize)
    alpha = float(alpha)
    return ((1.0 - alpha) * base_n + alpha * aux_n).astype(np.float32)


def query_margin(distmat: np.ndarray) -> np.ndarray:
    sorted_dist = np.sort(np.asarray(distmat, dtype=np.float32), axis=1)
    if sorted_dist.shape[1] < 2:
        return np.zeros(sorted_dist.shape[0], dtype=np.float32)
    return (sorted_dist[:, 1] - sorted_dist[:, 0]).astype(np.float32)


def apply_query_gate(
    base: np.ndarray,
    aux: np.ndarray,
    alpha: float,
    gate_fraction: float,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    fused = apply_fixed_fusion(base, aux, alpha=alpha, normalize=normalize)
    result = np.asarray(base, dtype=np.float32).copy()
    margins = query_margin(_row_minmax(base) if normalize else base)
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


def apply_topk_rerank(base: np.ndarray, aux: np.ndarray, alpha: float, topk: int, normalize: bool = True) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    fused = apply_fixed_fusion(base, aux, alpha=alpha, normalize=normalize)
    num_query, num_gallery = base.shape
    topk = max(1, min(int(topk), num_gallery))
    reranked = np.empty_like(base, dtype=np.float32)

    for query_index in range(num_query):
        base_order = np.argsort(base[query_index])
        top_candidates = base_order[:topk]
        rest = base_order[topk:]
        top_order = top_candidates[np.argsort(fused[query_index, top_candidates])]
        final_order = np.concatenate([top_order, rest])
        reranked[query_index, final_order] = np.arange(num_gallery, dtype=np.float32)

    return reranked


def compute_metrics(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_camids: np.ndarray,
    g_camids: np.ndarray,
    max_rank: int = 50,
) -> dict[str, float]:
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    cmc_rows = []
    aps = []
    inps = []

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)
        matches = (g_pids[order] == q_pid).astype(np.int32)[keep]
        if not np.any(matches):
            continue

        cmc = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inps.append(float(cmc[hardest_positive] / (hardest_positive + 1.0)))

        cmc[cmc > 1] = 1
        cmc_rows.append(cmc[:max_rank])

        precision = matches.cumsum() / (np.arange(1, len(matches) + 1) * 1.0)
        aps.append(float((precision * matches).sum() / matches.sum()))

    if not cmc_rows:
        raise RuntimeError("No valid query identity appears in gallery")

    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return {
        "num_query": int(num_q),
        "num_gallery": int(num_g),
        "mAP": float(np.mean(aps)),
        "mINP": float(np.mean(inps)),
        "rank1": float(cmc_mean[0]),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }


def _feature_cache_path(cache_dir: Path | None, tag: str, split: str, weight: Path) -> Path | None:
    if cache_dir is None:
        return None
    safe_weight = weight.parent.name + "_" + weight.stem
    return cache_dir / f"{tag}_{split}_{safe_weight}.npz"


def _load_cfg(config_file: Path, pretrain: Path, device_id: str, opts: list[str] | None = None):
    from config import cfg as base_cfg

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(config_file))
    if opts:
        cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(device_id)
    cfg.MODEL.PRETRAIN_PATH = str(pretrain)
    cfg.freeze()
    return cfg


def _feature_norm_enabled(value) -> bool:
    return str(value).lower() not in ("no", "false", "0", "none")


def extract_split_features(
    repo_root: Path,
    manifest: Path,
    config_file: Path,
    weight: Path,
    pretrain: Path,
    split: str,
    batch_size: int,
    device_id: str,
    cache_dir: Path | None,
    tag: str,
    framework: str = "rottrans",
    opts: list[str] | None = None,
) -> dict[str, np.ndarray]:
    cache_path = _feature_cache_path(cache_dir, tag, split, weight)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    import torch
    import torchvision.transforms as T

    _activate_framework(repo_root, framework)

    from datasets.apple_manifest_reid import AppleManifestReID
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model

    cfg = _load_cfg(config_file, pretrain, device_id, opts)
    dataset = AppleManifestReID(root="", split_file=str(manifest.resolve()), eval_split=split)
    model = make_model(
        cfg,
        num_class=dataset.num_train_pids,
        camera_num=dataset.num_train_cams,
        view_num=dataset.num_train_vids,
    )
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
    val_set = ImageDataset(dataset.query + dataset.gallery, transform)
    loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_collate_fn,
    )

    features = []
    pids = []
    camids = []
    with torch.no_grad():
        for images, pid, camid, camids_tensor, viewids, _paths in loader:
            images = images.to(device)
            camids_tensor = camids_tensor.to(device)
            viewids = viewids.to(device)
            feat = model(images, cam_label=camids_tensor, view_label=viewids)
            if _feature_norm_enabled(cfg.TEST.FEAT_NORM):
                feat = torch.nn.functional.normalize(feat, dim=1, p=2)
            features.append(feat.cpu().numpy())
            pids.extend(np.asarray(pid))
            camids.extend(np.asarray(camid))

    feat = np.concatenate(features, axis=0).astype(np.float32)
    payload = {
        "features": feat,
        "pids": np.asarray(pids, dtype=np.int64),
        "camids": np.asarray(camids, dtype=np.int64),
        "num_query": np.asarray([len(dataset.query)], dtype=np.int64),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload)
    return payload


def euclidean_distance(qf: np.ndarray, gf: np.ndarray) -> np.ndarray:
    q_norm = np.sum(qf * qf, axis=1, keepdims=True)
    g_norm = np.sum(gf * gf, axis=1, keepdims=True).T
    return (q_norm + g_norm - 2.0 * np.matmul(qf, gf.T)).astype(np.float32)


def split_distance(payload: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_query = int(payload["num_query"][0])
    features = payload["features"]
    qf = features[:num_query]
    gf = features[num_query:]
    pids = payload["pids"]
    camids = payload["camids"]
    return euclidean_distance(qf, gf), pids[:num_query], pids[num_query:], camids[:num_query], camids[num_query:]


def evaluate_strategy(
    name: str,
    split: str,
    distmat: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    q_pids, g_pids, q_camids, g_camids = labels
    row = {
        "strategy": name,
        "split": split,
        **compute_metrics(distmat, q_pids, g_pids, q_camids, g_camids),
    }
    if extra:
        row.update(extra)
    return row


def run_split(args: argparse.Namespace, split: str) -> list[dict[str, object]]:
    base_payload = extract_split_features(
        args.repo_root,
        args.manifest,
        args.base_config,
        args.base_weight,
        args.pretrain,
        split,
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "base",
        framework=args.base_framework,
        opts=_flatten_opts(args.base_opt),
    )
    aux_payload = extract_split_features(
        args.repo_root,
        args.manifest,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        split,
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "aux",
        framework=args.aux_framework,
        opts=_flatten_opts(args.aux_opt),
    )
    base_dist, q_pids, g_pids, q_camids, g_camids = split_distance(base_payload)
    aux_dist, *_ = split_distance(aux_payload)
    labels = (q_pids, g_pids, q_camids, g_camids)

    rows = [
        evaluate_strategy("base", split, base_dist, labels, {"kind": "baseline"}),
        evaluate_strategy("aux", split, aux_dist, labels, {"kind": "dual_reliability"}),
    ]
    for alpha in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        rows.append(
            evaluate_strategy(
                f"fixed_a{alpha:.1f}",
                split,
                apply_fixed_fusion(base_dist, aux_dist, alpha=alpha),
                labels,
                {"kind": "fixed_fusion", "alpha": alpha},
            )
        )
    for fraction in (0.2, 0.4, 0.6):
        for alpha in (0.5, 1.0):
            gated_dist, gated = apply_query_gate(base_dist, aux_dist, alpha=alpha, gate_fraction=fraction)
            rows.append(
                evaluate_strategy(
                    f"gate_f{fraction:.1f}_a{alpha:.1f}",
                    split,
                    gated_dist,
                    labels,
                    {
                        "kind": "query_gate",
                        "alpha": alpha,
                        "gate_fraction": fraction,
                        "gated_queries": int(gated.sum()),
                    },
                )
            )
    for topk in (50, 100):
        for alpha in (0.5, 1.0):
            rows.append(
                evaluate_strategy(
                    f"top{topk}_a{alpha:.1f}",
                    split,
                    apply_topk_rerank(base_dist, aux_dist, alpha=alpha, topk=topk),
                    labels,
                    {"kind": "topk_rerank", "alpha": alpha, "topk": topk},
                )
            )
    return rows


def add_best_and_macro(rows: list[dict[str, object]]) -> dict[str, object]:
    best_by_split = []
    for split in ("normal", "hard", "mixed"):
        candidates = [row for row in rows if row["split"] == split]
        if candidates:
            best_by_split.append(max(candidates, key=lambda row: (row["mAP"], row["mINP"], row["rank1"])))

    macro_rows = []
    strategies = sorted({row["strategy"] for row in rows})
    for strategy in strategies:
        normal = next((row for row in rows if row["strategy"] == strategy and row["split"] == "normal"), None)
        hard = next((row for row in rows if row["strategy"] == strategy and row["split"] == "hard"), None)
        if normal and hard:
            macro_rows.append(
                {
                    "strategy": strategy,
                    "split": "normal_hard_macro",
                    "mAP": (normal["mAP"] + hard["mAP"]) / 2.0,
                    "rank1": (normal["rank1"] + hard["rank1"]) / 2.0,
                    "mINP": (normal["mINP"] + hard["mINP"]) / 2.0,
                }
            )
    best_macro = max(macro_rows, key=lambda row: (row["mAP"], row["mINP"], row["rank1"])) if macro_rows else None
    return {"best_by_split": best_by_split, "macro_rows": macro_rows, "best_macro": best_macro}


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if args.cache_dir is None:
        args.cache_dir = args.out.parent / "feature_cache"

    rows: list[dict[str, object]] = []
    for split in ("normal", "hard", "mixed"):
        rows.extend(run_split(args, split))
        print(f"finished split={split}")

    summary = add_best_and_macro(rows)
    payload = {
        "config": {
            "manifest": str(args.manifest),
            "pretrain": str(args.pretrain),
            "base_config": str(args.base_config),
            "base_weight": str(args.base_weight),
            "base_framework": args.base_framework,
            "base_opts": _flatten_opts(args.base_opt),
            "aux_config": str(args.aux_config),
            "aux_weight": str(args.aux_weight),
            "aux_framework": args.aux_framework,
            "aux_opts": _flatten_opts(args.aux_opt),
            "batch_size": args.batch_size,
            "device_id": args.device_id,
        },
        "rows": rows,
        **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("strategy\tsplit\tmAP\tRank-1\tmINP")
    for row in summary["best_by_split"]:
        print(f"{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
    if summary["best_macro"]:
        row = summary["best_macro"]
        print(f"{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

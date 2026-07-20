from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_self_removal_dual_expert_fusion import (
    _activate_framework,
    _flatten_opts,
    _row_minmax,
    complementarity,
    compute_self_removal_metrics,
    euclidean_square,
    extract_features,
    fixed_fusion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learnable query-level dual-expert fusion for self-removal ReID.")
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
    parser.add_argument("--test-cache-dir", type=Path, default=None)
    parser.add_argument("--meta-cache-dir", type=Path, default=None)
    parser.add_argument("--alphas", default="0.0,0.3,0.5,0.7,1.0")
    parser.add_argument("--meta-max-per-id", type=int, default=8)
    parser.add_argument("--meta-seed", type=int, default=3407)
    parser.add_argument("--alpha-min", type=float, default=0.2)
    parser.add_argument("--alpha-max", type=float, default=0.8)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _feature_cache_path(cache_dir: Path | None, tag: str, split_tag: str, weight: Path) -> Path | None:
    if cache_dir is None:
        return None
    safe_weight = weight.parent.name + "_" + weight.stem
    return cache_dir / f"{tag}_{split_tag}_{safe_weight}.npz"


def load_manifest(manifest: Path) -> dict[str, object]:
    return json.loads(manifest.read_text(encoding="utf-8"))


def select_meta_records(payload: dict[str, object], max_per_id: int, seed: int) -> list[dict[str, str]]:
    train_records = list(payload.get("train", []))
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in train_records:
        grouped[str(record["pid"])].append(record)

    rng = np.random.default_rng(seed)
    selected: list[dict[str, str]] = []
    for pid in sorted(grouped):
        records = sorted(grouped[pid], key=lambda item: str(item["path"]))
        if len(records) < 2:
            continue
        if max_per_id > 0 and len(records) > max_per_id:
            indexes = np.sort(rng.choice(len(records), size=max_per_id, replace=False))
            records = [records[int(index)] for index in indexes]
        selected.extend(records)
    return selected


def extract_record_features(
    repo_root: Path,
    payload: dict[str, object],
    records: list[dict[str, str]],
    config_file: Path,
    weight: Path,
    pretrain: Path,
    framework: str,
    opts: list[str],
    batch_size: int,
    device_id: str,
    cache_dir: Path | None,
    tag: str,
    split_tag: str,
) -> dict[str, np.ndarray]:
    cache_path = _feature_cache_path(cache_dir, tag, split_tag, weight)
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


def _masked_dist(distmat: np.ndarray) -> np.ndarray:
    dist = _row_minmax(distmat).astype(np.float32)
    if dist.shape[0] == dist.shape[1]:
        np.fill_diagonal(dist, np.inf)
    return dist


def build_query_features(base_dist: np.ndarray, aux_dist: np.ndarray, topk: int = 10) -> np.ndarray:
    base = _masked_dist(base_dist)
    aux = _masked_dist(aux_dist)
    if base.shape != aux.shape or base.shape[0] != base.shape[1]:
        raise ValueError("learnable query alpha expects square self-removal distance matrices")

    n = base.shape[0]
    k = max(1, min(topk, n - 1))
    feats = np.zeros((n, 8), dtype=np.float32)
    for index in range(n):
        base_order = np.argsort(base[index])[:k]
        aux_order = np.argsort(aux[index])[:k]
        base_vals = base[index, base_order]
        aux_vals = aux[index, aux_order]

        base_margin = float(base_vals[1] - base_vals[0]) if len(base_vals) > 1 else 0.0
        aux_margin = float(aux_vals[1] - aux_vals[0]) if len(aux_vals) > 1 else 0.0
        top1_same = 1.0 if int(base_order[0]) == int(aux_order[0]) else 0.0
        overlap = len(set(map(int, base_order)).intersection(map(int, aux_order))) / float(k)

        feats[index] = np.asarray(
            [
                base_margin,
                aux_margin,
                float(base_vals[0]),
                float(aux_vals[0]),
                float(np.std(base_vals)),
                float(np.std(aux_vals)),
                top1_same,
                overlap,
            ],
            dtype=np.float32,
        )
    return feats


def _masked_logsumexp(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    masked_logits = np.where(mask, logits, -np.inf)
    row_max = np.max(masked_logits, axis=1)
    valid = np.isfinite(row_max)
    safe_max = np.where(valid, row_max, 0.0).astype(np.float32)
    exp_values = np.exp(masked_logits - safe_max[:, None]).astype(np.float32) * mask.astype(np.float32)
    sum_exp = exp_values.sum(axis=1)
    logsum = safe_max + np.log(np.maximum(sum_exp, 1e-30))
    probs = exp_values / np.maximum(sum_exp[:, None], 1e-30)
    probs[~valid] = 0.0
    return logsum.astype(np.float32), probs.astype(np.float32)


def listwise_loss_and_alpha_grad(
    base_norm: np.ndarray,
    aux_norm: np.ndarray,
    pids: np.ndarray,
    alpha: np.ndarray,
    tau: float,
) -> tuple[float, np.ndarray]:
    delta = (aux_norm - base_norm).astype(np.float32)
    dist = (base_norm + alpha[:, None].astype(np.float32) * delta).astype(np.float32)
    n = dist.shape[0]
    eye = np.eye(n, dtype=bool)
    all_mask = ~eye
    pids = np.asarray(pids)
    pos_mask = (pids[:, None] == pids[None, :]) & all_mask
    valid = pos_mask.any(axis=1)
    valid_count = max(1, int(valid.sum()))

    logits = (-dist / max(tau, 1e-6)).astype(np.float32)
    all_lse, all_probs = _masked_logsumexp(logits, all_mask)
    pos_lse, pos_probs = _masked_logsumexp(logits, pos_mask)

    loss_rows = -pos_lse[valid] + all_lse[valid]
    loss = float(loss_rows.mean()) if len(loss_rows) else 0.0
    grad_alpha = ((pos_probs * delta).sum(axis=1) - (all_probs * delta).sum(axis=1)) / max(tau, 1e-6)
    grad_alpha = grad_alpha.astype(np.float32)
    grad_alpha[~valid] = 0.0
    grad_alpha /= float(valid_count)
    return loss, grad_alpha


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def _standardize_train_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    return ((features - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def _standardize_apply(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def _bounded_alpha(raw: np.ndarray, alpha_min: float, alpha_max: float) -> tuple[np.ndarray, np.ndarray]:
    sig = _sigmoid(raw).astype(np.float32)
    alpha = alpha_min + (alpha_max - alpha_min) * sig
    return alpha.astype(np.float32), sig


def fit_query_alpha(
    features: np.ndarray,
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    pids: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    tau: float,
    steps: int,
    lr: float,
    l2: float,
) -> dict[str, object]:
    x_train, mean, std = _standardize_train_features(features)
    base_norm = _row_minmax(base_dist).astype(np.float32)
    aux_norm = _row_minmax(aux_dist).astype(np.float32)
    dim = x_train.shape[1]
    w = np.zeros(dim, dtype=np.float32)
    b = np.asarray(0.0, dtype=np.float32)
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = np.asarray(0.0, dtype=np.float32)
    vb = np.asarray(0.0, dtype=np.float32)
    best = {"loss": float("inf"), "w": w.copy(), "b": float(b)}

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for step in range(1, max(1, steps) + 1):
        raw = x_train @ w + float(b)
        alpha, sig = _bounded_alpha(raw, alpha_min, alpha_max)
        loss, grad_alpha = listwise_loss_and_alpha_grad(base_norm, aux_norm, pids, alpha, tau)
        loss_reg = loss + float(l2 * np.sum(w * w))
        grad_raw = grad_alpha * (alpha_max - alpha_min) * sig * (1.0 - sig)
        grad_w = (x_train.T @ grad_raw).astype(np.float32) + (2.0 * l2 * w).astype(np.float32)
        grad_b = np.asarray(grad_raw.sum(), dtype=np.float32)

        mw = beta1 * mw + (1.0 - beta1) * grad_w
        vw = beta2 * vw + (1.0 - beta2) * (grad_w * grad_w)
        mb = beta1 * mb + (1.0 - beta1) * grad_b
        vb = beta2 * vb + (1.0 - beta2) * (grad_b * grad_b)
        mw_hat = mw / (1.0 - beta1**step)
        vw_hat = vw / (1.0 - beta2**step)
        mb_hat = mb / (1.0 - beta1**step)
        vb_hat = vb / (1.0 - beta2**step)
        w = (w - lr * mw_hat / (np.sqrt(vw_hat) + eps)).astype(np.float32)
        b = np.asarray(float(b) - lr * float(mb_hat / (np.sqrt(vb_hat) + eps)), dtype=np.float32)

        if loss_reg < best["loss"]:
            best = {"loss": float(loss_reg), "w": w.copy(), "b": float(b)}

    return {
        "w": best["w"],
        "b": best["b"],
        "feature_mean": mean,
        "feature_std": std,
        "meta_loss": best["loss"],
    }


def fit_global_alpha(
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    pids: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    tau: float,
    steps: int,
    lr: float,
) -> dict[str, float]:
    base_norm = _row_minmax(base_dist).astype(np.float32)
    aux_norm = _row_minmax(aux_dist).astype(np.float32)
    raw = np.asarray(0.0, dtype=np.float32)
    m = np.asarray(0.0, dtype=np.float32)
    v = np.asarray(0.0, dtype=np.float32)
    best = {"loss": float("inf"), "raw": float(raw), "alpha": 0.5}
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for step in range(1, max(1, steps) + 1):
        alpha_scalar, sig = _bounded_alpha(np.asarray([float(raw)], dtype=np.float32), alpha_min, alpha_max)
        alpha = np.full(base_norm.shape[0], float(alpha_scalar[0]), dtype=np.float32)
        loss, grad_alpha = listwise_loss_and_alpha_grad(base_norm, aux_norm, pids, alpha, tau)
        grad_raw = grad_alpha.sum() * (alpha_max - alpha_min) * float(sig[0]) * (1.0 - float(sig[0]))
        m = beta1 * m + (1.0 - beta1) * grad_raw
        v = beta2 * v + (1.0 - beta2) * (grad_raw * grad_raw)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        raw = np.asarray(float(raw) - lr * float(m_hat / (np.sqrt(v_hat) + eps)), dtype=np.float32)
        if loss < best["loss"]:
            best = {"loss": float(loss), "raw": float(raw), "alpha": float(alpha_scalar[0])}
    return best


def predict_query_alpha(features: np.ndarray, model: dict[str, object], alpha_min: float, alpha_max: float) -> np.ndarray:
    x = _standardize_apply(features, model["feature_mean"], model["feature_std"])
    raw = x @ model["w"] + float(model["b"])
    alpha, _sig = _bounded_alpha(raw, alpha_min, alpha_max)
    return alpha.astype(np.float32)


def adaptive_fusion(base_dist: np.ndarray, aux_dist: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    base = _row_minmax(base_dist).astype(np.float32)
    aux = _row_minmax(aux_dist).astype(np.float32)
    return ((1.0 - alpha[:, None]) * base + alpha[:, None] * aux).astype(np.float32)


def summarize_alpha(alpha: np.ndarray) -> dict[str, float]:
    alpha = np.asarray(alpha, dtype=np.float32)
    return {
        "alpha_mean": float(alpha.mean()),
        "alpha_std": float(alpha.std()),
        "alpha_min": float(alpha.min()),
        "alpha_q25": float(np.quantile(alpha, 0.25)),
        "alpha_median": float(np.quantile(alpha, 0.5)),
        "alpha_q75": float(np.quantile(alpha, 0.75)),
        "alpha_max": float(alpha.max()),
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    payload = load_manifest(args.manifest)
    meta_records = select_meta_records(payload, args.meta_max_per_id, args.meta_seed)
    if not meta_records:
        raise RuntimeError("No train records available for meta gate learning")

    base_opts = _flatten_opts(args.base_opt)
    aux_opts = _flatten_opts(args.aux_opt)
    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]

    test_base = extract_features(
        args.repo_root,
        args.manifest,
        args.split,
        args.base_config,
        args.base_weight,
        args.pretrain,
        args.base_framework,
        base_opts,
        args.batch_size,
        args.device_id,
        args.test_cache_dir,
        "base",
    )
    test_aux = extract_features(
        args.repo_root,
        args.manifest,
        args.split,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        args.aux_framework,
        aux_opts,
        args.batch_size,
        args.device_id,
        args.test_cache_dir,
        "aux",
    )
    meta_base = extract_record_features(
        args.repo_root,
        payload,
        meta_records,
        args.base_config,
        args.base_weight,
        args.pretrain,
        args.base_framework,
        base_opts,
        args.batch_size,
        args.device_id,
        args.meta_cache_dir,
        "meta_base",
        f"train_m{args.meta_max_per_id}_s{args.meta_seed}",
    )
    meta_aux = extract_record_features(
        args.repo_root,
        payload,
        meta_records,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        args.aux_framework,
        aux_opts,
        args.batch_size,
        args.device_id,
        args.meta_cache_dir,
        "meta_aux",
        f"train_m{args.meta_max_per_id}_s{args.meta_seed}",
    )

    test_base_dist = euclidean_square(test_base["features"])
    test_aux_dist = euclidean_square(test_aux["features"])
    meta_base_dist = euclidean_square(meta_base["features"])
    meta_aux_dist = euclidean_square(meta_aux["features"])

    meta_features = build_query_features(meta_base_dist, meta_aux_dist)
    test_features = build_query_features(test_base_dist, test_aux_dist)
    global_model = fit_global_alpha(
        meta_base_dist,
        meta_aux_dist,
        meta_base["pids"],
        args.alpha_min,
        args.alpha_max,
        args.tau,
        args.steps,
        args.lr,
    )
    query_model = fit_query_alpha(
        meta_features,
        meta_base_dist,
        meta_aux_dist,
        meta_base["pids"],
        args.alpha_min,
        args.alpha_max,
        args.tau,
        args.steps,
        args.lr,
        args.l2,
    )

    rows = []
    test_pids = test_base["pids"]
    for alpha_value in alphas:
        if abs(alpha_value) < 1e-12:
            dist = test_base_dist
            strategy = "base_alpha0.0"
        elif abs(alpha_value - 1.0) < 1e-12:
            dist = test_aux_dist
            strategy = "aux_alpha1.0"
        else:
            dist = fixed_fusion(test_base_dist, test_aux_dist, alpha_value)
            strategy = f"fixed_a{alpha_value:.1f}"
        rows.append(
            {
                "strategy": strategy,
                "kind": "fixed_alpha",
                "alpha": alpha_value,
                "split": args.split,
                **compute_self_removal_metrics(dist, test_pids),
            }
        )

    global_alpha = np.full(test_base_dist.shape[0], float(global_model["alpha"]), dtype=np.float32)
    rows.append(
        {
            "strategy": "learnable_global_alpha",
            "kind": "learnable_global",
            "alpha": float(global_model["alpha"]),
            "meta_loss": float(global_model["loss"]),
            "split": args.split,
            **summarize_alpha(global_alpha),
            **compute_self_removal_metrics(adaptive_fusion(test_base_dist, test_aux_dist, global_alpha), test_pids),
        }
    )

    query_alpha = predict_query_alpha(test_features, query_model, args.alpha_min, args.alpha_max)
    rows.append(
        {
            "strategy": "learnable_query_alpha",
            "kind": "learnable_query",
            "alpha": "query",
            "meta_loss": float(query_model["meta_loss"]),
            "split": args.split,
            **summarize_alpha(query_alpha),
            **compute_self_removal_metrics(adaptive_fusion(test_base_dist, test_aux_dist, query_alpha), test_pids),
        }
    )

    output = {
        "config": {
            "manifest": str(args.manifest),
            "split": args.split,
            "meta_records": len(meta_records),
            "meta_max_per_id": args.meta_max_per_id,
            "meta_seed": args.meta_seed,
            "alpha_min": args.alpha_min,
            "alpha_max": args.alpha_max,
            "tau": args.tau,
            "steps": args.steps,
            "lr": args.lr,
            "l2": args.l2,
            "base_weight": str(args.base_weight),
            "aux_weight": str(args.aux_weight),
        },
        "rows": rows,
        "global_model": global_model,
        "query_model": {
            "w": np.asarray(query_model["w"]).tolist(),
            "b": float(query_model["b"]),
            "feature_mean": np.asarray(query_model["feature_mean"]).reshape(-1).tolist(),
            "feature_std": np.asarray(query_model["feature_std"]).reshape(-1).tolist(),
            "meta_loss": float(query_model["meta_loss"]),
        },
        "complementarity": complementarity(test_base_dist, test_aux_dist, test_pids),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("strategy\tsplit\tmAP\tRank-1\tmINP\talpha_mean\talpha_std")
    for row in rows:
        print(
            f"{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t"
            f"{row['mINP']*100:.2f}\t{row.get('alpha_mean', row.get('alpha', ''))}\t{row.get('alpha_std', '')}"
        )
    print("config", json.dumps(output["config"], ensure_ascii=False))
    print("complementarity", json.dumps(output["complementarity"], ensure_ascii=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

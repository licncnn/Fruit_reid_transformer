from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_apple_adaptive_rerank import (
    _activate_framework,
    _feature_cache_path,
    _feature_norm_enabled,
    _flatten_opts,
    _load_cfg,
    _row_minmax,
    apply_fixed_fusion,
    apply_query_gate,
    apply_topk_rerank,
    compute_metrics,
    euclidean_distance,
    extract_split_features,
    split_distance,
)
from scripts.eval_self_removal_learnable_dual_expert import (
    predict_query_alpha,
    summarize_alpha,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learnable dual-expert fusion for Apple normal/hard/mixed splits.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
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
    parser.add_argument("--meta-cache-dir", type=Path, default=None)
    parser.add_argument("--meta-max-per-id", type=int, default=4)
    parser.add_argument("--meta-seed", type=int, default=3407)
    parser.add_argument("--alpha-min", type=float, default=0.2)
    parser.add_argument("--alpha-max", type=float, default=0.8)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_manifest(manifest: Path) -> dict[str, object]:
    return json.loads(manifest.read_text(encoding="utf-8"))


def select_meta_records(payload: dict[str, object], max_per_id: int, seed: int) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in payload.get("train", []):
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


def split_meta_query_gallery(records: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        grouped[str(record["pid"])].append(record)
    query: list[dict[str, str]] = []
    gallery: list[dict[str, str]] = []
    for pid in sorted(grouped):
        items = sorted(grouped[pid], key=lambda item: str(item["path"]))
        if len(items) < 2:
            continue
        gallery.append(items[0])
        query.extend(items[1:])
    return query, gallery


def extract_records_features(
    repo_root: Path,
    manifest_payload: dict[str, object],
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
) -> dict[str, np.ndarray]:
    cache_path = _feature_cache_path(cache_dir, tag, "meta", weight)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    import torch
    import torchvision.transforms as T

    _activate_framework(repo_root, framework)
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from model import make_model

    cfg = _load_cfg(config_file, pretrain, device_id, opts)
    train_records = manifest_payload.get("train", [])
    train_pids = sorted({str(record["pid"]) for record in train_records})
    pid_to_label = {pid: index for index, pid in enumerate(train_pids)}
    dataset = [(record["path"], pid_to_label[str(record["pid"])], 0, 1) for record in records]

    model = make_model(cfg, num_class=len(train_pids), camera_num=2, view_num=1)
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

    payload = {
        "features": np.concatenate(features, axis=0).astype(np.float32),
        "pids": np.asarray(pids, dtype=np.int64),
        "camids": np.asarray(camids, dtype=np.int64),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload)
    return payload


def build_meta_distances(
    repo_root: Path,
    manifest_payload: dict[str, object],
    query_records: list[dict[str, str]],
    gallery_records: list[dict[str, str]],
    config_file: Path,
    weight: Path,
    pretrain: Path,
    framework: str,
    opts: list[str],
    batch_size: int,
    device_id: str,
    cache_dir: Path | None,
    tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_payload = extract_records_features(
        repo_root,
        manifest_payload,
        query_records,
        config_file,
        weight,
        pretrain,
        framework,
        opts,
        batch_size,
        device_id,
        cache_dir,
        f"{tag}_query",
    )
    g_payload = extract_records_features(
        repo_root,
        manifest_payload,
        gallery_records,
        config_file,
        weight,
        pretrain,
        framework,
        opts,
        batch_size,
        device_id,
        cache_dir,
        f"{tag}_gallery",
    )
    dist = euclidean_distance(q_payload["features"], g_payload["features"])
    return dist, q_payload["pids"], g_payload["pids"], q_payload["camids"], g_payload["camids"]


def build_query_features(base_dist: np.ndarray, aux_dist: np.ndarray, topk: int = 10) -> np.ndarray:
    base = _row_minmax(base_dist).astype(np.float32)
    aux = _row_minmax(aux_dist).astype(np.float32)
    if base.shape != aux.shape:
        raise ValueError("base/aux distance matrices must have the same shape")
    num_query, num_gallery = base.shape
    k = max(1, min(topk, num_gallery))
    feats = np.zeros((num_query, 8), dtype=np.float32)
    for index in range(num_query):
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


def adaptive_fusion(base_dist: np.ndarray, aux_dist: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    base = _row_minmax(base_dist).astype(np.float32)
    aux = _row_minmax(aux_dist).astype(np.float32)
    return ((1.0 - alpha[:, None]) * base + alpha[:, None] * aux).astype(np.float32)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def _bounded_alpha(raw: np.ndarray, alpha_min: float, alpha_max: float) -> tuple[np.ndarray, np.ndarray]:
    sig = _sigmoid(raw).astype(np.float32)
    alpha = alpha_min + (alpha_max - alpha_min) * sig
    return alpha.astype(np.float32), sig


def _standardize_train_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, keepdims=True)
    std = np.maximum(features.std(axis=0, keepdims=True), 1e-6)
    return ((features - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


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


def listwise_loss_and_alpha_grad_rect(
    base_norm: np.ndarray,
    aux_norm: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    alpha: np.ndarray,
    tau: float,
) -> tuple[float, np.ndarray]:
    delta = (aux_norm - base_norm).astype(np.float32)
    dist = (base_norm + alpha[:, None].astype(np.float32) * delta).astype(np.float32)
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    all_mask = np.ones(dist.shape, dtype=bool)
    pos_mask = q_pids[:, None] == g_pids[None, :]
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


def fit_global_alpha_rect(
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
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
        loss, grad_alpha = listwise_loss_and_alpha_grad_rect(base_norm, aux_norm, q_pids, g_pids, alpha, tau)
        grad_raw = grad_alpha.sum() * (alpha_max - alpha_min) * float(sig[0]) * (1.0 - float(sig[0]))
        m = beta1 * m + (1.0 - beta1) * grad_raw
        v = beta2 * v + (1.0 - beta2) * (grad_raw * grad_raw)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        raw = np.asarray(float(raw) - lr * float(m_hat / (np.sqrt(v_hat) + eps)), dtype=np.float32)
        if loss < best["loss"]:
            best = {"loss": float(loss), "raw": float(raw), "alpha": float(alpha_scalar[0])}
    return best


def fit_query_alpha_rect(
    features: np.ndarray,
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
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
        loss, grad_alpha = listwise_loss_and_alpha_grad_rect(base_norm, aux_norm, q_pids, g_pids, alpha, tau)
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


def evaluate_row(
    strategy: str,
    split: str,
    dist: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    q_pids, g_pids, q_camids, g_camids = labels
    row = {
        "strategy": strategy,
        "split": split,
        **compute_metrics(dist, q_pids, g_pids, q_camids, g_camids),
    }
    if extra:
        row.update(extra)
    return row


def run_split(args: argparse.Namespace, split: str, global_alpha: float, query_model: dict[str, object]) -> list[dict[str, object]]:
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
        evaluate_row("base_alpha0.0", split, base_dist, labels, {"kind": "fixed_alpha", "alpha": 0.0}),
        evaluate_row("aux_alpha1.0", split, aux_dist, labels, {"kind": "fixed_alpha", "alpha": 1.0}),
    ]
    for alpha in (0.3, 0.5, 0.7):
        rows.append(
            evaluate_row(
                f"fixed_a{alpha:.1f}",
                split,
                apply_fixed_fusion(base_dist, aux_dist, alpha=alpha),
                labels,
                {"kind": "fixed_alpha", "alpha": alpha},
            )
        )
    for fraction in (0.2, 0.4, 0.6):
        for alpha in (0.5, 1.0):
            gated_dist, gated = apply_query_gate(base_dist, aux_dist, alpha=alpha, gate_fraction=fraction)
            rows.append(
                evaluate_row(
                    f"gate_f{fraction:.1f}_a{alpha:.1f}",
                    split,
                    gated_dist,
                    labels,
                    {"kind": "query_gate", "alpha": alpha, "gate_fraction": fraction, "gated_queries": int(gated.sum())},
                )
            )
    for topk in (50, 100):
        for alpha in (0.5, 1.0):
            rows.append(
                evaluate_row(
                    f"top{topk}_a{alpha:.1f}",
                    split,
                    apply_topk_rerank(base_dist, aux_dist, alpha=alpha, topk=topk),
                    labels,
                    {"kind": "topk_rerank", "alpha": alpha, "topk": topk},
                )
            )

    global_alphas = np.full(base_dist.shape[0], float(global_alpha), dtype=np.float32)
    rows.append(
        evaluate_row(
            "learnable_global_alpha",
            split,
            adaptive_fusion(base_dist, aux_dist, global_alphas),
            labels,
            {"kind": "learnable_global", "alpha": float(global_alpha), **summarize_alpha(global_alphas)},
        )
    )
    query_features = build_query_features(base_dist, aux_dist)
    query_alpha = predict_query_alpha(query_features, query_model, args.alpha_min, args.alpha_max)
    rows.append(
        evaluate_row(
            "learnable_query_alpha",
            split,
            adaptive_fusion(base_dist, aux_dist, query_alpha),
            labels,
            {"kind": "learnable_query", "alpha": "query", **summarize_alpha(query_alpha)},
        )
    )
    return rows


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    best_by_split = []
    for split in ("normal", "hard", "mixed", "normal_hard_macro"):
        candidates = [row for row in rows if row["split"] == split]
        if candidates:
            best_by_split.append(max(candidates, key=lambda row: (row["mAP"], row["mINP"], row["rank1"])))
    strategies = sorted({row["strategy"] for row in rows if row["split"] in ("normal", "hard")})
    macro_rows = []
    for strategy in strategies:
        normal = next((row for row in rows if row["strategy"] == strategy and row["split"] == "normal"), None)
        hard = next((row for row in rows if row["strategy"] == strategy and row["split"] == "hard"), None)
        if normal and hard:
            macro = {
                "strategy": strategy,
                "kind": normal.get("kind", ""),
                "split": "normal_hard_macro",
                "mAP": (normal["mAP"] + hard["mAP"]) / 2.0,
                "rank1": (normal["rank1"] + hard["rank1"]) / 2.0,
                "mINP": (normal["mINP"] + hard["mINP"]) / 2.0,
            }
            for field in ("alpha_mean", "alpha_std"):
                if field in normal and field in hard:
                    macro[field] = (float(normal[field]) + float(hard[field])) / 2.0
            macro_rows.append(macro)
    return {"rows": rows + macro_rows, "best_by_split": best_by_split + macro_rows}


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if args.cache_dir is None:
        args.cache_dir = args.out.parent / "feature_cache"
    if args.meta_cache_dir is None:
        args.meta_cache_dir = args.out.parent / "meta_cache"

    payload = load_manifest(args.manifest)
    meta_records = select_meta_records(payload, args.meta_max_per_id, args.meta_seed)
    meta_query, meta_gallery = split_meta_query_gallery(meta_records)
    if not meta_query or not meta_gallery:
        raise RuntimeError("No valid meta query/gallery records")

    base_opts = _flatten_opts(args.base_opt)
    aux_opts = _flatten_opts(args.aux_opt)
    meta_base_dist, meta_q_pids, meta_g_pids, _meta_q_camids, _meta_g_camids = build_meta_distances(
        args.repo_root,
        payload,
        meta_query,
        meta_gallery,
        args.base_config,
        args.base_weight,
        args.pretrain,
        args.base_framework,
        base_opts,
        args.batch_size,
        args.device_id,
        args.meta_cache_dir,
        "base",
    )
    meta_aux_dist, *_ = build_meta_distances(
        args.repo_root,
        payload,
        meta_query,
        meta_gallery,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        args.aux_framework,
        aux_opts,
        args.batch_size,
        args.device_id,
        args.meta_cache_dir,
        "aux",
    )
    meta_features = build_query_features(meta_base_dist, meta_aux_dist)
    global_model = fit_global_alpha_rect(
        meta_base_dist,
        meta_aux_dist,
        meta_q_pids,
        meta_g_pids,
        args.alpha_min,
        args.alpha_max,
        args.tau,
        args.steps,
        args.lr,
    )
    query_model = fit_query_alpha_rect(
        meta_features,
        meta_base_dist,
        meta_aux_dist,
        meta_q_pids,
        meta_g_pids,
        args.alpha_min,
        args.alpha_max,
        args.tau,
        args.steps,
        args.lr,
        args.l2,
    )

    rows: list[dict[str, object]] = []
    for split in ("normal", "hard", "mixed"):
        rows.extend(run_split(args, split, global_model["alpha"], query_model))
        print(f"finished split={split}")
    summary = summarize(rows)

    output = {
        "config": {
            "manifest": str(args.manifest),
            "meta_records": len(meta_records),
            "meta_query": len(meta_query),
            "meta_gallery": len(meta_gallery),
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
        "global_model": global_model,
        "query_model": {
            "w": np.asarray(query_model["w"]).tolist(),
            "b": float(query_model["b"]),
            "feature_mean": np.asarray(query_model["feature_mean"]).reshape(-1).tolist(),
            "feature_std": np.asarray(query_model["feature_std"]).reshape(-1).tolist(),
            "meta_loss": float(query_model["meta_loss"]),
        },
        **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("strategy\tsplit\tmAP\tRank-1\tmINP\talpha_mean")
    for row in summary["rows"]:
        if row["strategy"] in ("base_alpha0.0", "aux_alpha1.0", "fixed_a0.3", "fixed_a0.5", "fixed_a0.7", "learnable_global_alpha", "learnable_query_alpha"):
            print(
                f"{row['strategy']}\t{row['split']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t"
                f"{row['mINP']*100:.2f}\t{row.get('alpha_mean', row.get('alpha', ''))}"
            )
    print("config", json.dumps(output["config"], ensure_ascii=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_apple_adaptive_rerank import (
    _flatten_opts,
    _row_minmax,
    apply_fixed_fusion,
    compute_metrics,
    extract_split_features,
    split_distance,
)
from scripts.eval_apple_learnable_dual_expert import (
    adaptive_fusion as rect_adaptive_fusion,
    build_meta_distances as rect_build_meta_distances,
    build_query_features as rect_build_query_features,
    fit_global_alpha_rect,
    fit_query_alpha_rect,
    load_manifest as rect_load_manifest,
    select_meta_records as rect_select_meta_records,
    split_meta_query_gallery,
)
from scripts.eval_self_removal_dual_expert_fusion import (
    complementarity as self_complementarity,
    compute_self_removal_metrics,
    euclidean_square,
    extract_features as self_extract_features,
    fixed_fusion as self_fixed_fusion,
)
from scripts.eval_self_removal_learnable_dual_expert import (
    adaptive_fusion as self_adaptive_fusion,
    build_query_features as self_build_query_features,
    extract_record_features as self_extract_record_features,
    fit_global_alpha as self_fit_global_alpha,
    fit_query_alpha as self_fit_query_alpha,
    load_manifest as self_load_manifest,
    predict_query_alpha,
    select_meta_records as self_select_meta_records,
    summarize_alpha,
)


FEATURE_NAMES = [
    "structure_sim",
    "frequency_sim",
    "global_prior_sim",
    "rank_rrf",
    "expert_agreement",
    "structure_margin",
    "frequency_margin",
    "top1_agreement",
    "topk_overlap",
    "frequency_minus_structure",
]

ARF_VARIANTS = {
    "arf_mc_full": FEATURE_NAMES,
    "arf_mc_sim_only": ["structure_sim", "frequency_sim"],
    "arf_mc_prior_sim": ["structure_sim", "frequency_sim", "global_prior_sim"],
    "arf_mc_sim_rank": ["structure_sim", "frequency_sim", "rank_rrf"],
    "arf_mc_sim_agree": ["structure_sim", "frequency_sim", "expert_agreement"],
    "arf_mc_sim_conf": [
        "structure_sim",
        "frequency_sim",
        "structure_margin",
        "frequency_margin",
        "top1_agreement",
        "topk_overlap",
    ],
    "arf_mc_full_v2": [
        "structure_sim",
        "frequency_sim",
        "global_prior_sim",
        "rank_rrf",
        "expert_agreement",
        "structure_margin",
        "frequency_margin",
        "top1_agreement",
        "topk_overlap",
    ],
    "arf_mc_full_v2_nonneg": [
        "structure_sim",
        "frequency_sim",
        "global_prior_sim",
        "rank_rrf",
        "expert_agreement",
        "structure_margin",
        "frequency_margin",
        "top1_agreement",
        "topk_overlap",
    ],
    "arf_mc_prior_sim_nonneg": ["structure_sim", "frequency_sim", "global_prior_sim"],
    "arf_mc_sim_rank_nonneg": ["structure_sim", "frequency_sim", "rank_rrf"],
    "arf_mc_no_rank": [name for name in FEATURE_NAMES if name != "rank_rrf"],
    "arf_mc_no_agreement": [
        name
        for name in FEATURE_NAMES
        if name not in {"expert_agreement", "top1_agreement", "topk_overlap"}
    ],
    "arf_mc_no_confidence": [
        name
        for name in FEATURE_NAMES
        if name not in {"structure_margin", "frequency_margin", "top1_agreement", "topk_overlap"}
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ARF-MC: auto-weighted rotation-frequency measure combination."
    )
    parser.add_argument("--mode", choices=("rect", "self"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", default=None, help="Comma separated eval splits. rect default: normal,hard,mixed.")
    parser.add_argument("--split", default=None, help="Single self-removal split; kept for compatibility.")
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
    parser.add_argument("--meta-max-per-id", type=int, default=8)
    parser.add_argument("--meta-seed", type=int, default=3407)
    parser.add_argument("--alphas", default="0.0,0.3,0.5,0.7,1.0")
    parser.add_argument("--alpha-min", type=float, default=0.2)
    parser.add_argument("--alpha-max", type=float, default=0.8)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--arf-steps", type=int, default=600)
    parser.add_argument("--arf-lr", type=float, default=0.03)
    parser.add_argument("--arf-l2", type=float, default=1e-3)
    parser.add_argument("--neg-per-pos", type=int, default=16)
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _parse_splits(args: argparse.Namespace) -> list[str]:
    if args.splits:
        return [item.strip() for item in args.splits.split(",") if item.strip()]
    if args.split:
        return [args.split]
    if args.mode == "rect":
        return ["normal", "hard", "mixed"]
    raise ValueError("--split or --splits is required in self mode")


def _masked_row_minmax(distmat: np.ndarray, invalid_mask: np.ndarray | None = None) -> np.ndarray:
    dist = np.asarray(distmat, dtype=np.float32)
    if invalid_mask is None:
        return _row_minmax(dist)
    invalid = np.asarray(invalid_mask, dtype=bool)
    masked = np.where(invalid, np.nan, dist)
    row_min = np.nanmin(masked, axis=1, keepdims=True)
    row_max = np.nanmax(masked, axis=1, keepdims=True)
    norm = (dist - row_min) / np.maximum(row_max - row_min, 1e-12)
    return np.where(invalid, 1.0, norm).astype(np.float32)


def _rank_rrf(distmat: np.ndarray, invalid_mask: np.ndarray | None, rrf_k: float) -> np.ndarray:
    dist = np.asarray(distmat, dtype=np.float32)
    invalid = np.zeros(dist.shape, dtype=bool) if invalid_mask is None else np.asarray(invalid_mask, dtype=bool)
    scores = np.zeros(dist.shape, dtype=np.float32)
    for row_index in range(dist.shape[0]):
        valid = ~invalid[row_index]
        order = np.argsort(np.where(valid, dist[row_index], np.inf))
        order = order[valid[order]]
        ranks = np.arange(1, len(order) + 1, dtype=np.float32)
        if len(order):
            scores[row_index, order] = 1.0 / (float(rrf_k) + ranks)
    return _masked_row_minmax(-scores, invalid_mask=None) * -1.0 + 1.0


def _query_confidence_features(
    base_norm: np.ndarray,
    aux_norm: np.ndarray,
    invalid_mask: np.ndarray | None,
    topk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    invalid = np.zeros(base_norm.shape, dtype=bool) if invalid_mask is None else np.asarray(invalid_mask, dtype=bool)
    num_query, num_gallery = base_norm.shape
    structure_margin = np.zeros(num_query, dtype=np.float32)
    frequency_margin = np.zeros(num_query, dtype=np.float32)
    top1_agreement = np.zeros(num_query, dtype=np.float32)
    topk_overlap = np.zeros(num_query, dtype=np.float32)
    for row_index in range(num_query):
        valid_count = int((~invalid[row_index]).sum())
        if valid_count <= 0:
            continue
        k = max(1, min(int(topk), valid_count))
        base_order = np.argsort(np.where(invalid[row_index], np.inf, base_norm[row_index]))[:k]
        aux_order = np.argsort(np.where(invalid[row_index], np.inf, aux_norm[row_index]))[:k]
        base_vals = base_norm[row_index, base_order]
        aux_vals = aux_norm[row_index, aux_order]
        if len(base_vals) > 1:
            structure_margin[row_index] = float(base_vals[1] - base_vals[0])
        if len(aux_vals) > 1:
            frequency_margin[row_index] = float(aux_vals[1] - aux_vals[0])
        top1_agreement[row_index] = 1.0 if int(base_order[0]) == int(aux_order[0]) else 0.0
        topk_overlap[row_index] = len(set(map(int, base_order)).intersection(map(int, aux_order))) / float(k)
    return structure_margin, frequency_margin, top1_agreement, topk_overlap


def build_measure_cube(
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    invalid_mask: np.ndarray | None = None,
    rrf_k: float = 60.0,
    topk: int = 10,
    global_alpha: float | np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    if base_dist.shape != aux_dist.shape:
        raise ValueError("base and aux distance matrices must have the same shape")
    invalid = None if invalid_mask is None else np.asarray(invalid_mask, dtype=bool)
    base_norm = _masked_row_minmax(base_dist, invalid)
    aux_norm = _masked_row_minmax(aux_dist, invalid)
    structure_sim = 1.0 - base_norm
    frequency_sim = 1.0 - aux_norm
    if global_alpha is None:
        alpha = np.asarray(0.5, dtype=np.float32)
    else:
        alpha = np.asarray(global_alpha, dtype=np.float32)
    if alpha.ndim == 0:
        global_prior_dist = (1.0 - float(alpha)) * base_norm + float(alpha) * aux_norm
    else:
        global_prior_dist = (1.0 - alpha[:, None]) * base_norm + alpha[:, None] * aux_norm
    global_prior_sim = 1.0 - global_prior_dist.astype(np.float32)
    rank_rrf = _rank_rrf(base_norm, invalid, rrf_k) + _rank_rrf(aux_norm, invalid, rrf_k)
    rank_rrf = _masked_row_minmax(-rank_rrf, invalid) * -1.0 + 1.0
    expert_agreement = 1.0 - np.abs(base_norm - aux_norm)
    structure_margin, frequency_margin, top1_agreement, topk_overlap = _query_confidence_features(
        base_norm,
        aux_norm,
        invalid,
        topk,
    )
    frequency_minus_structure = frequency_sim - structure_sim
    query_maps = [
        structure_margin[:, None],
        frequency_margin[:, None],
        top1_agreement[:, None],
        topk_overlap[:, None],
    ]
    cube = np.stack(
        [
            structure_sim,
            frequency_sim,
            global_prior_sim,
            rank_rrf,
            expert_agreement,
            np.broadcast_to(query_maps[0], base_dist.shape),
            np.broadcast_to(query_maps[1], base_dist.shape),
            np.broadcast_to(query_maps[2], base_dist.shape),
            np.broadcast_to(query_maps[3], base_dist.shape),
            frequency_minus_structure,
        ],
        axis=2,
    ).astype(np.float32)
    if invalid is not None:
        cube[invalid] = 0.0
    return cube, FEATURE_NAMES.copy()


def _sample_pair_indexes(
    labels: np.ndarray,
    valid_mask: np.ndarray,
    neg_per_pos: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int8)
    valid = np.asarray(valid_mask, dtype=bool)
    pos = np.argwhere((labels == 1) & valid)
    neg = np.argwhere((labels == 0) & valid)
    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError("ARF-MC meta set needs both positive and negative pairs")
    rng = np.random.default_rng(seed)
    max_neg = min(len(neg), max(1, int(neg_per_pos)) * len(pos))
    neg_choice = rng.choice(len(neg), size=max_neg, replace=False)
    pairs = np.concatenate([pos, neg[neg_choice]], axis=0)
    y = np.concatenate([np.ones(len(pos), dtype=np.float32), -np.ones(max_neg, dtype=np.float32)])
    perm = rng.permutation(len(y))
    return pairs[perm], y[perm]


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def _standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def fit_linear_measure_model(
    cube: np.ndarray,
    pair_labels: np.ndarray,
    valid_mask: np.ndarray,
    feature_names: list[str],
    selected_names: list[str],
    neg_per_pos: int,
    seed: int,
    steps: int,
    lr: float,
    l2: float,
    nonnegative: bool = False,
) -> dict[str, object]:
    name_to_index = {name: index for index, name in enumerate(feature_names)}
    indexes = np.asarray([name_to_index[name] for name in selected_names], dtype=np.int64)
    pairs, y = _sample_pair_indexes(pair_labels, valid_mask, neg_per_pos, seed)
    x = cube[pairs[:, 0], pairs[:, 1]][:, indexes]
    x_train, mean, std = _standardize_fit(x)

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
    y = y.astype(np.float32)

    for step in range(1, max(1, steps) + 1):
        logits = x_train @ w + float(b)
        margin = y * logits
        loss_vec = np.logaddexp(0.0, -margin)
        loss = float(loss_vec.mean() + l2 * np.sum(w * w))
        grad_logits = (-y / (1.0 + np.exp(np.clip(margin, -40.0, 40.0)))).astype(np.float32)
        grad_w = (x_train.T @ grad_logits / float(len(y))).astype(np.float32) + (2.0 * l2 * w).astype(np.float32)
        grad_b = np.asarray(grad_logits.mean(), dtype=np.float32)

        mw = beta1 * mw + (1.0 - beta1) * grad_w
        vw = beta2 * vw + (1.0 - beta2) * (grad_w * grad_w)
        mb = beta1 * mb + (1.0 - beta1) * grad_b
        vb = beta2 * vb + (1.0 - beta2) * (grad_b * grad_b)
        mw_hat = mw / (1.0 - beta1**step)
        vw_hat = vw / (1.0 - beta2**step)
        mb_hat = mb / (1.0 - beta1**step)
        vb_hat = vb / (1.0 - beta2**step)
        w = (w - lr * mw_hat / (np.sqrt(vw_hat) + eps)).astype(np.float32)
        if nonnegative:
            w = np.maximum(w, 0.0).astype(np.float32)
        b = np.asarray(float(b) - lr * float(mb_hat / (np.sqrt(vb_hat) + eps)), dtype=np.float32)

        if loss < best["loss"]:
            best = {"loss": float(loss), "w": w.copy(), "b": float(b)}

    return {
        "feature_names": selected_names,
        "feature_indexes": indexes.tolist(),
        "w": best["w"],
        "b": best["b"],
        "feature_mean": mean,
        "feature_std": std,
        "meta_loss": best["loss"],
        "meta_pairs": int(len(y)),
        "meta_positives": int((y > 0).sum()),
        "meta_negatives": int((y < 0).sum()),
        "nonnegative": bool(nonnegative),
    }


def score_measure_cube(cube: np.ndarray, model: dict[str, object]) -> np.ndarray:
    indexes = np.asarray(model["feature_indexes"], dtype=np.int64)
    flat = cube[:, :, indexes].reshape(-1, len(indexes))
    x = _standardize_apply(flat, np.asarray(model["feature_mean"]), np.asarray(model["feature_std"]))
    score = x @ np.asarray(model["w"], dtype=np.float32) + float(model["b"])
    return score.reshape(cube.shape[0], cube.shape[1]).astype(np.float32)


def fit_arf_models(
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    invalid_mask: np.ndarray | None,
    args: argparse.Namespace,
    global_alpha: float | np.ndarray | None = None,
) -> tuple[dict[str, dict[str, object]], list[str]]:
    cube, feature_names = build_measure_cube(base_dist, aux_dist, invalid_mask, args.rrf_k, args.topk, global_alpha)
    labels = (np.asarray(q_pids)[:, None] == np.asarray(g_pids)[None, :]).astype(np.int8)
    valid = np.ones(labels.shape, dtype=bool) if invalid_mask is None else ~np.asarray(invalid_mask, dtype=bool)
    models = {}
    for index, (strategy, selected_names) in enumerate(ARF_VARIANTS.items()):
        models[strategy] = fit_linear_measure_model(
            cube,
            labels,
            valid,
            feature_names,
            selected_names,
            args.neg_per_pos,
            args.meta_seed + index,
            args.arf_steps,
            args.arf_lr,
            args.arf_l2,
            nonnegative=strategy.endswith("_nonneg"),
        )
    return models, feature_names


def evaluate_rect_row(
    strategy: str,
    split: str,
    dist: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row = {"strategy": strategy, "split": split, **compute_metrics(dist, *labels)}
    if extra:
        row.update(extra)
    return row


def evaluate_self_row(
    strategy: str,
    split: str,
    dist: np.ndarray,
    pids: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row = {"strategy": strategy, "split": split, **compute_self_removal_metrics(dist, pids)}
    if extra:
        row.update(extra)
    return row


def rect_complementarity(
    base_dist: np.ndarray,
    aux_dist: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, float]:
    q_pids, g_pids, q_camids, g_camids = labels

    def top1_correct(dist: np.ndarray) -> np.ndarray:
        order = np.argsort(dist, axis=1)
        correct = []
        for index in range(dist.shape[0]):
            ranked = order[index]
            remove = (g_pids[ranked] == q_pids[index]) & (g_camids[ranked] == q_camids[index])
            ranked = ranked[~remove]
            correct.append(bool(len(ranked) and g_pids[ranked[0]] == q_pids[index]))
        return np.asarray(correct, dtype=bool)

    base_correct = top1_correct(base_dist)
    aux_correct = top1_correct(aux_dist)
    total = int(base_correct.size)
    counts = {
        "both_correct": int(np.logical_and(base_correct, aux_correct).sum()),
        "base_only_correct": int(np.logical_and(base_correct, ~aux_correct).sum()),
        "aux_only_correct": int(np.logical_and(~base_correct, aux_correct).sum()),
        "both_wrong": int(np.logical_and(~base_correct, ~aux_correct).sum()),
    }
    return {"num_queries": total, **counts, **{f"{k}_ratio": v / total if total else 0.0 for k, v in counts.items()}}


def run_rect(args: argparse.Namespace) -> dict[str, object]:
    payload = rect_load_manifest(args.manifest)
    meta_records = rect_select_meta_records(payload, args.meta_max_per_id, args.meta_seed)
    meta_query, meta_gallery = split_meta_query_gallery(meta_records)
    if not meta_query or not meta_gallery:
        raise RuntimeError("No valid rect meta query/gallery records")
    base_opts = _flatten_opts(args.base_opt)
    aux_opts = _flatten_opts(args.aux_opt)

    meta_base_dist, meta_q_pids, meta_g_pids, _meta_q_camids, _meta_g_camids = rect_build_meta_distances(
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
    meta_aux_dist, *_ = rect_build_meta_distances(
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
        rect_build_query_features(meta_base_dist, meta_aux_dist),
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
    arf_models, arf_feature_names = fit_arf_models(
        meta_base_dist,
        meta_aux_dist,
        meta_q_pids,
        meta_g_pids,
        None,
        args,
        global_model["alpha"],
    )

    rows: list[dict[str, object]] = []
    complementarity_rows = []
    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
    for split in _parse_splits(args):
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
            opts=base_opts,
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
            opts=aux_opts,
        )
        base_dist, q_pids, g_pids, q_camids, g_camids = split_distance(base_payload)
        aux_dist, *_ = split_distance(aux_payload)
        labels = (q_pids, g_pids, q_camids, g_camids)
        complementarity_rows.append({"split": split, **rect_complementarity(base_dist, aux_dist, labels)})

        for alpha_value in alphas:
            if abs(alpha_value) < 1e-12:
                dist = base_dist
                strategy = "base_alpha0.0"
            elif abs(alpha_value - 1.0) < 1e-12:
                dist = aux_dist
                strategy = "aux_alpha1.0"
            else:
                dist = apply_fixed_fusion(base_dist, aux_dist, alpha=alpha_value)
                strategy = f"fixed_a{alpha_value:.1f}"
            rows.append(evaluate_rect_row(strategy, split, dist, labels, {"kind": "fixed_alpha", "alpha": alpha_value}))

        global_alpha = np.full(base_dist.shape[0], float(global_model["alpha"]), dtype=np.float32)
        rows.append(
            evaluate_rect_row(
                "learnable_global_alpha",
                split,
                rect_adaptive_fusion(base_dist, aux_dist, global_alpha),
                labels,
                {
                    "kind": "learnable_global",
                    "alpha": float(global_model["alpha"]),
                    "meta_loss": float(global_model["loss"]),
                    **summarize_alpha(global_alpha),
                },
            )
        )

        query_alpha = predict_query_alpha(
            rect_build_query_features(base_dist, aux_dist),
            query_model,
            args.alpha_min,
            args.alpha_max,
        )
        rows.append(
            evaluate_rect_row(
                "learnable_query_alpha",
                split,
                rect_adaptive_fusion(base_dist, aux_dist, query_alpha),
                labels,
                {"kind": "learnable_query", "alpha": "query", "meta_loss": float(query_model["meta_loss"]), **summarize_alpha(query_alpha)},
            )
        )

        cube, _ = build_measure_cube(base_dist, aux_dist, None, args.rrf_k, args.topk, global_model["alpha"])
        for strategy, model in arf_models.items():
            score = score_measure_cube(cube, model)
            rows.append(
                evaluate_rect_row(
                    strategy,
                    split,
                    -score,
                    labels,
                    {
                        "kind": "arf_mc",
                        "alpha": "measure",
                        "meta_loss": float(model["meta_loss"]),
                        "meta_pairs": int(model["meta_pairs"]),
                    },
                )
            )
        print(f"finished rect split={split}", flush=True)

    rows.extend(_macro_rows(rows))
    return {
        "config": _config_dict(args, meta_records=len(meta_records), meta_query=len(meta_query), meta_gallery=len(meta_gallery)),
        "rows": rows,
        "global_model": global_model,
        "query_model": _jsonable(query_model),
        "arf_feature_names": arf_feature_names,
        "arf_models": _jsonable(arf_models),
        "complementarity": complementarity_rows,
    }


def run_self(args: argparse.Namespace) -> dict[str, object]:
    payload = self_load_manifest(args.manifest)
    meta_records = self_select_meta_records(payload, args.meta_max_per_id, args.meta_seed)
    if not meta_records:
        raise RuntimeError("No valid self-removal meta records")
    base_opts = _flatten_opts(args.base_opt)
    aux_opts = _flatten_opts(args.aux_opt)
    splits = _parse_splits(args)
    if len(splits) != 1:
        raise ValueError("self mode expects one split per run")
    split = splits[0]

    test_base = self_extract_features(
        args.repo_root,
        args.manifest,
        split,
        args.base_config,
        args.base_weight,
        args.pretrain,
        args.base_framework,
        base_opts,
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "base",
    )
    test_aux = self_extract_features(
        args.repo_root,
        args.manifest,
        split,
        args.aux_config,
        args.aux_weight,
        args.pretrain,
        args.aux_framework,
        aux_opts,
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "aux",
    )
    meta_base = self_extract_record_features(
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
    meta_aux = self_extract_record_features(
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
    meta_invalid = np.eye(meta_base_dist.shape[0], dtype=bool)
    test_invalid = np.eye(test_base_dist.shape[0], dtype=bool)

    global_model = self_fit_global_alpha(
        meta_base_dist,
        meta_aux_dist,
        meta_base["pids"],
        args.alpha_min,
        args.alpha_max,
        args.tau,
        args.steps,
        args.lr,
    )
    query_model = self_fit_query_alpha(
        self_build_query_features(meta_base_dist, meta_aux_dist),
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
    arf_models, arf_feature_names = fit_arf_models(
        meta_base_dist,
        meta_aux_dist,
        meta_base["pids"],
        meta_base["pids"],
        meta_invalid,
        args,
        global_model["alpha"],
    )

    pids = test_base["pids"]
    rows: list[dict[str, object]] = []
    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
    for alpha_value in alphas:
        if abs(alpha_value) < 1e-12:
            dist = test_base_dist
            strategy = "base_alpha0.0"
        elif abs(alpha_value - 1.0) < 1e-12:
            dist = test_aux_dist
            strategy = "aux_alpha1.0"
        else:
            dist = self_fixed_fusion(test_base_dist, test_aux_dist, alpha_value)
            strategy = f"fixed_a{alpha_value:.1f}"
        rows.append(evaluate_self_row(strategy, split, dist, pids, {"kind": "fixed_alpha", "alpha": alpha_value}))

    global_alpha = np.full(test_base_dist.shape[0], float(global_model["alpha"]), dtype=np.float32)
    rows.append(
        evaluate_self_row(
            "learnable_global_alpha",
            split,
            self_adaptive_fusion(test_base_dist, test_aux_dist, global_alpha),
            pids,
            {
                "kind": "learnable_global",
                "alpha": float(global_model["alpha"]),
                "meta_loss": float(global_model["loss"]),
                **summarize_alpha(global_alpha),
            },
        )
    )
    query_alpha = predict_query_alpha(
        self_build_query_features(test_base_dist, test_aux_dist),
        query_model,
        args.alpha_min,
        args.alpha_max,
    )
    rows.append(
        evaluate_self_row(
            "learnable_query_alpha",
            split,
            self_adaptive_fusion(test_base_dist, test_aux_dist, query_alpha),
            pids,
            {"kind": "learnable_query", "alpha": "query", "meta_loss": float(query_model["meta_loss"]), **summarize_alpha(query_alpha)},
        )
    )

    cube, _ = build_measure_cube(test_base_dist, test_aux_dist, test_invalid, args.rrf_k, args.topk, global_model["alpha"])
    for strategy, model in arf_models.items():
        score = score_measure_cube(cube, model)
        rows.append(
            evaluate_self_row(
                strategy,
                split,
                -score,
                pids,
                {
                    "kind": "arf_mc",
                    "alpha": "measure",
                    "meta_loss": float(model["meta_loss"]),
                    "meta_pairs": int(model["meta_pairs"]),
                },
            )
        )
    print(f"finished self split={split}", flush=True)
    return {
        "config": _config_dict(args, meta_records=len(meta_records), meta_query=len(meta_records), meta_gallery=len(meta_records)),
        "rows": rows,
        "global_model": global_model,
        "query_model": _jsonable(query_model),
        "arf_feature_names": arf_feature_names,
        "arf_models": _jsonable(arf_models),
        "complementarity": self_complementarity(test_base_dist, test_aux_dist, pids),
    }


def _macro_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    strategies = sorted({row["strategy"] for row in rows if row.get("split") in ("normal", "hard")})
    macro_rows = []
    for strategy in strategies:
        normal = next((row for row in rows if row["strategy"] == strategy and row.get("split") == "normal"), None)
        hard = next((row for row in rows if row["strategy"] == strategy and row.get("split") == "hard"), None)
        if normal is None or hard is None:
            continue
        macro = {
            "strategy": strategy,
            "kind": normal.get("kind", ""),
            "split": "normal_hard_macro",
            "mAP": (float(normal["mAP"]) + float(hard["mAP"])) / 2.0,
            "rank1": (float(normal["rank1"]) + float(hard["rank1"])) / 2.0,
            "mINP": (float(normal["mINP"]) + float(hard["mINP"])) / 2.0,
        }
        for field in ("alpha_mean", "alpha_std", "meta_loss", "meta_pairs"):
            if field in normal and field in hard:
                macro[field] = (float(normal[field]) + float(hard[field])) / 2.0
        macro_rows.append(macro)
    return macro_rows


def _config_dict(args: argparse.Namespace, meta_records: int, meta_query: int, meta_gallery: int) -> dict[str, object]:
    return {
        "mode": args.mode,
        "manifest": str(args.manifest),
        "splits": _parse_splits(args),
        "meta_records": meta_records,
        "meta_query": meta_query,
        "meta_gallery": meta_gallery,
        "meta_max_per_id": args.meta_max_per_id,
        "meta_seed": args.meta_seed,
        "alpha_min": args.alpha_min,
        "alpha_max": args.alpha_max,
        "tau": args.tau,
        "steps": args.steps,
        "lr": args.lr,
        "l2": args.l2,
        "arf_steps": args.arf_steps,
        "arf_lr": args.arf_lr,
        "arf_l2": args.arf_l2,
        "neg_per_pos": args.neg_per_pos,
        "rrf_k": args.rrf_k,
        "topk": args.topk,
        "base_weight": str(args.base_weight),
        "aux_weight": str(args.aux_weight),
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if args.cache_dir is None:
        args.cache_dir = args.out.parent / "feature_cache"
    if args.meta_cache_dir is None:
        args.meta_cache_dir = args.out.parent / "meta_cache"

    if args.mode == "rect":
        output = run_rect(args)
    else:
        output = run_self(args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_jsonable(output), ensure_ascii=False, indent=2), encoding="utf-8")

    print("strategy\tsplit\tkind\tmAP\tRank-1\tmINP\talpha_mean\tmeta_loss")
    for row in output["rows"]:
        print(
            f"{row['strategy']}\t{row['split']}\t{row.get('kind', '')}\t"
            f"{row['mAP'] * 100:.2f}\t{row['rank1'] * 100:.2f}\t{row['mINP'] * 100:.2f}\t"
            f"{row.get('alpha_mean', row.get('alpha', ''))}\t{row.get('meta_loss', '')}"
        )
    print("config", json.dumps(_jsonable(output["config"]), ensure_ascii=False))
    print("arf_models", json.dumps(_jsonable(output["arf_models"]), ensure_ascii=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

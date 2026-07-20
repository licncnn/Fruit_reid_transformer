from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_apple_adaptive_rerank import (
    apply_fixed_fusion,
    compute_metrics,
    euclidean_distance,
    query_margin,
    split_distance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Apple dual-expert fusion experiments.")
    parser.add_argument("--stage14", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", default="adafreq_e15_hard_expert")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> float:
    return round(float(value) * 100.0, 4)


def row_to_tsv(row: dict[str, object], fields: list[str]) -> str:
    return "\t".join(str(row.get(field, "")) for field in fields)


def load_payload(cache_dir: Path, tag: str, split: str, weight_dir_hint: str) -> dict[str, np.ndarray]:
    candidates = sorted(cache_dir.glob(f"{tag}_{split}_{weight_dir_hint}_transformer_*.npz"))
    if not candidates:
        candidates = sorted(cache_dir.glob(f"{tag}_{split}_*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No cache found for {tag=} {split=} in {cache_dir}")
    cached = np.load(candidates[-1], allow_pickle=False)
    return {key: cached[key] for key in cached.files}


def top1_correct(distmat: np.ndarray, q_pids: np.ndarray, g_pids: np.ndarray, q_camids: np.ndarray, g_camids: np.ndarray) -> np.ndarray:
    order = np.argsort(distmat, axis=1)
    correct = []
    for q_idx in range(distmat.shape[0]):
        ranked = order[q_idx]
        remove = (g_pids[ranked] == q_pids[q_idx]) & (g_camids[ranked] == q_camids[q_idx])
        ranked = ranked[np.invert(remove)]
        correct.append(bool(len(ranked) and g_pids[ranked[0]] == q_pids[q_idx]))
    return np.asarray(correct, dtype=bool)


def complementarity(base_dist: np.ndarray, aux_dist: np.ndarray, labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> dict[str, float]:
    q_pids, g_pids, q_camids, g_camids = labels
    base = top1_correct(base_dist, q_pids, g_pids, q_camids, g_camids)
    aux = top1_correct(aux_dist, q_pids, g_pids, q_camids, g_camids)
    total = int(base.size)
    counts = {
        "both_correct": int(np.logical_and(base, aux).sum()),
        "base_only_correct": int(np.logical_and(base, ~aux).sum()),
        "aux_only_correct": int(np.logical_and(~base, aux).sum()),
        "both_wrong": int(np.logical_and(~base, ~aux).sum()),
    }
    return {
        "num_queries": total,
        **counts,
        **{f"{key}_ratio": (value / total if total else 0.0) for key, value in counts.items()},
    }


def main() -> None:
    args = parse_args()
    rerank_file = args.stage14 / "01_inference_dual_expert_rerank" / f"apple_rottrans_adafreq_{args.tag}.json"
    rerank = load_json(rerank_file)
    rows = rerank["rows"]

    alpha_rows = []
    for split in ("normal", "hard", "mixed"):
        by_strategy = {row["strategy"]: row for row in rows if row["split"] == split}
        for alpha, strategy in [
            (0.0, "base"),
            (0.3, "fixed_a0.3"),
            (0.5, "fixed_a0.5"),
            (0.7, "fixed_a0.7"),
            (1.0, "aux"),
        ]:
            row = by_strategy[strategy]
            alpha_rows.append(
                {
                    "alpha": alpha,
                    "split": split,
                    "strategy": strategy,
                    "mAP": pct(row["mAP"]),
                    "rank1": pct(row["rank1"]),
                    "mINP": pct(row["mINP"]),
                }
            )

    gate_rows = []
    for row in rows:
        if row.get("kind") == "query_gate":
            gate_rows.append(
                {
                    "strategy": row["strategy"],
                    "split": row["split"],
                    "alpha": row["alpha"],
                    "gate_fraction": row["gate_fraction"],
                    "gated_queries": row.get("gated_queries", ""),
                    "mAP": pct(row["mAP"]),
                    "rank1": pct(row["rank1"]),
                    "mINP": pct(row["mINP"]),
                }
            )

    topk_rows = []
    for row in rows:
        if row.get("kind") == "topk_rerank":
            topk_rows.append(
                {
                    "strategy": row["strategy"],
                    "split": row["split"],
                    "alpha": row["alpha"],
                    "topk": row["topk"],
                    "mAP": pct(row["mAP"]),
                    "rank1": pct(row["rank1"]),
                    "mINP": pct(row["mINP"]),
                }
            )

    cache_dir = args.stage14 / "01_inference_dual_expert_rerank" / f"feature_cache_{args.tag}"
    comp_rows = []
    margin_rows = []
    for split in ("normal", "hard", "mixed"):
        base_payload = load_payload(cache_dir, "base", split, "01_rottrans_baseline_b16_lr2e3_e20")
        aux_payload = load_payload(cache_dir, "aux", split, "02_freqtrans_adafreq_baseline_b16_lr2e3_e20")
        base_dist, q_pids, g_pids, q_camids, g_camids = split_distance(base_payload)
        aux_dist, *_ = split_distance(aux_payload)
        labels = (q_pids, g_pids, q_camids, g_camids)
        comp = complementarity(base_dist, aux_dist, labels)
        comp_rows.append({"split": split, **{k: pct(v) if k.endswith("_ratio") else v for k, v in comp.items()}})

        margins = query_margin(base_dist)
        for fraction in (0.2, 0.4, 0.6):
            threshold = np.quantile(margins, fraction)
            mask = margins <= threshold
            if not np.any(mask):
                continue
            fused = apply_fixed_fusion(base_dist, aux_dist, alpha=0.5)
            base_metrics = compute_metrics(base_dist[mask], q_pids[mask], g_pids, q_camids[mask], g_camids)
            fused_metrics = compute_metrics(fused[mask], q_pids[mask], g_pids, q_camids[mask], g_camids)
            margin_rows.append(
                {
                    "split": split,
                    "low_conf_fraction": fraction,
                    "queries": int(mask.sum()),
                    "base_mAP": pct(base_metrics["mAP"]),
                    "fused_mAP": pct(fused_metrics["mAP"]),
                    "base_rank1": pct(base_metrics["rank1"]),
                    "fused_rank1": pct(fused_metrics["rank1"]),
                    "base_mINP": pct(base_metrics["mINP"]),
                    "fused_mINP": pct(fused_metrics["mINP"]),
                }
            )

    payload = {
        "source": str(rerank_file),
        "alpha_table": alpha_rows,
        "query_gate_table": gate_rows,
        "topk_table": topk_rows,
        "complementarity": comp_rows,
        "low_confidence_subset": margin_rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "apple_dual_expert_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    tables = {
        "apple_unified_alpha.tsv": (alpha_rows, ["alpha", "split", "strategy", "mAP", "rank1", "mINP"]),
        "apple_query_gate.tsv": (gate_rows, ["strategy", "split", "alpha", "gate_fraction", "gated_queries", "mAP", "rank1", "mINP"]),
        "apple_topk_rerank.tsv": (topk_rows, ["strategy", "split", "alpha", "topk", "mAP", "rank1", "mINP"]),
        "apple_complementarity.tsv": (
            comp_rows,
            [
                "split",
                "num_queries",
                "both_correct",
                "base_only_correct",
                "aux_only_correct",
                "both_wrong",
                "both_correct_ratio",
                "base_only_correct_ratio",
                "aux_only_correct_ratio",
                "both_wrong_ratio",
            ],
        ),
        "apple_low_confidence_subset.tsv": (
            margin_rows,
            [
                "split",
                "low_conf_fraction",
                "queries",
                "base_mAP",
                "fused_mAP",
                "base_rank1",
                "fused_rank1",
                "base_mINP",
                "fused_mINP",
            ],
        ),
    }
    for filename, (table_rows, fields) in tables.items():
        text = "\n".join(["\t".join(fields), *[row_to_tsv(row, fields) for row in table_rows]]) + "\n"
        (args.out_dir / filename).write_text(text, encoding="utf-8")

    print("wrote", args.out_dir)
    print((args.out_dir / "apple_unified_alpha.tsv").read_text(encoding="utf-8"))
    print((args.out_dir / "apple_complementarity.tsv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bucket Apple normal queries by baseline difficulty and compare retrieval methods."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--baseline-name", default="HF no region")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method spec: name|config_file|weight_file. Repeat for each method.",
    )
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--num-cases", type=int, default=8)
    return parser.parse_args()


def load_rerank_module(repo_root: Path):
    module_path = repo_root / "scripts" / "eval_apple_adaptive_rerank.py"
    spec = importlib.util.spec_from_file_location("eval_apple_adaptive_rerank", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_method_specs(method_specs: list[str]) -> list[dict[str, Path | str]]:
    methods = []
    for spec in method_specs:
        parts = spec.split("|")
        if len(parts) != 3:
            raise ValueError(f"--method must be name|config|weight, got: {spec}")
        name, config, weight = parts
        methods.append({"name": name, "config": Path(config), "weight": Path(weight)})
    return methods


def split_payload(payload: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features = payload["features"]
    pids = payload["pids"]
    camids = payload["camids"]
    num_query = int(payload["num_query"][0])
    qf = features[:num_query]
    gf = features[num_query:]
    return qf, gf, pids[:num_query], pids[num_query:], camids[:num_query], camids[num_query:]


def per_query_metrics(distmat: np.ndarray, q_pids: np.ndarray, g_pids: np.ndarray, q_camids: np.ndarray, g_camids: np.ndarray):
    rows = []
    indices = np.argsort(distmat, axis=1)
    for q_idx in range(distmat.shape[0]):
        order = indices[q_idx]
        remove = (g_pids[order] == q_pids[q_idx]) & (g_camids[order] == q_camids[q_idx])
        keep_order = order[np.invert(remove)]
        matches = (g_pids[keep_order] == q_pids[q_idx]).astype(np.int32)
        if not np.any(matches):
            continue
        positive_positions = np.where(matches == 1)[0]
        first_pos = int(positive_positions[0])
        hardest_pos = int(positive_positions[-1])
        cumulative = matches.cumsum()
        precision = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        ap = float((precision * matches).sum() / matches.sum())
        inp = float(cumulative[hardest_pos] / (hardest_pos + 1.0))
        rows.append(
            {
                "query_index": q_idx,
                "positive_rank": first_pos + 1,
                "rank1": float(first_pos == 0),
                "AP": ap,
                "INP": inp,
            }
        )
    return rows


def aggregate(rows: list[dict], query_indexes: set[int]) -> dict[str, float | int]:
    selected = [row for row in rows if row["query_index"] in query_indexes]
    if not selected:
        return {"num_query": 0, "mAP": 0.0, "rank1": 0.0, "mINP": 0.0}
    return {
        "num_query": len(selected),
        "mAP": float(np.mean([row["AP"] for row in selected])),
        "rank1": float(np.mean([row["rank1"] for row in selected])),
        "mINP": float(np.mean([row["INP"] for row in selected])),
    }


def make_rule_buckets(baseline_rows: list[dict]) -> dict[str, set[int]]:
    easy = {row["query_index"] for row in baseline_rows if row["positive_rank"] == 1}
    medium = {row["query_index"] for row in baseline_rows if 1 < row["positive_rank"] <= 5}
    hard = {row["query_index"] for row in baseline_rows if row["positive_rank"] > 5}
    return {"easy_rank1": easy, "medium_rank2_5": medium, "hard_rank_gt5": hard}


def make_tertile_buckets(baseline_rows: list[dict]) -> dict[str, set[int]]:
    ordered = sorted(baseline_rows, key=lambda row: (row["AP"], -row["positive_rank"], row["query_index"]))
    n = len(ordered)
    if n == 0:
        return {"hard_bottom_third": set(), "medium_middle_third": set(), "easy_top_third": set()}
    first = n // 3
    second = (2 * n) // 3
    return {
        "hard_bottom_third": {row["query_index"] for row in ordered[:first]},
        "medium_middle_third": {row["query_index"] for row in ordered[first:second]},
        "easy_top_third": {row["query_index"] for row in ordered[second:]},
    }


def load_normal_metadata(repo_root: Path, manifest: Path):
    framework_root = repo_root / "third_party" / "RotTrans"
    if str(framework_root.resolve()) not in sys.path:
        sys.path.insert(0, str(framework_root.resolve()))
    from datasets.apple_manifest_reid import AppleManifestReID

    dataset = AppleManifestReID(root="", split_file=str(manifest.resolve()), eval_split="normal", verbose=False)
    query = [{"path": item[0], "pid": int(item[1]), "camid": int(item[2])} for item in dataset.query]
    gallery = [{"path": item[0], "pid": int(item[1]), "camid": int(item[2])} for item in dataset.gallery]
    return query, gallery


def topk_cases(
    method_distmats: dict[str, np.ndarray],
    baseline_rows: list[dict],
    query_meta: list[dict],
    gallery_meta: list[dict],
    topk: int,
    num_cases: int,
) -> list[dict]:
    candidates = sorted(baseline_rows, key=lambda row: (row["AP"], -row["positive_rank"], row["query_index"]))
    cases = []
    for row in candidates[:num_cases]:
        q_idx = row["query_index"]
        case = {
            "query_index": q_idx,
            "baseline_positive_rank": row["positive_rank"],
            "baseline_AP": row["AP"],
            "query": query_meta[q_idx],
            "methods": {},
        }
        for method, distmat in method_distmats.items():
            order = np.argsort(distmat[q_idx])[:topk]
            case["methods"][method] = [
                {
                    "rank": int(rank + 1),
                    "gallery_index": int(g_idx),
                    "path": gallery_meta[int(g_idx)]["path"],
                    "pid": gallery_meta[int(g_idx)]["pid"],
                    "match": bool(gallery_meta[int(g_idx)]["pid"] == query_meta[q_idx]["pid"]),
                    "distance": float(distmat[q_idx, int(g_idx)]),
                }
                for rank, g_idx in enumerate(order)
            ]
        cases.append(case)
    return cases


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    repo_root = args.repo_root.resolve()
    methods = parse_method_specs(args.method)
    if args.baseline_name not in {str(method["name"]) for method in methods}:
        raise ValueError(f"baseline-name {args.baseline_name!r} was not included in --method")

    rerank = load_rerank_module(repo_root)
    method_rows = {}
    method_distmats = {}
    for method in methods:
        name = str(method["name"])
        payload = rerank.extract_split_features(
            repo_root=repo_root,
            manifest=args.manifest,
            config_file=Path(method["config"]),
            weight=Path(method["weight"]),
            pretrain=args.pretrain,
            split="normal",
            batch_size=args.batch_size,
            device_id=args.device_id,
            cache_dir=args.cache_dir,
            tag=name.replace(" ", "_").replace("/", "_"),
        )
        qf, gf, q_pids, g_pids, q_camids, g_camids = split_payload(payload)
        distmat = rerank.euclidean_distance(qf, gf)
        method_distmats[name] = distmat
        method_rows[name] = per_query_metrics(distmat, q_pids, g_pids, q_camids, g_camids)

    baseline_rows = method_rows[args.baseline_name]
    bucket_sets = {
        "rule": make_rule_buckets(baseline_rows),
        "tertile": make_tertile_buckets(baseline_rows),
    }

    bucket_summary = []
    for bucket_type, buckets in bucket_sets.items():
        for bucket_name, query_indexes in buckets.items():
            for method in methods:
                method_name = str(method["name"])
                metrics = aggregate(method_rows[method_name], query_indexes)
                bucket_summary.append(
                    {
                        "split": "normal",
                        "bucket_type": bucket_type,
                        "bucket": bucket_name,
                        "method": method_name,
                        **metrics,
                    }
                )

    query_meta, gallery_meta = load_normal_metadata(repo_root, args.manifest)
    cases = topk_cases(
        method_distmats,
        baseline_rows,
        query_meta,
        gallery_meta,
        topk=args.topk,
        num_cases=args.num_cases,
    )

    payload = {
        "config": {
            "manifest": str(args.manifest),
            "baseline_name": args.baseline_name,
            "topk": args.topk,
            "num_cases": args.num_cases,
            "methods": [
                {"name": method["name"], "config": str(method["config"]), "weight": str(method["weight"])}
                for method in methods
            ],
        },
        "bucket_summary": bucket_summary,
        "topk_cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    tsv = args.out.with_suffix(".tsv")
    with tsv.open("w", encoding="utf-8") as handle:
        handle.write("split\tbucket_type\tbucket\tmethod\tnum_query\tmAP\tRank1\tmINP\n")
        for row in bucket_summary:
            handle.write(
                f"{row['split']}\t{row['bucket_type']}\t{row['bucket']}\t{row['method']}\t{row['num_query']}\t"
                f"{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}\n"
            )
    print(f"wrote {args.out}")
    print(f"wrote {tsv}")


if __name__ == "__main__":
    main()

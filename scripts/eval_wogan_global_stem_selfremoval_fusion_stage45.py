from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_self_removal_dual_expert_fusion import (
    _flatten_opts,
    compute_self_removal_metrics,
    euclidean_square,
    extract_features,
    fixed_fusion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse global Wogan and stem-crop checkpoints under self-removal.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--stem-manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--global-weight", type=Path, required=True)
    parser.add_argument("--stem-weight", type=Path, required=True)
    parser.add_argument("--global-opt", action="append", nargs="+", default=[])
    parser.add_argument("--stem-opt", action="append", nargs="+", default=[])
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--alphas", default="0.0,0.1,0.2,0.3,0.4,0.5,0.7,1.0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if args.cache_dir is None:
        args.cache_dir = args.out.parent / "feature_cache"
    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]

    global_payload = extract_features(
        args.repo_root,
        args.global_manifest,
        args.split,
        args.config_file,
        args.global_weight,
        args.pretrain,
        "rottrans",
        _flatten_opts(args.global_opt),
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "global",
    )
    stem_payload = extract_features(
        args.repo_root,
        args.stem_manifest,
        args.split,
        args.config_file,
        args.stem_weight,
        args.pretrain,
        "rottrans",
        _flatten_opts(args.stem_opt),
        args.batch_size,
        args.device_id,
        args.cache_dir,
        "stem",
    )

    pids = global_payload["pids"]
    if not np.array_equal(pids, stem_payload["pids"]):
        raise RuntimeError("global and stem manifests do not produce aligned pid order")

    global_dist = euclidean_square(global_payload["features"])
    stem_dist = euclidean_square(stem_payload["features"])

    rows = []
    for alpha in alphas:
        if abs(alpha) < 1e-12:
            dist = global_dist
            strategy = "global_alpha0.0"
        elif abs(alpha - 1.0) < 1e-12:
            dist = stem_dist
            strategy = "stem_alpha1.0"
        else:
            dist = fixed_fusion(global_dist, stem_dist, alpha)
            strategy = f"global_stem_a{alpha:.1f}"
        rows.append({"strategy": strategy, "alpha": alpha, **compute_self_removal_metrics(dist, pids)})

    result = {
        "config": {
            "global_manifest": str(args.global_manifest),
            "stem_manifest": str(args.stem_manifest),
            "global_weight": str(args.global_weight),
            "stem_weight": str(args.stem_weight),
            "alphas": alphas,
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("strategy\tmAP\tRank-1\tmINP")
    for row in rows:
        print(f"{row['strategy']}\t{row['mAP']*100:.2f}\t{row['rank1']*100:.2f}\t{row['mINP']*100:.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

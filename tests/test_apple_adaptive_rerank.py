import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_apple_adaptive_rerank import (
    _flatten_opts,
    _framework_root,
    apply_fixed_fusion,
    apply_query_gate,
    apply_topk_rerank,
    query_margin,
)


def test_fixed_fusion_interpolates_distance_matrices():
    base = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    aux = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)

    fused = apply_fixed_fusion(base, aux, alpha=0.25, normalize=False)

    assert np.allclose(fused, np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float32))


def test_query_gate_uses_auxiliary_rows_only_for_low_confidence_queries():
    base = np.array(
        [
            [0.10, 0.11, 0.90],
            [0.10, 0.80, 0.90],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.90, 0.10, 0.20],
            [0.90, 0.10, 0.20],
        ],
        dtype=np.float32,
    )

    fused, gated = apply_query_gate(base, aux, alpha=1.0, gate_fraction=0.5, normalize=False)

    assert np.array_equal(gated, np.array([True, False]))
    assert np.allclose(fused[0], aux[0])
    assert np.allclose(fused[1], base[1])
    assert query_margin(base)[0] < query_margin(base)[1]


def test_topk_rerank_only_reorders_candidates_inside_base_topk():
    base = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    aux = np.array([[0.3, 0.1, 0.2, 0.0]], dtype=np.float32)

    reranked = apply_topk_rerank(base, aux, alpha=1.0, topk=3, normalize=False)
    order = np.argsort(reranked, axis=1)[0]

    assert list(order[:3]) == [1, 2, 0]
    assert order[3] == 3


def test_framework_root_selects_rottrans_or_adafreq_tree():
    repo_root = Path("/repo")

    assert _framework_root(repo_root, "rottrans") == repo_root / "third_party" / "RotTrans"
    assert _framework_root(repo_root, "adafreq") == repo_root / "third_party" / "AdaFreq"


def test_flatten_opts_preserves_repeated_config_pairs():
    opts = [["MODEL.SIE_CAMERA", "False"], ["MODEL.SIE_VIEW", "False", "TEST.NECK_FEAT", "before"]]

    assert _flatten_opts(opts) == [
        "MODEL.SIE_CAMERA",
        "False",
        "MODEL.SIE_VIEW",
        "False",
        "TEST.NECK_FEAT",
        "before",
    ]

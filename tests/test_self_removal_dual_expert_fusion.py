import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_self_removal_dual_expert_fusion import apply_query_gate, apply_topk_rerank, self_removal_query_margin


def test_self_removal_query_margin_ignores_diagonal_self_match():
    dist = np.array(
        [
            [0.0, 0.10, 0.12],
            [0.80, 0.0, 0.90],
            [0.60, 0.20, 0.0],
        ],
        dtype=np.float32,
    )

    margins = self_removal_query_margin(dist)

    assert np.allclose(margins, np.array([0.02, 0.10, 0.40], dtype=np.float32))


def test_self_removal_query_gate_replaces_only_low_margin_rows():
    base = np.array(
        [
            [0.0, 0.10, 0.11],
            [0.80, 0.0, 0.90],
            [0.60, 0.20, 0.0],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.0, 0.90, 0.10],
            [0.10, 0.0, 0.90],
            [0.60, 0.20, 0.0],
        ],
        dtype=np.float32,
    )

    fused, gated = apply_query_gate(base, aux, alpha=1.0, gate_fraction=0.34)

    assert np.array_equal(gated, np.array([True, False, False]))
    expected_aux_row = (aux[0] - aux[0].min()) / (aux[0].max() - aux[0].min())
    assert np.allclose(fused[0], expected_aux_row)
    assert np.allclose(fused[1], base[1])
    assert np.allclose(fused[2], base[2])


def test_self_removal_topk_rerank_keeps_self_index_outside_candidate_ordering():
    base = np.array(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.2, 0.3],
            [0.2, 0.1, 0.0, 0.3],
            [0.3, 0.2, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.0, 0.3, 0.1, 0.2],
            [0.3, 0.0, 0.1, 0.2],
            [0.3, 0.1, 0.0, 0.2],
            [0.3, 0.2, 0.1, 0.0],
        ],
        dtype=np.float32,
    )

    reranked = apply_topk_rerank(base, aux, alpha=1.0, topk=2)
    order = np.argsort(reranked[0])

    assert order[0] == 0
    assert list(order[1:3]) == [2, 1]
    assert order[3] == 3

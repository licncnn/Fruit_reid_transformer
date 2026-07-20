import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_self_removal_learnable_dual_expert import (
    adaptive_fusion,
    build_query_features,
    fit_global_alpha,
    fit_query_alpha,
    predict_query_alpha,
)


def test_adaptive_fusion_uses_query_specific_alpha():
    base = np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.9], [0.9, 0.2, 0.0]], dtype=np.float32)
    aux = np.array([[0.0, 0.9, 0.2], [0.9, 0.0, 0.2], [0.2, 0.9, 0.0]], dtype=np.float32)

    fused = adaptive_fusion(base, aux, np.array([0.0, 0.5, 1.0], dtype=np.float32))

    assert np.allclose(fused[0], np.array([0.0, 0.22222222, 1.0], dtype=np.float32))
    assert np.allclose(fused[2], np.array([0.22222222, 1.0, 0.0], dtype=np.float32))


def test_global_alpha_learns_to_prefer_better_aux_expert():
    base = np.array(
        [
            [0.0, 0.9, 0.1, 0.8],
            [0.9, 0.0, 0.8, 0.1],
            [0.1, 0.8, 0.0, 0.9],
            [0.8, 0.1, 0.9, 0.0],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.0, 0.1, 0.9, 0.8],
            [0.1, 0.0, 0.8, 0.9],
            [0.9, 0.8, 0.0, 0.1],
            [0.8, 0.9, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    pids = np.array([0, 0, 1, 1], dtype=np.int64)

    model = fit_global_alpha(base, aux, pids, alpha_min=0.2, alpha_max=0.8, tau=0.05, steps=80, lr=0.05)

    assert model["alpha"] > 0.6


def test_query_alpha_can_be_predicted_after_fit():
    base = np.array(
        [
            [0.0, 0.1, 0.9, 0.8],
            [0.1, 0.0, 0.8, 0.9],
            [0.2, 0.8, 0.0, 0.9],
            [0.8, 0.2, 0.9, 0.0],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.0, 0.8, 0.2, 0.9],
            [0.8, 0.0, 0.9, 0.2],
            [0.9, 0.8, 0.0, 0.1],
            [0.8, 0.9, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    pids = np.array([0, 0, 1, 1], dtype=np.int64)
    features = build_query_features(base, aux, topk=2)

    model = fit_query_alpha(
        features,
        base,
        aux,
        pids,
        alpha_min=0.2,
        alpha_max=0.8,
        tau=0.05,
        steps=40,
        lr=0.05,
        l2=1e-3,
    )
    alpha = predict_query_alpha(features, model, alpha_min=0.2, alpha_max=0.8)

    assert alpha.shape == (4,)
    assert np.all(alpha >= 0.2)
    assert np.all(alpha <= 0.8)

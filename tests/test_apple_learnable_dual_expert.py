import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_apple_learnable_dual_expert import adaptive_fusion, fit_global_alpha_rect


def test_apple_adaptive_fusion_uses_query_specific_alpha():
    base = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    aux = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    fused = adaptive_fusion(base, aux, np.array([0.0, 1.0], dtype=np.float32))

    assert np.allclose(fused[0], np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(fused[1], np.array([0.0, 1.0], dtype=np.float32))


def test_apple_global_alpha_rect_prefers_better_aux_expert():
    base = np.array(
        [
            [0.9, 0.1, 0.7],
            [0.2, 0.8, 0.6],
        ],
        dtype=np.float32,
    )
    aux = np.array(
        [
            [0.1, 0.9, 0.8],
            [0.8, 0.2, 0.7],
        ],
        dtype=np.float32,
    )
    q_pids = np.array([0, 1], dtype=np.int64)
    g_pids = np.array([0, 1, 2], dtype=np.int64)

    model = fit_global_alpha_rect(
        base,
        aux,
        q_pids,
        g_pids,
        alpha_min=0.2,
        alpha_max=0.8,
        tau=0.05,
        steps=80,
        lr=0.05,
    )

    assert model["alpha"] > 0.6

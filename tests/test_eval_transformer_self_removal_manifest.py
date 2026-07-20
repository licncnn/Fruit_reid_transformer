import numpy as np
from yacs.config import CfgNode as CN

from scripts.eval_transformer_self_removal_manifest import build_eval_transform, compute_self_removal_metrics


def test_compute_self_removal_metrics_removes_only_query_itself():
    pids = [0, 0, 1, 1]
    distmat = np.array(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.2, 0.3],
            [0.3, 0.2, 0.0, 0.1],
            [0.3, 0.2, 0.1, 0.0],
        ],
        dtype=np.float32,
    )

    metrics = compute_self_removal_metrics(distmat, pids)

    assert metrics["valid_queries"] == 4.0
    assert metrics["rank1"] == 1.0
    assert metrics["mAP"] == 1.0
    assert metrics["mINP"] == 1.0


def test_compute_self_removal_metrics_keeps_harder_positive_for_minp():
    pids = [0, 0, 0, 1]
    distmat = np.array(
        [
            [0.0, 0.1, 0.4, 0.2],
            [0.1, 0.0, 0.4, 0.2],
            [0.4, 0.3, 0.0, 0.1],
            [0.2, 0.2, 0.1, 0.0],
        ],
        dtype=np.float32,
    )

    metrics = compute_self_removal_metrics(distmat, pids)

    assert metrics["valid_queries"] == 3.0
    assert 0.0 < metrics["mINP"] < 1.0


def test_build_eval_transform_supports_optional_rotation():
    cfg = CN()
    cfg.INPUT = CN()
    cfg.INPUT.SIZE_TEST = [256, 256]
    cfg.INPUT.PIXEL_MEAN = [0.5, 0.5, 0.5]
    cfg.INPUT.PIXEL_STD = [0.5, 0.5, 0.5]

    assert len(build_eval_transform(cfg, 0.0).transforms) == 3
    assert len(build_eval_transform(cfg, 20.0).transforms) == 4

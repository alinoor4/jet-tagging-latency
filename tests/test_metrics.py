"""Unit tests for src/metrics.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    CLASSES,
    aggregate_seed_results,
    compute_background_rejection,
    compute_classwise_ece,
    compute_ece,
    evaluate_predictions,
    softmax_np,
)


def test_softmax_numerical_stability() -> None:
    logits = np.array([[10000.0, 10001.0, 9999.0], [-10000.0, -10000.0, -10000.0]])
    probs = softmax_np(logits)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[1], [1 / 3, 1 / 3, 1 / 3])
    expected_0 = np.exp([0.0, 1.0, -1.0]) / np.exp([0.0, 1.0, -1.0]).sum()
    assert np.allclose(probs[0], expected_0)


def test_ece_perfectly_calibrated() -> None:
    # 10 samples at confidence 0.6: 6 correct, 4 wrong -> ECE == 0.0, gap == 0.0.
    y_true = np.array([0] * 6 + [1] * 4)
    probs = np.zeros((10, 5))
    probs[:, 0] = 0.6
    probs[:, 1] = 0.1
    probs[:, 2] = 0.1
    probs[:, 3] = 0.1
    probs[:, 4] = 0.1
    res = compute_ece(y_true, probs, n_bins=15)
    assert res["ece"] == pytest.approx(0.0, abs=1e-12)
    assert res["signed_overconfidence"] == pytest.approx(0.0, abs=1e-12)
    assert sum(b["count"] for b in res["bins"]) == len(y_true)


def test_ece_maximally_overconfident_wrong() -> None:
    y_true = np.array([0, 1, 2, 3, 4])
    probs = np.zeros((5, 5))
    probs[np.arange(5), (y_true + 1) % 5] = 1.0
    res = compute_ece(y_true, probs, n_bins=15)
    assert res["ece"] == pytest.approx(1.0, abs=1e-12)
    assert res["signed_overconfidence"] == pytest.approx(1.0, abs=1e-12)
    assert sum(b["count"] for b in res["bins"]) == len(y_true)


def test_ece_underconfident() -> None:
    # 100% accurate predictions with max probability 0.50 -> ECE == 0.50, gap == -0.50.
    y_true = np.zeros(10, dtype=int)
    probs = np.full((10, 5), 0.125)
    probs[:, 0] = 0.50
    res = compute_ece(y_true, probs, n_bins=15)
    assert res["ece"] == pytest.approx(0.50, abs=1e-12)
    assert res["signed_overconfidence"] == pytest.approx(-0.50, abs=1e-12)


def test_ece_boundary_zero_and_one_counted() -> None:
    y_true = np.array([0, 0])
    # Include exact 0.0 and 1.0 scores in classwise check and top-label bin coverage.
    probs = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    res = compute_ece(y_true, probs, n_bins=15)
    assert sum(b["count"] for b in res["bins"]) == 2
    cw = compute_classwise_ece(y_true, probs, classes=CLASSES, n_bins=15)
    assert set(cw.keys()) == set(CLASSES)
    # Class 0: p=[1.0, 0.0], y=[1, 1] -> sample 1 is 0 vs 1 (error 1.0), sample 0 is 1 vs 1 (error 0.0) -> ECE=0.5
    assert cw["g"]["classwise_ece"] == pytest.approx(0.5, abs=1e-12)
    assert cw["q"]["classwise_ece"] == pytest.approx(0.5, abs=1e-12)
    assert cw["t"]["classwise_ece"] == pytest.approx(0.0, abs=1e-12)


def test_background_rejection_analytical_and_random() -> None:
    rng = np.random.default_rng(0)
    # Analytical step case for class 0:
    # 100 positives with score 0.9, 100 negatives: 5 with score 0.95 (FPR=0.05 before TPR hits 0.50),
    # 95 with score 0.1.
    n_pos, n_neg = 100, 100
    y_true = np.array([0] * n_pos + [1] * n_neg)
    probs = np.zeros((n_pos + n_neg, 5))
    probs[:n_pos, 0] = 0.90
    probs[:n_pos, 1] = 0.10
    probs[n_pos : n_pos + 5, 0] = 0.95
    probs[n_pos : n_pos + 5, 1] = 0.05
    probs[n_pos + 5 :, 0] = 0.10
    probs[n_pos + 5 :, 1] = 0.90

    rej = compute_background_rejection(y_true, probs, signal_eff=0.50, classes=CLASSES)
    assert rej["g"]["fpr_at_50"] == pytest.approx(0.05, abs=1e-12)
    assert rej["g"]["bg_rejection_at_50"] == pytest.approx(20.0, abs=1e-9)

    # Random uninformative scores -> bg_rejection ~ 2.0, AUC ~ 0.5
    y_rand = rng.integers(0, 5, size=20000)
    p_rand = softmax_np(rng.normal(size=(20000, 5)))
    rej_rand = compute_background_rejection(y_rand, p_rand, signal_eff=0.50, classes=CLASSES)
    for cls in CLASSES:
        assert 1.85 <= rej_rand[cls]["bg_rejection_at_50"] <= 2.15
        assert 0.48 <= rej_rand[cls]["roc_auc"] <= 0.52


def test_evaluate_predictions_and_validation() -> None:
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    probs = np.full((10, 5), 0.05)
    probs[np.arange(10), y_true] = 0.80
    out = evaluate_predictions(y_true, probs)
    assert out["overall_accuracy"] == pytest.approx(1.0)
    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["nll"] == pytest.approx(-np.log(0.80), abs=1e-12)
    assert out["brier_score"] == pytest.approx((1 - 0.80) ** 2 + 4 * 0.05**2, abs=1e-12)
    assert out["calibration_overall"]["signed_overconfidence"] == pytest.approx(-0.20, abs=1e-12)
    assert len(out["confusion_matrix"]) == 5

    bad_probs = probs.copy()
    bad_probs[0, 0] = 0.99
    with pytest.raises(ValueError, match="sum to 1"):
        evaluate_predictions(y_true, bad_probs)


def test_aggregate_seed_results() -> None:
    base = evaluate_predictions(
        np.array([0, 1, 2, 3, 4]),
        np.eye(5),
    )
    m2 = evaluate_predictions(
        np.array([0, 1, 2, 3, 4]),
        np.array(
            [
                [0.8, 0.05, 0.05, 0.05, 0.05],
                [0.05, 0.8, 0.05, 0.05, 0.05],
                [0.05, 0.05, 0.8, 0.05, 0.05],
                [0.05, 0.05, 0.05, 0.8, 0.05],
                [0.8, 0.05, 0.05, 0.05, 0.05],  # wrong class 4
            ]
        ),
    )
    agg = aggregate_seed_results([base, m2])
    assert agg["n_seeds"] == 2
    assert agg["overall_accuracy"]["min"] == pytest.approx(0.8)
    assert agg["overall_accuracy"]["max"] == pytest.approx(1.0)
    assert agg["overall_accuracy"]["mean"] == pytest.approx(0.9)
    assert agg["overall_accuracy"]["median"] == pytest.approx(0.9)
    assert agg["overall_accuracy"]["std"] == pytest.approx(np.std([1.0, 0.8], ddof=1))
    assert set(agg["per_class_accuracy"].keys()) == set(CLASSES)

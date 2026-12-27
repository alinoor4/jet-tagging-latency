"""Evaluation metrics for multi-class jet tagging and calibration analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

CLASSES: list[str] = ["g", "q", "t", "w", "z"]
N_BINS: int = 15


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax over logits."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits array, got shape {logits.shape}")
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)


def _bin_calibration(
    targets: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = N_BINS,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute equal-width ECE and per-bin statistics for binary targets vs scores.

    Bin 0 is [0, edge_1] (inclusive on both ends); subsequent bins are (edge_m, edge_{m+1}].
    """
    n = len(targets)
    if n == 0:
        return 0.0, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float | int]] = []
    for m in range(n_bins):
        low = float(edges[m])
        high = float(edges[m + 1])
        if m == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(targets[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
        bins.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )
    return float(ece), bins


def _validate_inputs(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D y_true, got shape {y_arr.shape}")
    if p_arr.shape != (len(y_arr), len(classes)):
        raise ValueError(
            f"Expected probs shape {(len(y_arr), len(classes))}, got {p_arr.shape}"
        )
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("probs contains non-finite values")
    if np.any(p_arr < -1e-6) or np.any(p_arr > 1.0 + 1e-6):
        raise ValueError("probs must lie in [0, 1]")
    row_sums = p_arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(f"probs rows must sum to 1 (max deviation {max_err:.2e})")
    p_arr = np.clip(p_arr, 0.0, 1.0)
    if np.any(y_arr < 0) or np.any(y_arr >= len(classes)):
        raise ValueError(f"y_true entries must lie in [0, {len(classes) - 1}]")
    return y_arr, p_arr


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = N_BINS,
) -> dict[str, Any]:
    """Compute top-label Expected Calibration Error (ECE) and signed overconfidence.

    Positive `signed_overconfidence` (mean_confidence - accuracy) indicates overconfidence;
    negative indicates underconfidence.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or len(y_arr) != p_arr.shape[0]:
        raise ValueError("Mismatched shapes between y_true and probs")
    p_arr = np.clip(p_arr, 0.0, 1.0)
    conf = p_arr.max(axis=1)
    preds = p_arr.argmax(axis=1)
    correct = (preds == y_arr).astype(np.float64)

    ece, bins = _bin_calibration(correct, conf, n_bins=n_bins)
    mean_conf = float(conf.mean())
    accuracy = float(correct.mean())
    return {
        "n_bins": int(n_bins),
        "ece": ece,
        "signed_overconfidence": float(mean_conf - accuracy),
        "mean_confidence": mean_conf,
        "accuracy": accuracy,
        "bins": bins,
    }


def compute_classwise_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str] = CLASSES,
    n_bins: int = N_BINS,
) -> dict[str, dict[str, Any]]:
    """Compute 15-bin calibration metrics per jet type.

    For each class c we report:
      - `classwise_ece`: one-vs-rest ECE comparing P(y=c|x) against 1[y=c] over all N samples.
      - `subset_ece`: top-label ECE restricted to true-class-c jets.
      - `signed_gap_true`: mean max-confidence minus accuracy on true-class-c jets.
      - `signed_gap_pred`: mean max-confidence minus precision on predicted-class-c jets.
    """
    y_arr, p_arr = _validate_inputs(y_true, probs, classes)
    conf = p_arr.max(axis=1)
    preds = p_arr.argmax(axis=1)

    out: dict[str, dict[str, Any]] = {}
    for c, cls in enumerate(classes):
        y_bin = (y_arr == c).astype(np.float64)
        p_c = p_arr[:, c]
        cw_ece, _ = _bin_calibration(y_bin, p_c, n_bins=n_bins)

        mask_true = y_arr == c
        if mask_true.any():
            acc_c = float((preds[mask_true] == c).mean())
            mean_max_conf_c = float(conf[mask_true].mean())
            mean_true_prob_c = float(p_c[mask_true].mean())
            subset_ece_c, _ = _bin_calibration(
                (preds[mask_true] == c).astype(np.float64),
                conf[mask_true],
                n_bins=n_bins,
            )
            gap_true_c = float(mean_max_conf_c - acc_c)
            n_true = int(mask_true.sum())
        else:
            acc_c = 0.0
            mean_max_conf_c = 0.0
            mean_true_prob_c = 0.0
            subset_ece_c = 0.0
            gap_true_c = 0.0
            n_true = 0

        mask_pred = preds == c
        if mask_pred.any():
            precision_c = float((y_arr[mask_pred] == c).mean())
            mean_pred_conf_c = float(conf[mask_pred].mean())
            gap_pred_c = float(mean_pred_conf_c - precision_c)
            n_pred = int(mask_pred.sum())
        else:
            precision_c = 0.0
            mean_pred_conf_c = 0.0
            gap_pred_c = 0.0
            n_pred = 0

        out[cls] = {
            "classwise_ece": cw_ece,
            "subset_ece": subset_ece_c,
            "accuracy": acc_c,
            "mean_max_confidence": mean_max_conf_c,
            "mean_true_class_prob": mean_true_prob_c,
            "signed_gap_true": gap_true_c,
            "precision": precision_c,
            "mean_pred_confidence": mean_pred_conf_c,
            "signed_gap_pred": gap_pred_c,
            "n_true": n_true,
            "n_pred": n_pred,
        }
    return out


def compute_background_rejection(
    y_true: np.ndarray,
    probs: np.ndarray,
    signal_eff: float = 0.50,
    classes: list[str] = CLASSES,
) -> dict[str, dict[str, float]]:
    """Compute one-vs-rest background rejection (1 / FPR) at fixed signal efficiency."""
    y_arr, p_arr = _validate_inputs(y_true, probs, classes)
    out: dict[str, dict[str, float]] = {}
    for c, cls in enumerate(classes):
        y_bin = (y_arr == c).astype(np.int64)
        scores = p_arr[:, c]
        fpr, tpr, _ = roc_curve(y_bin, scores)
        auc = float(roc_auc_score(y_bin, scores))
        fpr_at_eff = float(np.interp(signal_eff, tpr, fpr))
        bg_rej = float(1.0 / fpr_at_eff) if fpr_at_eff > 0.0 else float("inf")
        out[cls] = {
            "signal_eff": float(signal_eff),
            "fpr_at_50": fpr_at_eff,
            "bg_rejection_at_50": bg_rej,
            "roc_auc": auc,
        }
    return out


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str] = CLASSES,
    n_bins: int = N_BINS,
) -> dict[str, Any]:
    """Compute the complete accuracy, rejection, and calibration evaluation bundle."""
    y_arr, p_arr = _validate_inputs(y_true, probs, classes)
    preds = p_arr.argmax(axis=1)
    overall_acc = float((preds == y_arr).mean())
    macro_f1 = float(f1_score(y_arr, preds, average="macro"))

    eps = 1e-12
    true_probs = np.clip(p_arr[np.arange(len(y_arr)), y_arr], eps, 1.0)
    nll = float(-np.log(true_probs).mean())

    one_hot = np.zeros_like(p_arr)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0
    brier = float(np.sum((p_arr - one_hot) ** 2, axis=1).mean())

    cm = confusion_matrix(y_arr, preds, labels=list(range(len(classes))))
    per_class_acc = {
        cls: float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0
        for c, cls in enumerate(classes)
    }

    return {
        "overall_accuracy": overall_acc,
        "macro_f1": macro_f1,
        "nll": nll,
        "brier_score": brier,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.astype(int).tolist(),
        "calibration_overall": compute_ece(y_arr, p_arr, n_bins=n_bins),
        "calibration_by_class": compute_classwise_ece(
            y_arr, p_arr, classes=classes, n_bins=n_bins
        ),
        "background_rejection": compute_background_rejection(
            y_arr, p_arr, signal_eff=0.50, classes=classes
        ),
    }


def _stats(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) > 1 and np.all(np.isfinite(arr)):
        std = float(arr.std(ddof=1))
    else:
        std = 0.0 if len(arr) <= 1 else float("nan")
    return {
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "n_seeds": int(len(arr)),
    }


def aggregate_seed_results(
    seed_metrics_list: list[dict[str, Any]],
    classes: list[str] = CLASSES,
) -> dict[str, Any]:
    """Aggregate per-seed evaluation dictionaries into mean/std/min/max/median."""
    if not seed_metrics_list:
        raise ValueError("seed_metrics_list must not be empty")

    agg: dict[str, Any] = {
        "n_seeds": len(seed_metrics_list),
        "overall_accuracy": _stats([m["overall_accuracy"] for m in seed_metrics_list]),
        "macro_f1": _stats([m["macro_f1"] for m in seed_metrics_list]),
        "nll": _stats([m["nll"] for m in seed_metrics_list]),
        "brier_score": _stats([m["brier_score"] for m in seed_metrics_list]),
        "ece": _stats([m["calibration_overall"]["ece"] for m in seed_metrics_list]),
        "signed_overconfidence": _stats(
            [m["calibration_overall"]["signed_overconfidence"] for m in seed_metrics_list]
        ),
        "mean_confidence": _stats(
            [m["calibration_overall"]["mean_confidence"] for m in seed_metrics_list]
        ),
        "per_class_accuracy": {
            cls: _stats([m["per_class_accuracy"][cls] for m in seed_metrics_list])
            for cls in classes
        },
        "bg_rejection_at_50": {
            cls: _stats(
                [m["background_rejection"][cls]["bg_rejection_at_50"] for m in seed_metrics_list]
            )
            for cls in classes
        },
        "roc_auc": {
            cls: _stats([m["background_rejection"][cls]["roc_auc"] for m in seed_metrics_list])
            for cls in classes
        },
        "classwise_ece": {
            cls: _stats(
                [m["calibration_by_class"][cls]["classwise_ece"] for m in seed_metrics_list]
            )
            for cls in classes
        },
        "subset_ece": {
            cls: _stats(
                [m["calibration_by_class"][cls]["subset_ece"] for m in seed_metrics_list]
            )
            for cls in classes
        },
        "signed_gap_true": {
            cls: _stats(
                [m["calibration_by_class"][cls]["signed_gap_true"] for m in seed_metrics_list]
            )
            for cls in classes
        },
        "signed_gap_pred": {
            cls: _stats(
                [m["calibration_by_class"][cls]["signed_gap_pred"] for m in seed_metrics_list]
            )
            for cls in classes
        },
    }
    return agg

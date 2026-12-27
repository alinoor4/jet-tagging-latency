"""Split-integrity and leakage checks (skipped when dataset cache is absent)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data import PARQUET_PATH, SCALER_PATH, SPLITS_PATH, SUMMARY_PATH, load_splits
from src.metrics import CLASSES

HAS_DATA = PARQUET_PATH.exists() and SPLITS_PATH.exists() and SCALER_PATH.exists()


@pytest.mark.skipif(not HAS_DATA, reason="Dataset not downloaded yet")
def test_splits_disjoint_stratified_and_scaled_on_train_only() -> None:
    data = load_splits()
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]

    assert len(train_idx) == 581000
    assert len(val_idx) == 124500
    assert len(test_idx) == 124500

    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    assert len(np.intersect1d(val_idx, test_idx)) == 0

    # Train split must have ~zero mean and ~unit std after StandardScaler.
    assert np.allclose(data["X_train"].mean(axis=0), 0.0, atol=1e-3)
    assert np.allclose(data["X_train"].std(axis=0), 1.0, atol=1e-3)

    # All 5 classes must be balanced across splits (70/15/15).
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["scaler_fit_on"] == "train_only"
    assert summary["classes"] == CLASSES
    for cls in CLASSES:
        tot = summary["class_counts"]["total"][cls]
        assert abs(summary["class_counts"]["train"][cls] / tot - 0.70) < 0.001
        assert abs(summary["class_counts"]["val"][cls] / tot - 0.15) < 0.001
        assert abs(summary["class_counts"]["test"][cls] / tot - 0.15) < 0.001

"""Dataset download, Parquet caching, stratified splits, and train-only scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.metrics import CLASSES

DATA_ID = 42468
SPLIT_SEED = 42
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
PARQUET_PATH = DATA_DIR / "jets.parquet"
SCALER_PATH = DATA_DIR / "scaler.npz"
SPLITS_PATH = RESULTS_DIR / "split_indices.npz"
SUMMARY_PATH = RESULTS_DIR / "dataset_summary.json"


def download_and_save_parquet(force: bool = False) -> pd.DataFrame:
    """Load OpenML 42468 (hls4ml_lhc_jets_hlf) and cache it as Parquet."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if PARQUET_PATH.exists() and not force:
        df = pd.read_parquet(PARQUET_PATH)
        print(f"[data] Loaded cached {PARQUET_PATH} with shape {df.shape}")
        return df

    print(f"[data] Fetching OpenML dataset id={DATA_ID} ...")
    bunch = fetch_openml(data_id=DATA_ID, as_frame=True, parser="auto")
    X = bunch.data.copy()
    y = bunch.target.astype(str).rename("class")

    for col in X.columns:
        X[col] = X[col].astype(np.float32)

    df = pd.concat([X, y], axis=1)
    if df.shape != (830000, 17):
        raise RuntimeError(f"Unexpected dataset shape: {df.shape}, expected (830000, 17)")
    if df.isna().any().any():
        raise RuntimeError("Dataset contains unexpected NaN values")
    observed_classes = sorted(df["class"].unique().tolist())
    if observed_classes != CLASSES:
        raise RuntimeError(f"Unexpected classes: {observed_classes}, expected {CLASSES}")

    df.to_parquet(PARQUET_PATH, index=False, engine="pyarrow")
    print(f"[data] Saved {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / 1e6:.2f} MB)")
    return df


def create_and_save_splits(df: pd.DataFrame, force: bool = False) -> dict[str, Any]:
    """Create stratified 70/15/15 row-index splits and fit StandardScaler on train only."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = [c for c in df.columns if c != "class"]
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y = df["class"].astype(str).map(class_to_idx).to_numpy(dtype=np.int64)
    X = df[feature_names].to_numpy(dtype=np.float32)

    if SPLITS_PATH.exists() and SCALER_PATH.exists() and SUMMARY_PATH.exists() and not force:
        with open(SUMMARY_PATH, encoding="utf-8") as f:
            summary = json.load(f)
        print(f"[data] Loaded cached splits from {SPLITS_PATH} and scaler from {SCALER_PATH}")
        return summary

    idx = np.arange(len(df), dtype=np.int32)
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=SPLIT_SEED
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=SPLIT_SEED
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    # Strict disjointness check
    assert len(set(train_idx).intersection(val_idx)) == 0
    assert len(set(train_idx).intersection(test_idx)) == 0
    assert len(set(val_idx).intersection(test_idx)) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

    np.savez_compressed(
        SPLITS_PATH,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    # Fit scaler STRICTLY on training rows only
    scaler = StandardScaler()
    scaler.fit(X[train_idx].astype(np.float64))
    np.savez(
        SCALER_PATH,
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
    )

    def _counts(indices: np.ndarray) -> dict[str, int]:
        ys = y[indices]
        return {cls: int((ys == i).sum()) for i, cls in enumerate(CLASSES)}

    summary = {
        "openml_data_id": DATA_ID,
        "dataset_name": "hls4ml_lhc_jets_hlf",
        "n_rows": int(len(df)),
        "n_features": int(len(feature_names)),
        "feature_names": feature_names,
        "classes": CLASSES,
        "split_seed": SPLIT_SEED,
        "split_fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "class_counts": {
            "total": _counts(idx),
            "train": _counts(train_idx),
            "val": _counts(val_idx),
            "test": _counts(test_idx),
        },
        "scaler_fit_on": "train_only",
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[data] Splits saved: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )
    return summary


def load_splits() -> dict[str, Any]:
    """Load cached Parquet data, saved splits, and train-fitted StandardScaler."""
    if not (PARQUET_PATH.exists() and SPLITS_PATH.exists() and SCALER_PATH.exists()):
        raise FileNotFoundError(
            "Dataset cache missing. Run `python -m src.data` first."
        )
    df = pd.read_parquet(PARQUET_PATH)
    feature_names = [c for c in df.columns if c != "class"]
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    X_all = df[feature_names].to_numpy(dtype=np.float32, copy=True)
    y_all = df["class"].astype(str).map(class_to_idx).to_numpy(dtype=np.int64)

    splits = np.load(SPLITS_PATH)
    scaler = np.load(SCALER_PATH)
    mean = scaler["mean"].astype(np.float32)
    scale = scaler["scale"].astype(np.float32)

    X_all -= mean
    X_all /= scale
    X_scaled = X_all

    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]
    return {
        "X_train": np.ascontiguousarray(X_scaled[train_idx]),
        "y_train": np.ascontiguousarray(y_all[train_idx]),
        "X_val": np.ascontiguousarray(X_scaled[val_idx]),
        "y_val": np.ascontiguousarray(y_all[val_idx]),
        "X_test": np.ascontiguousarray(X_scaled[test_idx]),
        "y_test": np.ascontiguousarray(y_all[test_idx]),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "feature_names": feature_names,
        "classes": CLASSES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare OpenML 42468 jet data.")
    parser.add_argument("--force", action="store_true", help="Re-download and regenerate splits.")
    args = parser.parse_args()

    df = download_and_save_parquet(force=args.force)
    summary = create_and_save_splits(df, force=args.force)
    print(f"[data] Ready: {summary['n_rows']} jets, {summary['n_features']} features, classes={summary['classes']}")


if __name__ == "__main__":
    main()

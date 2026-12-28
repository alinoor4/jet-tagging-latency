#!/usr/bin/env bash
set -euo pipefail

# Rebuild every metric JSON and chart from a fresh clone.
# Usage: ./scripts/run_all.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    echo "[run_all] Creating Python 3.11 virtual environment with uv..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.11 .venv
        if [ -x ".venv/Scripts/python.exe" ]; then
            PYTHON=".venv/Scripts/python.exe"
        else
            PYTHON=".venv/bin/python"
        fi
        uv pip install --python "$PYTHON" --extra-index-url https://download.pytorch.org/whl/cpu \
            numpy "pandas>=2.1" "pyarrow>=14.0" "scikit-learn>=1.4" "scipy>=1.11" \
            "torch>=2.2" "onnx>=1.15" "onnxruntime>=1.17" "matplotlib>=3.8" "joblib>=1.3" "pytest>=8.0"
        uv pip install --python "$PYTHON" "pquant-ml[torch]" || uv pip install --python "$PYTHON" "brevitas>=0.10"
    else
        echo "[run_all] ERROR: Neither .venv nor uv found. Install uv or create .venv first." >&2
        exit 1
    fi
fi

echo "[run_all] Using Python: $PYTHON"

echo "[run_all] 1/7 Running unit tests..."
"$PYTHON" -m pytest -v

echo "[run_all] 2/7 Preparing OpenML 42468 Parquet cache & stratified splits..."
"$PYTHON" -m src.data

echo "[run_all] 3/7 Training baselines (LogReg, HistGBDT) and 3 MLPs across 5 seeds..."
"$PYTHON" -m src.train

echo "[run_all] 4/7 Running ONNX PTQ, iterative pruning (50/75/90%), and QAT (8/6/4-bit)..."
"$PYTHON" -m src.compress

echo "[run_all] 5/7 Running single-thread CPU timing benchmarks..."
"$PYTHON" -m src.timing

echo "[run_all] 6/7 Building summary JSON and publication charts..."
"$PYTHON" -m src.plots

echo "[run_all] 7/7 Exporting the smallest network for the web page..."
"$PYTHON" -m src.demo

echo "[run_all] Done! Results written to results/*.json and results/*.png"

"""Single-thread CPU ONNX Runtime latency benchmark (single-jet and batch-1024)."""

from __future__ import annotations

import os

# Enforce single-thread BLAS/OpenMP before importing NumPy/ONNXRuntime.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from src.data import load_splits

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def detect_cpu_name() -> str:
    """Detect the exact CPU marketing string across Windows, Linux, and macOS."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if value and str(value).strip():
                return str(value).strip()
        except OSError:
            pass
    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys_name == "Darwin":
        import subprocess

        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine() or "unknown CPU"


def make_single_thread_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def benchmark_model(
    onnx_path: Path,
    X_test: np.ndarray,
    n_single: int = 10000,
    warmup_single: int = 500,
    n_batches: int = 1000,
    warmup_batches: int = 50,
    batch_size: int = 1024,
) -> dict[str, Any]:
    sess = make_single_thread_session(onnx_path)
    input_name = sess.get_inputs()[0].name

    # Pre-allocate contiguous slices to exclude indexing/copy overhead from measurements.
    single_inputs = [
        np.ascontiguousarray(X_test[i : i + 1], dtype=np.float32)
        for i in range(n_single)
    ]
    for i in range(warmup_single):
        sess.run(None, {input_name: single_inputs[i % n_single]})

    single_ns = np.empty(n_single, dtype=np.float64)
    for i in range(n_single):
        inp = single_inputs[i]
        t0 = time.perf_counter_ns()
        sess.run(None, {input_name: inp})
        single_ns[i] = time.perf_counter_ns() - t0
    single_us = single_ns / 1e3

    max_batch_start = len(X_test) - batch_size
    stride = max(1, max_batch_start // max(1, n_batches - 1))
    batch_inputs = [
        np.ascontiguousarray(
            X_test[(i * stride) % max_batch_start : ((i * stride) % max_batch_start) + batch_size],
            dtype=np.float32,
        )
        for i in range(n_batches)
    ]
    for i in range(warmup_batches):
        sess.run(None, {input_name: batch_inputs[i % n_batches]})

    batch_ns = np.empty(n_batches, dtype=np.float64)
    for i in range(n_batches):
        inp = batch_inputs[i]
        t0 = time.perf_counter_ns()
        sess.run(None, {input_name: inp})
        batch_ns[i] = time.perf_counter_ns() - t0
    batch_ms = batch_ns / 1e6

    med_batch_ms = float(np.median(batch_ms))
    return {
        "onnx_file": str(onnx_path.as_posix()),
        "disk_size_kb": float(onnx_path.stat().st_size / 1024.0),
        "single_jet": {
            "n_runs": int(n_single),
            "warmup": int(warmup_single),
            "median_us": float(np.median(single_us)),
            "p95_us": float(np.percentile(single_us, 95)),
            "p99_us": float(np.percentile(single_us, 99)),
            "mean_us": float(np.mean(single_us)),
        },
        "batch_1024": {
            "batch_size": int(batch_size),
            "n_runs": int(n_batches),
            "warmup": int(warmup_batches),
            "median_ms": med_batch_ms,
            "p95_ms": float(np.percentile(batch_ms, 95)),
            "p99_ms": float(np.percentile(batch_ms, 99)),
            "mean_ms": float(np.mean(batch_ms)),
            "per_jet_median_us": float((med_batch_ms * 1000.0) / batch_size),
            "throughput_jets_per_s": float(batch_size / (med_batch_ms / 1000.0)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark single-thread ONNX CPU latency.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-single", type=int, default=10000)
    parser.add_argument("--n-batches", type=int, default=1000)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_splits()
    X_test = data["X_test"]
    cpu_name = detect_cpu_name()

    candidates = [
        ("mlp_64_32_32_fp32", MODELS_DIR / f"mlp_64_32_32_seed{args.seed}_fp32.onnx"),
        ("mlp_64_32_32_int8", MODELS_DIR / f"mlp_64_32_32_seed{args.seed}_int8.onnx"),
        ("mlp_32_16_16_fp32", MODELS_DIR / f"mlp_32_16_16_seed{args.seed}_fp32.onnx"),
        ("mlp_16_8_8_fp32", MODELS_DIR / f"mlp_16_8_8_seed{args.seed}_fp32.onnx"),
    ]

    benchmarks: dict[str, Any] = {}
    print(f"[timing] CPU: {cpu_name} | ORT: {ort.__version__} | threads: 1")
    for key, path in candidates:
        if not path.exists():
            print(f"  [timing] Skipping missing {path}")
            continue
        res = benchmark_model(
            path,
            X_test,
            n_single=args.n_single,
            n_batches=args.n_batches,
        )
        benchmarks[key] = res
        print(
            f"  [{key}] single p50={res['single_jet']['median_us']:.2f} us "
            f"(p95={res['single_jet']['p95_us']:.2f} us) | "
            f"batch-1024 p50={res['batch_1024']['median_ms']:.4f} ms "
            f"(p95={res['batch_1024']['p95_ms']:.4f} ms, "
            f"{res['batch_1024']['throughput_jets_per_s']:,.0f} jets/s)"
        )

    out = {
        "cpu_name": cpu_name,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "num_threads": 1,
        "execution_mode": "ORT_SEQUENTIAL",
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "seed": args.seed,
        "caveat": (
            "CPU single-thread ONNX Runtime latency is a stand-in for real LHC Level-1 trigger "
            "FPGA hardware (e.g. hls4ml/da4ml); single-jet timing is dominated by Python/ORT "
            "dispatch overhead for a ~4,400-parameter MLP."
        ),
        "models": benchmarks,
    }
    out_path = RESULTS_DIR / "timing.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[timing] Saved {out_path}")


if __name__ == "__main__":
    main()

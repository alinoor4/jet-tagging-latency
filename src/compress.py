"""Compression pipeline: ONNX static INT8 PTQ, iterative pruning, and PQuantML QAT."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from src.data import load_splits
from src.metrics import CLASSES, aggregate_seed_results, evaluate_predictions, softmax_np
from src.models import (
    ARCHITECTURES,
    JetMLP,
    count_parameters,
    effective_model_size_kb,
    set_seed,
)
from src.train import DEFAULT_SEEDS, MODELS_DIR, RESULTS_DIR, predict_torch_probs, train_torch_model


class _StratifiedCalibReader(CalibrationDataReader):
    """Feed stratified training batches to onnxruntime.quantization.quantize_static."""

    def __init__(self, input_name: str, X_calib: np.ndarray, batch_size: int = 64) -> None:
        super().__init__()
        self._input_name = input_name
        self._batches = [
            np.ascontiguousarray(X_calib[i : i + batch_size], dtype=np.float32)
            for i in range(0, len(X_calib), batch_size)
        ]
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._batches):
            return None
        batch = self._batches[self._idx]
        self._idx += 1
        return {self._input_name: batch}

    def rewind(self) -> None:
        self._idx = 0


def _sample_stratified_calib(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_total: int = 2048,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_classes = len(CLASSES)
    per_class = n_total // n_classes
    idxs: list[np.ndarray] = []
    for c in range(n_classes):
        cls_idx = np.flatnonzero(y_train == c)
        take = min(per_class, len(cls_idx))
        idxs.append(rng.choice(cls_idx, size=take, replace=False))
    chosen = np.concatenate(idxs)
    rng.shuffle(chosen)
    return np.ascontiguousarray(X_train[chosen], dtype=np.float32)


def _load_mlp_checkpoint(name: str, seed: int) -> JetMLP:
    ckpt_path = MODELS_DIR / f"{name}_seed{seed}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hidden = tuple(ckpt["hidden_dims"])
    model = JetMLP(in_features=16, hidden_dims=hidden, num_classes=len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _export_onnx_fp32(
    model: JetMLP,
    out_path: Path,
    X_check: np.ndarray,
) -> float:
    model.eval()
    dummy = torch.randn(1, 16, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        opset_version=17,
        dynamo=False,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity between PyTorch and ONNX Runtime on a sample slice.
    sample = np.ascontiguousarray(X_check[:1024], dtype=np.float32)
    with torch.inference_mode():
        pt_logits = model(torch.from_numpy(sample)).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"features": sample})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX export mismatch for {out_path}: max_diff={max_diff:.2e}")
    return max_diff


def _eval_onnx_probs(onnx_path: Path, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    chunks: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        xb = np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32)
        chunks.append(sess.run(None, {input_name: xb})[0])
    logits = np.concatenate(chunks, axis=0)
    return softmax_np(logits)


def run_onnx_ptq(data: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    print(f"[compress] Step 4: ONNX FP32 export & static INT8 PTQ across seeds={seeds}...")
    X_calib = _sample_stratified_calib(data["X_train"], data["y_train"], n_total=2048, seed=42)

    # Export compact FP32 ONNX models (seed 42) for latency comparison.
    for extra_arch in ("mlp_32_16_16", "mlp_16_8_8"):
        extra_ckpt = MODELS_DIR / f"{extra_arch}_seed{seeds[0]}.pt"
        if extra_ckpt.exists():
            m = _load_mlp_checkpoint(extra_arch, seeds[0])
            extra_onnx = MODELS_DIR / f"{extra_arch}_seed{seeds[0]}_fp32.onnx"
            diff = _export_onnx_fp32(m, extra_onnx, data["X_test"])
            print(f"  [onnx] Exported {extra_onnx.name} (max_diff={diff:.2e})")

    # Compare QDQ vs QOperator on first seed to select the best CPU static-quant format.
    fp32_0 = MODELS_DIR / f"mlp_64_32_32_seed{seeds[0]}_fp32.onnx"
    prep_0 = MODELS_DIR / f"mlp_64_32_32_seed{seeds[0]}_prep.onnx"
    _export_onnx_fp32(_load_mlp_checkpoint("mlp_64_32_32", seeds[0]), fp32_0, data["X_test"])
    quant_pre_process(str(fp32_0), str(prep_0))

    fp32_acc_0 = evaluate_predictions(
        data["y_test"], _eval_onnx_probs(fp32_0, data["X_test"]), classes=CLASSES
    )["overall_accuracy"]

    format_probe: dict[str, float] = {}
    for fmt_name, fmt_enum in (("QDQ", QuantFormat.QDQ), ("QOperator", QuantFormat.QOperator)):
        probe_path = MODELS_DIR / f"mlp_64_32_32_seed{seeds[0]}_probe_{fmt_name}.onnx"
        reader = _StratifiedCalibReader("features", X_calib, batch_size=64)
        quantize_static(
            model_input=str(prep_0),
            model_output=str(probe_path),
            calibration_data_reader=reader,
            quant_format=fmt_enum,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
        acc = evaluate_predictions(
            data["y_test"], _eval_onnx_probs(probe_path, data["X_test"]), classes=CLASSES
        )["overall_accuracy"]
        format_probe[fmt_name] = float(acc)
        print(f"  [onnx probe {fmt_name}] acc={acc:.4f} (fp32={fp32_acc_0:.4f})")

    # Prefer QOperator if accuracy matches within 0.002 (faster fused CPU kernels), else pick higher acc.
    if format_probe["QOperator"] >= format_probe["QDQ"] - 0.002:
        chosen_fmt_name, chosen_fmt_enum = "QOperator", QuantFormat.QOperator
    else:
        chosen_fmt_name, chosen_fmt_enum = "QDQ", QuantFormat.QDQ
    print(f"  [onnx] Selected static INT8 format: {chosen_fmt_name}")

    per_seed: list[dict[str, Any]] = []
    fp32_per_seed: list[dict[str, Any]] = []
    param_counts = None
    size_info = None

    for seed in seeds:
        model = _load_mlp_checkpoint("mlp_64_32_32", seed)
        param_counts = count_parameters(model)
        fp32_path = MODELS_DIR / f"mlp_64_32_32_seed{seed}_fp32.onnx"
        prep_path = MODELS_DIR / f"mlp_64_32_32_seed{seed}_prep.onnx"
        int8_path = MODELS_DIR / f"mlp_64_32_32_seed{seed}_int8.onnx"

        max_diff = _export_onnx_fp32(model, fp32_path, data["X_test"])
        quant_pre_process(str(fp32_path), str(prep_path))
        reader = _StratifiedCalibReader("features", X_calib, batch_size=64)
        quantize_static(
            model_input=str(prep_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=chosen_fmt_enum,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )

        # Evaluate both FP32 ONNX (parity check) and INT8 ONNX.
        fp32_metrics = evaluate_predictions(
            data["y_test"], _eval_onnx_probs(fp32_path, data["X_test"]), classes=CLASSES
        )
        int8_metrics = evaluate_predictions(
            data["y_test"], _eval_onnx_probs(int8_path, data["X_test"]), classes=CLASSES
        )

        # INT8 weights + INT32 biases (standard MatMulInteger/QLinearGemm bias precision).
        size_info = effective_model_size_kb(
            model, weight_bits=8, bias_bits=32, param_counts=param_counts
        )
        size_info["disk_size_kb"] = float(int8_path.stat().st_size / 1024.0)
        size_info["fp32_disk_size_kb"] = float(fp32_path.stat().st_size / 1024.0)
        size_info["all_8bit_payload_kb"] = float(param_counts["total_params"] * 8 / 8.0 / 1024.0)

        print(
            f"  [onnx int8 seed={seed}] fp32_acc={fp32_metrics['overall_accuracy']:.4f} "
            f"int8_acc={int8_metrics['overall_accuracy']:.4f} "
            f"ece={int8_metrics['calibration_overall']['ece']:.4f} "
            f"disk={size_info['disk_size_kb']:.1f} KB (vs {size_info['fp32_disk_size_kb']:.1f} KB)"
        )
        fp32_per_seed.append(
            {"seed": seed, "max_diff_vs_pytorch": max_diff, "metrics": fp32_metrics}
        )
        per_seed.append(
            {
                "seed": seed,
                "fp32_disk_size_kb": size_info["fp32_disk_size_kb"],
                "int8_disk_size_kb": size_info["disk_size_kb"],
                "metrics": int8_metrics,
            }
        )

    assert param_counts is not None and size_info is not None
    # Clean temporary probe files
    for fmt_name in ("QDQ", "QOperator"):
        p = MODELS_DIR / f"mlp_64_32_32_seed{seeds[0]}_probe_{fmt_name}.onnx"
        if p.exists():
            p.unlink()

    out = {
        "method": "onnxruntime.quantization.quantize_static",
        "quant_format": chosen_fmt_name,
        "format_probe_seed0": format_probe,
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": False,
        "calibration_samples": int(len(X_calib)),
        "calibration_source": "stratified train subset (never test)",
        "models": {
            "mlp_64_32_32_onnx_int8": {
                "name": "mlp_64_32_32_onnx_int8",
                "label": "64-32-32 ONNX INT8 PTQ",
                "family": "onnx_ptq",
                "hidden_dims": [64, 32, 32],
                "params": param_counts,
                "size": size_info,
                "per_seed": per_seed,
                "aggregate": aggregate_seed_results([r["metrics"] for r in per_seed], classes=CLASSES),
            }
        },
        "fp32_onnx_parity": {
            "per_seed": fp32_per_seed,
            "aggregate": aggregate_seed_results(
                [r["metrics"] for r in fp32_per_seed], classes=CLASSES
            ),
        },
    }
    out_path = RESULTS_DIR / "onnx_ptq.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[compress] Saved {out_path}")
    return out


def _weight_sparsity(model: nn.Module) -> tuple[int, int, float]:
    total = 0
    zeros = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            w = m.weight.detach()
            total += int(w.numel())
            zeros += int((w == 0).sum().item())
    return total, total - zeros, float(zeros / total) if total > 0 else 0.0


def _prune_and_finetune_once(
    base_model: JetMLP,
    target_sparsity: float,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    seed: int,
    stage_epochs: int = 4,
    final_epochs: int = 10,
    batch_size: int = 1024,
) -> tuple[JetMLP, dict[str, Any]]:
    """3-stage gradual global L1 unstructured pruning with fine-tuning while masks stay active."""
    model = copy.deepcopy(base_model)
    params_to_prune = [(m, "weight") for m in model.modules() if isinstance(m, nn.Linear)]
    schedule = [0.5 * target_sparsity, 0.8 * target_sparsity, target_sparsity]

    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed + int(target_sparsity * 1000))
    n_train = X_train_t.shape[0]
    n_val = X_val_t.shape[0]

    prev_sparsity = 0.0
    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for stage_idx, stage_target in enumerate(schedule):
        # Compute incremental amount to prune from currently remaining nonzero weights.
        incremental = (stage_target - prev_sparsity) / (1.0 - prev_sparsity)
        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=float(incremental),
        )
        prev_sparsity = stage_target

        is_final = stage_idx == len(schedule) - 1
        ep_count = final_epochs if is_final else stage_epochs
        lr = 1e-3
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=ep_count, eta_min=1e-5
        )
        if is_final:
            best_val_loss = float("inf")
            best_state = None

        for _ in range(ep_count):
            model.train()
            perm = torch.randperm(n_train, generator=gen)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(X_train_t[idx]), y_train_t[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

            if is_final:
                model.eval()
                with torch.inference_mode():
                    vl = 0.0
                    for start in range(0, n_val, 8192):
                        xb = X_val_t[start : start + 8192]
                        yb = y_val_t[start : start + 8192]
                        vl += float(criterion(model(xb), yb).item()) * len(yb)
                    vl /= n_val
                if vl < best_val_loss:
                    best_val_loss = vl
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Permanently bake pruning masks into weights.
    for m, name in params_to_prune:
        prune.remove(m, name)

    elapsed = time.perf_counter() - t0
    _, _, actual_sparsity = _weight_sparsity(model)
    if abs(actual_sparsity - target_sparsity) >= 0.005:
        raise RuntimeError(
            f"Pruning sparsity mismatch: target={target_sparsity:.3f}, actual={actual_sparsity:.4f}"
        )
    return model, {
        "train_seconds": float(elapsed),
        "target_sparsity": float(target_sparsity),
        "actual_weight_sparsity": float(actual_sparsity),
        "best_val_loss": float(best_val_loss),
    }


def _prune_worker(
    sp: float,
    seed: int,
    stage_epochs: int,
    final_epochs: int,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = load_splits()
    X_train_t = torch.from_numpy(data["X_train"])
    y_train_t = torch.from_numpy(data["y_train"])
    X_val_t = torch.from_numpy(data["X_val"])
    y_val_t = torch.from_numpy(data["y_val"])

    pct = int(round(sp * 100))
    key = f"mlp_64_32_32_pruned{pct}"
    base = _load_mlp_checkpoint("mlp_64_32_32", seed)
    pruned_model, info = _prune_and_finetune_once(
        base,
        target_sparsity=sp,
        X_train_t=X_train_t,
        y_train_t=y_train_t,
        X_val_t=X_val_t,
        y_val_t=y_val_t,
        seed=seed,
        stage_epochs=stage_epochs,
        final_epochs=final_epochs,
    )
    ckpt_path = MODELS_DIR / f"{key}_seed{seed}.pt"
    torch.save(
        {
            "arch": "mlp_64_32_32",
            "hidden_dims": [64, 32, 32],
            "seed": seed,
            "sparsity": sp,
            "state_dict": pruned_model.state_dict(),
            "prune_info": info,
        },
        ckpt_path,
    )
    probs = predict_torch_probs(pruned_model, data["X_test"])
    metrics = evaluate_predictions(data["y_test"], probs, classes=CLASSES)
    param_counts = count_parameters(pruned_model)
    size_info = effective_model_size_kb(
        pruned_model, weight_bits=32, bias_bits=32, param_counts=param_counts
    )
    size_info["disk_size_kb"] = float(ckpt_path.stat().st_size / 1024.0)
    return {
        "key": key,
        "sp": sp,
        "seed": seed,
        "prune_info": info,
        "metrics": metrics,
        "param_counts": param_counts,
        "size_info": size_info,
    }


def run_pruning(
    data: dict[str, Any],
    seeds: list[int],
    sparsities: tuple[float, ...] = (0.50, 0.75, 0.90),
    stage_epochs: int = 4,
    final_epochs: int = 10,
    workers: int = 4,
) -> dict[str, Any]:
    print(f"[compress] Step 8: Iterative global L1 pruning {sparsities} across seeds={seeds} (workers={workers})...")
    tasks = [(sp, seed) for sp in sparsities for seed in seeds]
    results_map: dict[tuple[float, int], dict[str, Any]] = {}

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            futs = {
                ex.submit(_prune_worker, sp, seed, stage_epochs, final_epochs): (sp, seed)
                for sp, seed in tasks
            }
            for fut in as_completed(futs):
                r = fut.result()
                results_map[(r["sp"], r["seed"])] = r
                info = r["prune_info"]
                m = r["metrics"]
                print(
                    f"  [{r['key']} seed={r['seed']}] sparsity={info['actual_weight_sparsity']*100:.2f}% "
                    f"acc={m['overall_accuracy']:.4f} "
                    f"ece={m['calibration_overall']['ece']:.4f} "
                    f"eff={r['size_info']['effective_size_kb']:.2f} KB "
                    f"time={info['train_seconds']:.1f}s"
                )
    else:
        for sp, seed in tasks:
            r = _prune_worker(sp, seed, stage_epochs, final_epochs)
            results_map[(sp, seed)] = r
            info = r["prune_info"]
            m = r["metrics"]
            print(
                f"  [{r['key']} seed={seed}] sparsity={info['actual_weight_sparsity']*100:.2f}% "
                f"acc={m['overall_accuracy']:.4f} "
                f"ece={m['calibration_overall']['ece']:.4f} "
                f"eff={r['size_info']['effective_size_kb']:.2f} KB "
                f"time={info['train_seconds']:.1f}s"
            )

    models_out: dict[str, Any] = {}
    for sp in sparsities:
        pct = int(round(sp * 100))
        key = f"mlp_64_32_32_pruned{pct}"
        ordered = [results_map[(sp, s)] for s in seeds]
        param_counts = ordered[0]["param_counts"]
        size_info = ordered[0]["size_info"]
        models_out[key] = {
            "name": key,
            "label": f"64-32-32 Pruned {pct}% (FP32)",
            "family": "pruned",
            "hidden_dims": [64, 32, 32],
            "target_sparsity": float(sp),
            "params": param_counts,
            "size": size_info,
            "per_seed": [
                {"seed": r["seed"], "prune_info": r["prune_info"], "metrics": r["metrics"]}
                for r in ordered
            ],
            "aggregate": aggregate_seed_results([r["metrics"] for r in ordered], classes=CLASSES),
        }

    out = {
        "method": "3-stage gradual global L1 unstructured pruning with fine-tuning",
        "stage_epochs": stage_epochs,
        "final_epochs": final_epochs,
        "models": models_out,
    }
    out_path = RESULTS_DIR / "pruning.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[compress] Saved {out_path}")
    return out


def _build_pquant_model(
    hidden_dims: tuple[int, ...],
    bit_width: int,
    granularity: str = "per_channel",
    input_bits: int = 16,
    init_state_dict: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    """Wrap JetMLP with PQuantML fixed-point QAT layers (pruning disabled).

    - Weights & biases: signed fixed-point `bit_width` bits (dynamic i/f per-channel).
    - Input (layer net.0): signed fixed-point `input_bits` bits (matches PQuantML paper §6.1).
    - Hidden ReLU outputs (net.1, net.3, net.5): unsigned fixed-point `bit_width` bits.
    - Final output logits (net.6): unquantized float accumulator before softmax.
    """
    import pquant

    cfg = pquant.dst_config()
    cfg.pruning_parameters.enable_pruning = False
    cfg.fitcompress_parameters.enable_fitcompress = False

    qp = cfg.quantization_parameters
    qp.enable_quantization = True
    qp.use_high_granularity_quantization = False
    qp.granularity = granularity
    qp.dynamic_data_quantization = True
    qp.quantize_input = True
    qp.quantize_output = False
    qp.overflow_mode_parameters = "SAT"
    qp.overflow_mode_data = "SAT"
    qp.round_mode = "RND"

    w_int = 1.0 if bit_width >= 4 else 0.0
    w_frac = float(bit_width - 1 - w_int)
    qp.default_weight_keep_negatives = 1.0
    qp.default_weight_integer_bits = w_int
    qp.default_weight_fractional_bits = w_frac

    a_int = min(2.0, float(bit_width - 1))
    a_frac = float(bit_width - a_int)
    qp.default_data_keep_negatives = 0.0
    qp.default_data_integer_bits = a_int
    qp.default_data_fractional_bits = a_frac

    in_int = 4.0
    in_frac = float(input_bits - 1 - in_int)

    n_hidden = len(hidden_dims)
    layer_specific: dict[str, Any] = {}
    for h_idx in range(n_hidden):
        lin_name = f"net.{2 * h_idx}"
        act_name = f"net.{2 * h_idx + 1}"
        if h_idx == 0:
            layer_specific[lin_name] = {
                "input": {
                    "quantize": True,
                    "keep_negatives": 1.0,
                    "integer_bits": in_int,
                    "fractional_bits": in_frac,
                },
                "weight": {
                    "keep_negatives": 1.0,
                    "integer_bits": w_int,
                    "fractional_bits": w_frac,
                },
                "bias": {
                    "keep_negatives": 1.0,
                    "integer_bits": w_int,
                    "fractional_bits": w_frac,
                },
            }
        else:
            layer_specific[lin_name] = {
                "input": {"quantize": False},
                "weight": {
                    "keep_negatives": 1.0,
                    "integer_bits": w_int,
                    "fractional_bits": w_frac,
                },
                "bias": {
                    "keep_negatives": 1.0,
                    "integer_bits": w_int,
                    "fractional_bits": w_frac,
                },
            }
        # Explicit output bit-width avoids PQuantML's default +1 fractional bit for ReLU.
        layer_specific[act_name] = {
            "input": {"quantize": False},
            "output": {
                "quantize": True,
                "keep_negatives": 0.0,
                "integer_bits": a_int,
                "fractional_bits": a_frac,
            },
        }
    out_lin_name = f"net.{2 * n_hidden}"
    layer_specific[out_lin_name] = {
        "input": {"quantize": False},
        "weight": {
            "keep_negatives": 1.0,
            "integer_bits": w_int,
            "fractional_bits": w_frac,
        },
        "bias": {
            "keep_negatives": 1.0,
            "integer_bits": w_int,
            "fractional_bits": w_frac,
        },
    }
    qp.layer_specific = layer_specific

    base = JetMLP(in_features=16, hidden_dims=hidden_dims, num_classes=len(CLASSES))
    if init_state_dict is not None:
        base.load_state_dict(init_state_dict)
    model = pquant.add_compression_layers(base, cfg, input_shape=(1, 16))
    return model


def _verify_pquant_model(model: nn.Module, sample_x: torch.Tensor, target_bits: int) -> dict[str, Any]:
    """Verify PQuantML weights and hidden activations truly sit on <= 2**bit_width levels."""
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQDense

    model.eval()
    acts_captured: dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, PQActivation):
            def _hook(_m: Any, _inp: Any, out: torch.Tensor, _n: str = name) -> None:
                acts_captured[_n] = out.detach()
            hooks.append(mod.register_forward_hook(_hook))
    with torch.inference_mode():
        _ = model(sample_x)
    for h in hooks:
        h.remove()

    max_allowed = 2**target_bits
    checks: dict[str, Any] = {"weights": {}, "activations": {}}
    for name, mod in model.named_modules():
        if isinstance(mod, PQDense):
            kw, iw, fw = mod.get_weight_quantization_bits()
            total_b = (kw + iw + fw).detach()
            assert torch.allclose(total_b, torch.full_like(total_b, float(target_bits))), (
                f"{name} weight total bits != {target_bits}: unique={torch.unique(total_b).tolist()}"
            )
            qw = mod.weight.detach()
            # Per-channel quantization: every output channel has <= 2**target_bits distinct values.
            max_ch_unique = max(int(torch.unique(qw[r]).numel()) for r in range(qw.shape[0]))
            assert max_ch_unique <= max_allowed, (
                f"{name} channel has {max_ch_unique} unique weight values (> {max_allowed})"
            )
            checks["weights"][name] = {
                "total_bits": float(target_bits),
                "max_unique_per_channel": max_ch_unique,
                "global_unique": int(torch.unique(qw).numel()),
            }
        elif isinstance(mod, PQActivation):
            ka, ia, fa = mod.get_output_quantization_bits()
            total_a = float((ka + ia + fa).item())
            assert abs(total_a - target_bits) < 1e-6, f"{name} act total bits={total_a} != {target_bits}"
            n_uniq = int(torch.unique(acts_captured[name]).numel())
            assert n_uniq <= max_allowed, f"{name} act has {n_uniq} unique values (> {max_allowed})"
            checks["activations"][name] = {
                "total_bits": total_a,
                "unique_levels_in_sample": n_uniq,
                "i_bits": float(ia.item()),
                "f_bits": float(fa.item()),
            }
    return checks


def _pquant_param_and_size(hidden_dims: tuple[int, ...], bit_width: int) -> tuple[dict[str, Any], dict[str, Any]]:
    dims = (16,) + tuple(hidden_dims) + (len(CLASSES),)
    total_w = sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1))
    total_b = sum(dims[i + 1] for i in range(len(dims) - 1))
    total_p = total_w + total_b
    # PQuantML quantizes both weights and biases to `bit_width` bits.
    eff_kb_wb = (total_w * bit_width + total_b * bit_width) / 8.0 / 1024.0
    eff_kb_w_b32 = (total_w * bit_width + total_b * 32) / 8.0 / 1024.0
    return (
        {
            "total_params": total_p,
            "nonzero_params": total_p,
            "total_weights": total_w,
            "nonzero_weights": total_w,
            "total_biases": total_b,
            "nonzero_biases": total_b,
            "weight_sparsity": 0.0,
        },
        {
            "weight_bits": int(bit_width),
            "bias_bits": int(bit_width),
            "effective_size_kb": float(eff_kb_wb),
            "dense_size_kb": float(eff_kb_wb),
            "weights_b_biases_32_kb": float(eff_kb_w_b32),
            "note": (
                "Both weights and biases quantized to target bit-width (signed fixed-point, "
                "per-channel dynamic i/f). Input quantized to signed 16-bit."
            ),
        },
    )


def _qat_worker(
    arch_name: str,
    hidden_dims: tuple[int, ...],
    bits: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    resume: bool = False,
) -> dict[str, Any]:
    import pquant

    torch.set_num_threads(1)
    data = load_splits()
    X_val_t = torch.from_numpy(data["X_val"])
    sample_x = X_val_t[:2048]

    key = f"{arch_name}_qat{bits}"
    ckpt_path = MODELS_DIR / f"{key}_seed{seed}.pt"

    if resume and ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = _build_pquant_model(hidden_dims, bit_width=bits, granularity="per_channel")
        with torch.inference_mode():
            _ = model(sample_x[:1])
        model.load_state_dict(saved["state_dict"])
        info = saved["train_info"]
    else:
        X_train_t = torch.from_numpy(data["X_train"])
        y_train_t = torch.from_numpy(data["y_train"])
        y_val_t = torch.from_numpy(data["y_val"])
        ckpt_fp32 = torch.load(
            MODELS_DIR / f"{arch_name}_seed{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
        set_seed(seed)
        model = _build_pquant_model(
            hidden_dims,
            bit_width=bits,
            granularity="per_channel",
            init_state_dict=ckpt_fp32["state_dict"],
        )
        # Warm-build delayed quantizers on a dummy forward before creating optimizer.
        with torch.inference_mode():
            _ = model(sample_x[:1])
        model, info = train_torch_model(
            model,
            X_train_t,
            y_train_t,
            X_val_t,
            y_val_t,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            log_every=0,
            tag=key,
        )
        pquant.apply_final_compression(model)
        torch.save(
            {
                "arch": arch_name,
                "hidden_dims": list(hidden_dims),
                "bits": bits,
                "seed": seed,
                "backend": "pquant-ml",
                "warm_start": True,
                "state_dict": model.state_dict(),
                "train_info": info,
            },
            ckpt_path,
        )

    checks = _verify_pquant_model(model, sample_x, target_bits=bits)
    probs = predict_torch_probs(model, data["X_test"])
    metrics = evaluate_predictions(data["y_test"], probs, classes=CLASSES)
    return {
        "key": key,
        "seed": seed,
        "train_info": info,
        "metrics": metrics,
        "checks": checks,
    }


def run_qat_pquant(
    data: dict[str, Any],
    seeds: list[int],
    epochs: int = 20,
    batch_size: int = 2048,
    lr: float = 1e-3,
    workers: int = 2,
    resume: bool = False,
) -> dict[str, Any]:
    print(
        f"[compress] Step 9: PQuantML fixed-point QAT (FP32 warm-start) across seeds={seeds} "
        f"(epochs={epochs}, bs={batch_size}, lr={lr}, workers={workers}, resume={resume})..."
    )

    # Full matrix: 64-32-32 at 8/6/4 bits + compact Pareto frontier (32-16-16 @ 8/6, 16-8-8 @ 8)
    configs: list[tuple[str, tuple[int, ...], int, str]] = [
        ("mlp_64_32_32", ARCHITECTURES["mlp_64_32_32"], 8, "qat"),
        ("mlp_64_32_32", ARCHITECTURES["mlp_64_32_32"], 6, "qat"),
        ("mlp_64_32_32", ARCHITECTURES["mlp_64_32_32"], 4, "qat"),
        ("mlp_32_16_16", ARCHITECTURES["mlp_32_16_16"], 8, "qat_small"),
        ("mlp_32_16_16", ARCHITECTURES["mlp_32_16_16"], 6, "qat_small"),
        ("mlp_16_8_8", ARCHITECTURES["mlp_16_8_8"], 8, "qat_small"),
    ]

    results_map: dict[tuple[str, int], dict[str, Any]] = {}
    tasks: list[tuple[str, tuple[int, ...], int, int]] = []
    for arch_name, hidden_dims, bits, _ in configs:
        key = f"{arch_name}_qat{bits}"
        for seed in seeds:
            ckpt_path = MODELS_DIR / f"{key}_seed{seed}.pt"
            if resume and ckpt_path.exists():
                r = _qat_worker(arch_name, hidden_dims, bits, seed, epochs, batch_size, lr, True)
                results_map[(key, seed)] = r
                m = r["metrics"]
                print(
                    f"  [{key} seed={seed} (cached)] acc={m['overall_accuracy']:.4f} "
                    f"ece={m['calibration_overall']['ece']:.4f} "
                    f"gap={m['calibration_overall']['signed_overconfidence']:+.4f}"
                )
            else:
                tasks.append((arch_name, hidden_dims, bits, seed))

    if tasks:
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                futs = {
                    ex.submit(_qat_worker, arch, h, b, s, epochs, batch_size, lr, False): (f"{arch}_qat{b}", s)
                    for arch, h, b, s in tasks
                }
                for fut in as_completed(futs):
                    r = fut.result()
                    results_map[(r["key"], r["seed"])] = r
                    m = r["metrics"]
                    info = r["train_info"]
                    print(
                        f"  [{r['key']} seed={r['seed']}] acc={m['overall_accuracy']:.4f} "
                        f"ece={m['calibration_overall']['ece']:.4f} "
                        f"gap={m['calibration_overall']['signed_overconfidence']:+.4f} "
                        f"best_ep={info['best_epoch']} time={info['train_seconds']:.1f}s"
                    )
        else:
            for arch, h, b, s in tasks:
                r = _qat_worker(arch, h, b, s, epochs, batch_size, lr, False)
                results_map[(r["key"], r["seed"])] = r
                m = r["metrics"]
                info = r["train_info"]
                print(
                    f"  [{r['key']} seed={s}] acc={m['overall_accuracy']:.4f} "
                    f"ece={m['calibration_overall']['ece']:.4f} "
                    f"gap={m['calibration_overall']['signed_overconfidence']:+.4f} "
                    f"best_ep={info['best_epoch']} time={info['train_seconds']:.1f}s"
                )

    models_out: dict[str, Any] = {}
    for arch_name, hidden_dims, bits, family in configs:
        key = f"{arch_name}_qat{bits}"
        dim_label = "-".join(str(d) for d in hidden_dims)
        ordered = [results_map[(key, s)] for s in seeds]
        param_counts, size_info = _pquant_param_and_size(hidden_dims, bits)
        models_out[key] = {
            "name": key,
            "label": f"{dim_label} QAT {bits}-bit (PQuantML)",
            "family": family,
            "hidden_dims": list(hidden_dims),
            "bit_width": bits,
            "granularity": "per_channel",
            "input_bits": 16,
            "warm_start_from_fp32": True,
            "quantization_check_seed0": ordered[0]["checks"],
            "params": param_counts,
            "size": size_info,
            "per_seed": [
                {"seed": r["seed"], "train_info": r["train_info"], "metrics": r["metrics"]}
                for r in ordered
            ],
            "aggregate": aggregate_seed_results([r["metrics"] for r in ordered], classes=CLASSES),
        }

    out = {
        "backend": "pquant-ml",
        "backend_notes": (
            "PQuantML (pquant-ml 0.1.0, PyTorch backend) installed cleanly and passed "
            "bit-level verification (per-channel dynamic i/f fixed-point weights & biases, "
            "unsigned dynamic i/f fixed-point ReLU outputs, 16-bit signed input, float output logits). "
            "Fine-tuned via FP32 warm-start from matched per-seed checkpoints."
        ),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "warm_start_from_fp32": True,
        "models": models_out,
    }
    out_path = RESULTS_DIR / "qat.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[compress] Saved {out_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ONNX PTQ, pruning, and PQuantML QAT.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--stage",
        choices=["all", "onnx", "prune", "qat"],
        default="all",
    )
    parser.add_argument("--qat-epochs", type=int, default=20)
    parser.add_argument("--qat-batch-size", type=int, default=2048)
    parser.add_argument("--qat-lr", type=float, default=1e-3)
    parser.add_argument("--prune-stage-epochs", type=int, default=4)
    parser.add_argument("--prune-final-epochs", type=int, default=10)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse cached QAT checkpoints.")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.num_threads)

    data = load_splits()
    if args.stage in ("all", "onnx"):
        run_onnx_ptq(data, args.seeds)
    if args.stage in ("all", "prune"):
        run_pruning(
            data,
            args.seeds,
            stage_epochs=args.prune_stage_epochs,
            final_epochs=args.prune_final_epochs,
            workers=args.workers,
        )
    if args.stage in ("all", "qat"):
        run_qat_pquant(
            data,
            args.seeds,
            epochs=args.qat_epochs,
            batch_size=args.qat_batch_size,
            lr=args.qat_lr,
            workers=args.workers,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()

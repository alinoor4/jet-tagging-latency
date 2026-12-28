"""Export what the page runs in the browser: the smallest network as integers, sample jets, a few real weights."""

from __future__ import annotations

import base64
import json
from typing import Any

import joblib
import numpy as np
import onnx
import torch
from onnx import numpy_helper

from src.data import SUMMARY_PATH, load_splits
from src.metrics import CLASSES, softmax_np
from src.train import MODELS_DIR, RESULTS_DIR

SEED = 42
SMALL = "mlp_16_8_8_qat8"
LAYERS = (0, 2, 4, 6)
INPUT_BITS, RELU_BITS = 12, 4  # fractional bits; both are checked against the trained model below
N_JETS = 200
# One first-layer neuron per network size, picked by hand because it stays recognizable in every version.
NEURONS = {"mlp_64_32_32": 59, "mlp_32_16_16": 0, "mlp_16_8_8": 0}


def _weights(name: str) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, torch.Tensor]]:
    """Weights and biases as the model uses them. PQuantML keeps the rounded ones under a leading underscore."""
    state = torch.load(MODELS_DIR / f"{name}_seed{SEED}.pt", map_location="cpu", weights_only=True)["state_dict"]
    mark = "_" if f"net.{LAYERS[0]}._weight" in state else ""
    weights = [state[f"net.{i}.{mark}weight"].numpy().astype(np.float64) for i in LAYERS]
    biases = [state[f"net.{i}.{mark}bias"].numpy().astype(np.float64) for i in LAYERS]
    return weights, biases, state


def _whole(values: np.ndarray, bits: Any) -> list[Any]:
    """Fixed-point values as the integers they are stored as."""
    scaled = values * 2.0**bits
    assert (scaled == np.round(scaled)).all() and np.abs(scaled).max() <= 128
    return scaled.astype(int).tolist()


def _run_small(inputs: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    """The forward pass of the 525-byte network. scripts/page.js does the same."""
    x = inputs / 2**INPUT_BITS
    for i, (w, b) in enumerate(zip(weights, biases)):
        x = x @ w.T + b
        if i < 3:
            x = np.clip(np.floor(x * 2**RELU_BITS + 0.5), 0, 255) / 2**RELU_BITS
    return x


def _run_large(x: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    for i, (w, b) in enumerate(zip(weights, biases)):
        x = x @ w.T + b
        if i < 3:
            x = np.maximum(x, 0)
    return x


def _check(file: str, name: str, scores: np.ndarray, y: np.ndarray) -> int:
    """How many test jets the rebuilt network labels in another way than the trained one did."""
    with open(RESULTS_DIR / file, encoding="utf-8") as f:
        run = next(r for r in json.load(f)["models"][name]["per_seed"] if r["seed"] == SEED)
    found = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(found, (y, scores.argmax(axis=1)), 1)
    moved = np.abs(found - np.array(run["metrics"]["confusion_matrix"])).sum() // 2
    assert moved <= 5, f"{name}: {moved} test jets get another label than in {file}"  # 32-bit training may flip a close call
    return int(moved)


def main() -> None:
    data = load_splits()
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        ds = json.load(f)
    names, mean, scale = ds["feature_names"], np.array(ds["scaler_mean"]), np.array(ds["scaler_scale"])
    X, y = data["X_test"].astype(np.float64), data["y_test"]
    inputs = np.clip(np.floor(X * 2**INPUT_BITS + 0.5), -(2**15), 2**15 - 1)

    weights, biases, state = _weights(SMALL)
    assert state["net.0.input_quantizer.f"] == INPUT_BITS and state["net.0.input_quantizer.k"] == 1
    assert all(state[f"net.{i}.output_quantizer.f"] == RELU_BITS for i in (1, 3, 5))
    bits = [state[f"net.{i}.weight_quantizer.f"].numpy().astype(int) for i in LAYERS]
    bias_bits = [int(state[f"net.{i}.bias_quantizer.f"]) for i in LAYERS]
    small, large = _run_small(inputs, weights, biases), _run_large(X, *_weights("mlp_64_32_32")[:2])
    _check("baselines_and_mlps.json", "mlp_64_32_32", large, y)
    network = {
        "name": SMALL,
        "seed": SEED,
        "moved": _check("qat.json", SMALL, small, y),
        "input_fraction_bits": INPUT_BITS,
        "relu_fraction_bits": RELU_BITS,
        "layers": [
            {
                "weights": _whole(w, f),
                "weight_fraction_bits": f[:, 0].tolist(),
                "biases": _whole(b, g),
                "bias_fraction_bits": g,
            }
            for w, f, b, g in zip(weights, bits, biases, bias_bits)
        ],
    }

    def jets(rows: np.ndarray) -> dict[str, Any]:
        return {
            "rows": data["test_idx"][rows].tolist(),
            "types": "".join(CLASSES[i] for i in y[rows]),
            "inputs": inputs[rows].astype(int).tolist(),
            "small": np.round(softmax_np(small[rows]), 4).tolist(),
            "large": np.round(softmax_np(large[rows]), 4).tolist(),
        }

    # A random draw, not a selection, so the networks do as well on it as they do overall, give or take luck.
    sample = np.random.default_rng(SEED).choice(len(X), N_JETS, replace=False)
    w_rows = np.flatnonzero(y == CLASSES.index("w"))
    typical = w_rows[np.abs(X[w_rows] - np.median(X[w_rows], axis=0)).sum(axis=1).argmin()]

    train = data["X_train"].astype(np.float64) * scale + mean
    spread = {}
    for key, low, high, step in (
        ("mass_mmdt", 0, 220, 2),
        ("multiplicity", 0, 132, 4),
        ("mass_mmdt", 75, 95, 0.5),
        ("multiplicity", 10, 110, 4),
    ):
        edges = np.arange(low, high + step, step)
        column = train[:, names.index(key)]
        if key == "multiplicity":  # undoing the scaling leaves whole numbers a hair off, on the wrong side of an edge
            assert np.abs(column - np.round(column)).max() < 1e-3
            column = np.round(column)
        spread[f"{key} {low}-{high}"] = {
            c: np.histogram(column[data["y_train"] == i], edges)[0].tolist() for i, c in enumerate(CLASSES)
        }

    # Why W and Z jets get the label quark: the typical mass behind each pair of true type and label
    mass = X[:, names.index("mass_mmdt")] * scale[names.index("mass_mmdt")] + mean[names.index("mass_mmdt")]
    label = large.argmax(axis=1)
    median_mass = {
        c: {d: round(float(np.median(mass[(y == i) & (label == j)])), 1) for j, d in enumerate(CLASSES)}
        for i, c in enumerate(CLASSES)
    }

    # The incoming weights of one neuron in every network, and the distance between the values each may take
    neuron: dict[str, Any] = {}
    kept = {}
    for arch, n in NEURONS.items():
        for path in sorted(MODELS_DIR.glob(f"{arch}*_seed{SEED}.pt")):
            name = path.stem.removesuffix(f"_seed{SEED}")
            w, _, state = _weights(name)
            neuron[name] = {"weights": (np.round(w[0][n], 5) + 0.0).tolist()}  # + 0.0 turns -0 into 0
            if "_qat" in name:
                quantizer = "net.0.weight_quantizer"
                step = 2.0 ** -float(state[f"{quantizer}.f"][n])
                top = 2.0 ** float(state[f"{quantizer}.i"][n])
                neuron[name] |= {"step": step, "low": -top, "high": top - step}
            if "_pruned" in name:
                present = np.concatenate([layer.ravel() != 0 for layer in w])
                kept[name] = base64.b64encode(np.packbits(present).tobytes()).decode()
    stored = {
        t.name: numpy_helper.to_array(t)
        for t in onnx.load(MODELS_DIR / f"mlp_64_32_32_seed{SEED}_int8.onnx").graph.initializer
    }
    step = float(stored["net.0.weight_scale"])
    neuron["mlp_64_32_32_onnx_int8"] = {
        "weights": np.round(stored["net.0.weight_quantized"][NEURONS["mlp_64_32_32"]] * step, 5).tolist(),
        "step": step,
        "low": -127 * step,
        "high": 127 * step,
    }
    # Logistic regression has no neurons in between; the closest thing is what goes into its score for W.
    neuron["logreg"] = {
        "weights": np.round(joblib.load(MODELS_DIR / "logreg.joblib").coef_[CLASSES.index("w")], 5).tolist()
    }

    out = {
        "network": network,
        "jets": jets(sample),
        "typical_w": jets(np.array([typical])),
        "spread": spread,
        "median_mass": median_mass,
        "neuron": neuron,
        "kept": kept,
    }
    path = RESULTS_DIR / "demo.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    hits = [sum(CLASSES[int(np.argmax(p))] == c for p, c in zip(out["jets"][k], out["jets"]["types"])) for k in ("small", "large")]
    print(f"[demo] Saved {path} ({path.stat().st_size:,} bytes); of {N_JETS} sample jets {hits[0]} and {hits[1]} are sorted right")


if __name__ == "__main__":
    main()

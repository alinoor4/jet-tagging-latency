"""Shared MLP architectures, seeding, and parameter/size accounting."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "mlp_64_32_32": (64, 32, 32),
    "mlp_32_16_16": (32, 16, 16),
    "mlp_16_8_8": (16, 8, 8),
}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class JetMLP(nn.Module):
    """Fully-connected ReLU MLP producing raw logits for 5 jet classes."""

    def __init__(
        self,
        in_features: int = 16,
        hidden_dims: tuple[int, ...] = (64, 32, 32),
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
        self.in_features = in_features
        self.hidden_dims = tuple(hidden_dims)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Count total/nonzero weights and biases across all Linear-like layers."""
    total_weights = 0
    nonzero_weights = 0
    total_biases = 0
    nonzero_biases = 0

    for name, param in model.named_parameters():
        if not param.requires_grad and "weight" not in name and "bias" not in name:
            continue
        t = param.detach()
        n = int(t.numel())
        nz = int((t != 0).sum().item())
        if name.endswith("weight"):
            total_weights += n
            nonzero_weights += nz
        elif name.endswith("bias"):
            total_biases += n
            nonzero_biases += nz

    total_params = total_weights + total_biases
    nonzero_params = nonzero_weights + nonzero_biases
    weight_sparsity = 1.0 - (nonzero_weights / total_weights) if total_weights > 0 else 0.0
    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "total_weights": total_weights,
        "nonzero_weights": nonzero_weights,
        "total_biases": total_biases,
        "nonzero_biases": nonzero_biases,
        "weight_sparsity": float(weight_sparsity),
    }


def effective_model_size_kb(
    model: nn.Module,
    weight_bits: int = 32,
    bias_bits: int = 32,
    param_counts: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Compute theoretical payload size in KiB (1024 bytes) for nonzero and dense weights."""
    counts = param_counts if param_counts is not None else count_parameters(model)
    effective_bytes = (
        counts["nonzero_weights"] * weight_bits + counts["total_biases"] * bias_bits
    ) / 8.0
    dense_bytes = (
        counts["total_weights"] * weight_bits + counts["total_biases"] * bias_bits
    ) / 8.0
    return {
        "weight_bits": int(weight_bits),
        "bias_bits": int(bias_bits),
        "effective_size_kb": float(effective_bytes / 1024.0),
        "dense_size_kb": float(dense_bytes / 1024.0),
    }

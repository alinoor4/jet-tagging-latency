"""Aggregate all experiment JSONs into summary.json and build publication charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.metrics import CLASSES

RESULTS_DIR = Path("results")

# Human-readable jet labels
JET_LABELS = {
    "g": "Gluon (g)",
    "q": "Quark (q)",
    "t": "Top (t)",
    "w": "W boson (w)",
    "z": "Z boson (z)",
}

# Okabe-Ito colorblind-safe palette by model family
FAMILY_STYLE: dict[str, dict[str, Any]] = {
    "baseline": {"color": "#7F8C8D", "marker": "s", "label": "Baselines (LogReg / HistGBDT)"},
    "mlp_fp32": {"color": "#0072B2", "marker": "D", "label": "64-32-32 FP32 Reference"},
    "mlp_small": {"color": "#56B4E9", "marker": "^", "label": "Smaller MLPs (FP32)"},
    "onnx_ptq": {"color": "#E69F00", "marker": "P", "label": "ONNX Static INT8 PTQ"},
    "pruned": {"color": "#D55E00", "marker": "v", "label": "Unstructured Pruning (FP32)"},
    "qat": {"color": "#009E73", "marker": "o", "label": "64-32-32 QAT (PQuantML)"},
    "qat_small": {"color": "#CC79A7", "marker": "o", "label": "Compact QAT (PQuantML)"},
}

SHORT_LABELS: dict[str, str] = {
    "logreg": "LogReg",
    "hist_gbdt": "HistGBDT",
    "mlp_64_32_32": "64-32-32 FP32",
    "mlp_32_16_16": "32-16-16 FP32",
    "mlp_16_8_8": "16-8-8 FP32",
    "mlp_64_32_32_onnx_int8": "64-32-32 INT8 PTQ",
    "mlp_64_32_32_pruned50": "Pruned 50%",
    "mlp_64_32_32_pruned75": "Pruned 75%",
    "mlp_64_32_32_pruned90": "Pruned 90%",
    "mlp_64_32_32_qat8": "64-32-32 QAT 8b",
    "mlp_64_32_32_qat6": "64-32-32 QAT 6b",
    "mlp_64_32_32_qat4": "64-32-32 QAT 4b",
    "mlp_32_16_16_qat8": "32-16-16 QAT 8b",
    "mlp_32_16_16_qat6": "32-16-16 QAT 6b",
    "mlp_16_8_8_qat8": "16-8-8 QAT 8b",
}


def _load_json(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _collect_models() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    base = _load_json("baselines_and_mlps.json")
    ptq = _load_json("onnx_ptq.json")
    prune = _load_json("pruning.json")
    qat = _load_json("qat.json")
    timing = _load_json("timing.json")

    merged: dict[str, dict[str, Any]] = {}
    for src_dict in (base["models"], ptq["models"], prune["models"], qat["models"]):
        for k, v in src_dict.items():
            merged[k] = v

    ref_size_kb = merged["mlp_64_32_32"]["size"]["effective_size_kb"]
    ref_acc = merged["mlp_64_32_32"]["aggregate"]["overall_accuracy"]["mean"]

    rows: list[dict[str, Any]] = []
    for k, m in merged.items():
        agg = m["aggregate"]
        eff_kb = float(m["size"]["effective_size_kb"])
        acc_mean = float(agg["overall_accuracy"]["mean"])
        row = {
            "name": k,
            "label": SHORT_LABELS.get(k, m["label"]),
            "full_label": m["label"],
            "family": m["family"],
            "total_params": m["params"].get("total_params"),
            "nonzero_params": m["params"].get("nonzero_params"),
            "weight_sparsity": m["params"].get("weight_sparsity", 0.0),
            "effective_size_kb": eff_kb,
            "dense_size_kb": float(m["size"].get("dense_size_kb", eff_kb)),
            "disk_size_kb": m["size"].get("disk_size_kb"),
            "compression_vs_64_32_32_fp32": float(ref_size_kb / eff_kb) if eff_kb > 0 else 0.0,
            "acc_mean": acc_mean,
            "acc_min": float(agg["overall_accuracy"]["min"]),
            "acc_max": float(agg["overall_accuracy"]["max"]),
            "acc_std": float(agg["overall_accuracy"]["std"]),
            "delta_acc_vs_ref_pp": float((acc_mean - ref_acc) * 100.0),
            "n_seeds": int(agg["n_seeds"]),
            "ece_mean": float(agg["ece"]["mean"]),
            "ece_min": float(agg["ece"]["min"]),
            "ece_max": float(agg["ece"]["max"]),
            "signed_overconf_mean": float(agg["signed_overconfidence"]["mean"]),
            "signed_overconf_min": float(agg["signed_overconfidence"]["min"]),
            "signed_overconf_max": float(agg["signed_overconfidence"]["max"]),
            "nll_mean": float(agg["nll"]["mean"]),
            "brier_mean": float(agg["brier_score"]["mean"]),
            "per_class_accuracy": {c: agg["per_class_accuracy"][c] for c in CLASSES},
            "bg_rejection_at_50": {c: agg["bg_rejection_at_50"][c] for c in CLASSES},
            "roc_auc": {c: agg["roc_auc"][c] for c in CLASSES},
            "classwise_ece": {c: agg["classwise_ece"][c] for c in CLASSES},
            "signed_gap_true": {c: agg["signed_gap_true"][c] for c in CLASSES},
            "signed_gap_pred": {c: agg["signed_gap_pred"][c] for c in CLASSES},
        }
        rows.append(row)

    rows.sort(key=lambda r: r["effective_size_kb"])
    return rows, qat, timing


def build_summary(
    rows: list[dict[str, Any]],
    qat_meta: dict[str, Any],
    timing: dict[str, Any],
) -> dict[str, Any]:
    by_name = {r["name"]: r for r in rows}
    ref = by_name["mlp_64_32_32"]

    best_overall = max(rows, key=lambda r: r["acc_mean"])
    nn_rows = [r for r in rows if r["family"] != "baseline"]
    best_nn = max(nn_rows, key=lambda r: r["acc_mean"])

    within_1pt_nn = [r for r in nn_rows if r["acc_mean"] >= best_nn["acc_mean"] - 0.01]
    smallest_within_1pt_nn = min(within_1pt_nn, key=lambda r: r["effective_size_kb"])

    within_1pt_overall = [r for r in rows if r["acc_mean"] >= best_overall["acc_mean"] - 0.01]
    smallest_within_1pt_overall = min(within_1pt_overall, key=lambda r: r["effective_size_kb"])

    # Compute per-jet-type accuracy loss & relative bg-rejection loss across compressed NNs.
    compressed_nn_keys = [
        k
        for k in (
            "mlp_64_32_32_onnx_int8",
            "mlp_32_16_16",
            "mlp_16_8_8",
            "mlp_64_32_32_pruned50",
            "mlp_64_32_32_pruned75",
            "mlp_64_32_32_pruned90",
            "mlp_64_32_32_qat8",
            "mlp_64_32_32_qat6",
            "mlp_64_32_32_qat4",
            "mlp_32_16_16_qat8",
            "mlp_32_16_16_qat6",
            "mlp_16_8_8_qat8",
        )
        if k in by_name
    ]

    jet_loss_summary: dict[str, Any] = {}
    for cls in CLASSES:
        acc_deltas_pp = [
            (by_name[k]["per_class_accuracy"][cls]["mean"] - ref["per_class_accuracy"][cls]["mean"])
            * 100.0
            for k in compressed_nn_keys
        ]
        rej_ref = ref["bg_rejection_at_50"][cls]["mean"]
        rej_rel_pct = [
            ((by_name[k]["bg_rejection_at_50"][cls]["mean"] - rej_ref) / rej_ref) * 100.0
            for k in compressed_nn_keys
        ]
        worst_idx = int(np.argmin(acc_deltas_pp))
        worst_rej_idx = int(np.argmin(rej_rel_pct))
        jet_loss_summary[cls] = {
            "ref_acc": float(ref["per_class_accuracy"][cls]["mean"]),
            "ref_bg_rej_50": float(rej_ref),
            "mean_acc_delta_pp": float(np.mean(acc_deltas_pp)),
            "worst_acc_delta_pp": float(acc_deltas_pp[worst_idx]),
            "worst_acc_model": compressed_nn_keys[worst_idx],
            "mean_bg_rej_delta_pct": float(np.mean(rej_rel_pct)),
            "worst_bg_rej_delta_pct": float(rej_rel_pct[worst_rej_idx]),
            "worst_bg_rej_model": compressed_nn_keys[worst_rej_idx],
        }

    hardest_by_mean_acc = min(CLASSES, key=lambda c: jet_loss_summary[c]["mean_acc_delta_pp"])
    hardest_by_worst_acc = min(CLASSES, key=lambda c: jet_loss_summary[c]["worst_acc_delta_pp"])
    hardest_by_mean_rej = min(CLASSES, key=lambda c: jet_loss_summary[c]["mean_bg_rej_delta_pct"])

    # Calibration comparison vs reference
    ref_ece = ref["ece_mean"]
    ref_gap = ref["signed_overconf_mean"]
    highest_ece_nn = max(nn_rows, key=lambda r: r["ece_mean"])
    most_overconf_nn = max(nn_rows, key=lambda r: r["signed_overconf_mean"])
    most_underconf_nn = min(nn_rows, key=lambda r: r["signed_overconf_mean"])

    summary = {
        "reference_model": "mlp_64_32_32",
        "qat_backend": qat_meta["backend"],
        "cpu_name": timing["cpu_name"],
        "best_overall": {
            "name": best_overall["name"],
            "label": best_overall["label"],
            "acc_mean": best_overall["acc_mean"],
            "effective_size_kb": best_overall["effective_size_kb"],
        },
        "best_nn": {
            "name": best_nn["name"],
            "label": best_nn["label"],
            "acc_mean": best_nn["acc_mean"],
            "effective_size_kb": best_nn["effective_size_kb"],
        },
        "smallest_within_1pt_of_best_nn": {
            "name": smallest_within_1pt_nn["name"],
            "label": smallest_within_1pt_nn["label"],
            "acc_mean": smallest_within_1pt_nn["acc_mean"],
            "acc_min": smallest_within_1pt_nn["acc_min"],
            "acc_max": smallest_within_1pt_nn["acc_max"],
            "effective_size_kb": smallest_within_1pt_nn["effective_size_kb"],
            "compression_vs_64_32_32_fp32": smallest_within_1pt_nn["compression_vs_64_32_32_fp32"],
            "delta_vs_best_nn_pp": (smallest_within_1pt_nn["acc_mean"] - best_nn["acc_mean"])
            * 100.0,
            "delta_vs_ref_pp": smallest_within_1pt_nn["delta_acc_vs_ref_pp"],
        },
        "smallest_within_1pt_of_best_overall": {
            "name": smallest_within_1pt_overall["name"],
            "label": smallest_within_1pt_overall["label"],
            "acc_mean": smallest_within_1pt_overall["acc_mean"],
            "acc_min": smallest_within_1pt_overall["acc_min"],
            "acc_max": smallest_within_1pt_overall["acc_max"],
            "effective_size_kb": smallest_within_1pt_overall["effective_size_kb"],
            "compression_vs_64_32_32_fp32": smallest_within_1pt_overall[
                "compression_vs_64_32_32_fp32"
            ],
            "delta_vs_best_overall_pp": (
                smallest_within_1pt_overall["acc_mean"] - best_overall["acc_mean"]
            )
            * 100.0,
        },
        "jet_type_compression_impact": jet_loss_summary,
        "hardest_hit_jet_type_mean_acc": hardest_by_mean_acc,
        "hardest_hit_jet_type_worst_acc": hardest_by_worst_acc,
        "hardest_hit_jet_type_mean_bg_rej": hardest_by_mean_rej,
        "calibration_finding": {
            "ref_ece": ref_ece,
            "ref_signed_overconfidence": ref_gap,
            "highest_ece_nn": {
                "name": highest_ece_nn["name"],
                "label": highest_ece_nn["label"],
                "ece_mean": highest_ece_nn["ece_mean"],
                "signed_overconf_mean": highest_ece_nn["signed_overconf_mean"],
            },
            "most_overconfident_nn": {
                "name": most_overconf_nn["name"],
                "label": most_overconf_nn["label"],
                "signed_overconf_mean": most_overconf_nn["signed_overconf_mean"],
                "ece_mean": most_overconf_nn["ece_mean"],
            },
            "most_underconfident_nn": {
                "name": most_underconf_nn["name"],
                "label": most_underconf_nn["label"],
                "signed_overconf_mean": most_underconf_nn["signed_overconf_mean"],
                "ece_mean": most_underconf_nn["ece_mean"],
            },
        },
        "models": rows,
    }
    return summary


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_chart1_accuracy_vs_size(summary: dict[str, Any]) -> Path:
    rows = summary["models"]
    best_nn = summary["best_nn"]
    smallest_nn = summary["smallest_within_1pt_of_best_nn"]
    by_name = {r["name"]: r for r in rows}

    fig, (ax, ax_full) = plt.subplots(
        1, 2, figsize=(14.2, 6.4), gridspec_kw={"width_ratios": [1.95, 1.0]}
    )

    best_pct = best_nn["acc_mean"] * 100.0

    # --- Left Panel: Zoomed view of all Neural Networks (0.35 - 25 KiB, 73.9 - 77.4%) ---
    ax.axhspan(
        best_pct - 1.0,
        best_pct,
        color="#0072B2",
        alpha=0.09,
        zorder=0,
    )
    ax.axhline(best_pct - 1.0, color="#0072B2", linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
    ax.text(
        9.2,
        best_pct - 1.0 - 0.05,
        f"−1.0 pp threshold ({best_pct - 1.0:.2f}%)",
        fontsize=8.0,
        color="#00558A",
        va="top",
        ha="left",
    )

    nn_rows = [r for r in rows if r["family"] != "baseline"]
    for r in nn_rows:
        st = FAMILY_STYLE[r["family"]]
        x = r["effective_size_kb"]
        y = r["acc_mean"] * 100.0
        yerr_lo = (r["acc_mean"] - r["acc_min"]) * 100.0
        yerr_hi = (r["acc_max"] - r["acc_mean"]) * 100.0
        ax.errorbar(
            x,
            y,
            yerr=[[yerr_lo], [yerr_hi]],
            fmt=st["marker"],
            color=st["color"],
            ecolor=st["color"],
            elinewidth=1.6,
            capsize=4,
            markersize=9 if r["name"] == smallest_nn["name"] else 7.8,
            markeredgecolor="white",
            markeredgewidth=0.9,
            zorder=4,
        )

    # Carefully placed data-coordinate label targets with subtle leader lines (zero overlap).
    label_targets: dict[str, tuple[float, float, str]] = {
        "mlp_64_32_32": (16.8, 77.22, "center"),
        "mlp_64_32_32_pruned50": (12.8, 76.62, "left"),
        "mlp_32_16_16": (7.3, 76.43, "left"),
        "mlp_64_32_32_pruned75": (5.9, 76.08, "left"),
        "mlp_64_32_32_onnx_int8": (4.85, 75.72, "left"),
        "mlp_64_32_32_qat8": (4.3, 77.24, "center"),
        "mlp_64_32_32_qat6": (2.95, 76.98, "right"),
        "mlp_32_16_16_qat8": (1.28, 77.08, "right"),
        "mlp_32_16_16_qat6": (0.98, 75.34, "center"),
        "mlp_16_8_8": (1.58, 75.60, "right"),
        "mlp_64_32_32_pruned90": (3.25, 75.15, "left"),
        "mlp_64_32_32_qat4": (3.10, 74.42, "left"),
    }
    for r in nn_rows:
        x = r["effective_size_kb"]
        y = r["acc_mean"] * 100.0
        if r["name"] == smallest_nn["name"]:
            ax.scatter(x, y, s=280, facecolors="none", edgecolors="#111111", linewidths=1.6, zorder=5)
            ax.annotate(
                f"{r['label']}\n★ smallest ≤1 pp\n({r['compression_vs_64_32_32_fp32']:.1f}× smaller)\n{y:.2f}% ({r['delta_acc_vs_ref_pp']:+.2f} pp)",
                xy=(x, y),
                xytext=(0.56, 74.55),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E1", ec="#333333", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
                zorder=6,
            )
        else:
            tx, ty, ha = label_targets[r["name"]]
            ax.annotate(
                f"{r['label']} ({y:.2f}%)",
                xy=(x, y),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=7.9,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=1, shrinkB=4),
                zorder=6,
            )

    ax.set_xscale("log")
    ax.set_xlim(0.36, 28.0)
    ax.set_ylim(73.95, 77.45)
    ax.set_xlabel("Effective Model Payload Size (KiB, log scale)")
    ax.set_ylabel("Test Accuracy (%) — mean with 5-seed min–max range")
    ax.set_title("A. Zoomed View: Neural Networks (Compression Frontier)")

    # --- Right Panel: Full-Scale Overview incl. LogReg & HistGBDT ---
    ax_full.axhspan(best_pct - 1.0, best_pct, color="#0072B2", alpha=0.09, zorder=0)
    ax_full.axhline(best_pct - 1.0, color="#0072B2", linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)
    for r in rows:
        st = FAMILY_STYLE[r["family"]]
        ax_full.errorbar(
            r["effective_size_kb"],
            r["acc_mean"] * 100.0,
            yerr=[
                [(r["acc_mean"] - r["acc_min"]) * 100.0],
                [(r["acc_max"] - r["acc_mean"]) * 100.0],
            ],
            fmt=st["marker"],
            color=st["color"],
            ecolor=st["color"],
            elinewidth=1.4,
            capsize=3,
            markersize=6.8,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4,
        )
    # Highlight zoomed region box
    rect = plt.Rectangle(
        (0.36, 73.95),
        28.0 - 0.36,
        77.45 - 73.95,
        fill=False,
        edgecolor="#444444",
        linestyle="--",
        linewidth=0.9,
        zorder=2,
    )
    ax_full.add_patch(rect)
    ax_full.text(3.2, 73.55, "Panel A\nzoom", fontsize=7.5, color="#444444", ha="center", va="top")

    lr = by_name["logreg"]
    gb = by_name["hist_gbdt"]
    ax_full.annotate(
        f"LogReg\n{lr['acc_mean']*100:.2f}% | {lr['effective_size_kb']:.2f} KiB",
        xy=(lr["effective_size_kb"], lr["acc_mean"] * 100.0),
        xytext=(0.75, 68.8),
        fontsize=8.0,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
    )
    ax_full.annotate(
        f"HistGBDT\n{gb['acc_mean']*100:.2f}% | {gb['effective_size_kb']/1024:.1f} MiB",
        xy=(gb["effective_size_kb"], gb["acc_mean"] * 100.0),
        xytext=(1200, 74.6),
        fontsize=8.0,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
    )
    ax_full.set_xscale("log")
    ax_full.set_xlim(0.2, 6000.0)
    ax_full.set_ylim(67.8, 78.0)
    ax_full.set_xlabel("Effective / Disk Size (KiB, log; HistGBDT = joblib)")
    ax_full.set_title("B. Full Range incl. Baselines")

    seen_fams = {r["family"] for r in rows}
    handles = [
        Line2D(
            [0],
            [0],
            marker=st["marker"],
            color=st["color"],
            linestyle="none",
            markersize=7.5,
            label=st["label"],
        )
        for fam, st in FAMILY_STYLE.items()
        if fam in seen_fams
    ]
    handles.append(
        Patch(
            facecolor="#0072B2",
            alpha=0.14,
            edgecolor="#0072B2",
            linestyle=":",
            label="Within 1.0 pp of best NN",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        "Chart 1: Jet-Tagging Accuracy vs. Model Size (OpenML 42468, n = 124,500 test jets)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_path = RESULTS_DIR / "chart1_accuracy_vs_size.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] Saved {out_path}")
    return out_path


def plot_chart2_loss_by_jet_type(summary: dict[str, Any]) -> Path:
    by_name = {r["name"]: r for r in summary["models"]}
    ref = by_name["mlp_64_32_32"]

    ordered_keys = [
        k
        for k in (
            "mlp_64_32_32_onnx_int8",
            "mlp_64_32_32_qat8",
            "mlp_64_32_32_qat6",
            "mlp_64_32_32_qat4",
            "mlp_64_32_32_pruned50",
            "mlp_64_32_32_pruned75",
            "mlp_64_32_32_pruned90",
            "mlp_32_16_16",
            "mlp_32_16_16_qat8",
            "mlp_32_16_16_qat6",
            "mlp_16_8_8",
            "mlp_16_8_8_qat8",
        )
        if k in by_name
    ]

    mat = np.zeros((len(ordered_keys), len(CLASSES)), dtype=np.float64)
    for i, k in enumerate(ordered_keys):
        for j, cls in enumerate(CLASSES):
            mat[i, j] = (
                by_name[k]["per_class_accuracy"][cls]["mean"]
                - ref["per_class_accuracy"][cls]["mean"]
            ) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    vmax = max(2.0, float(np.max(np.abs(mat))))
    im = ax1.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.grid(False)
    ax1.set_xticks(np.arange(len(CLASSES)))
    ax1.set_xticklabels([JET_LABELS[c] for c in CLASSES], fontsize=9.5)
    ax1.set_yticks(np.arange(len(ordered_keys)))
    ax1.set_yticklabels([by_name[k]["label"] for k in ordered_keys], fontsize=9)
    ax1.set_title("A. Per-Jet Accuracy Change vs. 64-32-32 FP32 (pp)")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if abs(val) > vmax * 0.58 else "#111111"
            ax1.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color=text_color,
                fontweight="bold" if abs(val) >= 1.0 else "normal",
            )

    cbar = fig.colorbar(im, ax=ax1, shrink=0.82, pad=0.025)
    cbar.set_label("Δ Recall / Accuracy (pp vs. FP32 ref)")

    # Panel B: Background rejection @ 50% signal efficiency across representative models
    rep_models = [
        ("mlp_64_32_32", "64-32-32 FP32", "#0072B2"),
        ("mlp_64_32_32_onnx_int8", "INT8 PTQ", "#E69F00"),
        ("mlp_64_32_32_pruned90", "Pruned 90%", "#D55E00"),
        ("mlp_64_32_32_qat4", "64-32-32 QAT 4b", "#009E73"),
        ("mlp_16_8_8_qat8", "16-8-8 QAT 8b", "#CC79A7"),
    ]
    rep_models = [rm for rm in rep_models if rm[0] in by_name]

    x_pos = np.arange(len(CLASSES))
    width = 0.80 / len(rep_models)
    for idx, (k, lbl, col) in enumerate(rep_models):
        means = [by_name[k]["bg_rejection_at_50"][c]["mean"] for c in CLASSES]
        mins = [by_name[k]["bg_rejection_at_50"][c]["min"] for c in CLASSES]
        maxs = [by_name[k]["bg_rejection_at_50"][c]["max"] for c in CLASSES]
        yerr_lo = [m - lo for m, lo in zip(means, mins)]
        yerr_hi = [hi - m for m, hi in zip(means, maxs)]
        ax2.bar(
            x_pos + (idx - (len(rep_models) - 1) / 2.0) * width,
            means,
            width=width * 0.92,
            color=col,
            alpha=0.9,
            label=lbl,
            yerr=[yerr_lo, yerr_hi],
            error_kw={"ecolor": "#222222", "elinewidth": 0.9, "capsize": 2},
            zorder=3,
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([JET_LABELS[c] for c in CLASSES], fontsize=9.5)
    ax2.set_ylabel("Background Rejection (1 / FPR at 50% signal eff.)")
    ax2.set_title("B. Background Rejection @ 50% Signal Eff. (5-seed range)")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.94)

    fig.suptitle(
        "Chart 2: Which Jet Types Suffer First Under Compression?",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = RESULTS_DIR / "chart2_loss_by_jet_type.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] Saved {out_path}")
    return out_path


def plot_chart3_calibration(summary: dict[str, Any]) -> Path:
    rows = summary["models"]
    by_name = {r["name"]: r for r in rows}
    lr = by_name["logreg"]
    non_lr = [r for r in rows if r["name"] != "logreg"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(17.0, 5.5), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]}
    )

    # Panel A: Overall 15-bin ECE (%) vs Effective Model Size (zoomed without LogReg outlier)
    for r in non_lr:
        st = FAMILY_STYLE[r["family"]]
        ax1.errorbar(
            r["effective_size_kb"],
            r["ece_mean"] * 100.0,
            yerr=[
                [(r["ece_mean"] - r["ece_min"]) * 100.0],
                [(r["ece_max"] - r["ece_mean"]) * 100.0],
            ],
            fmt=st["marker"],
            color=st["color"],
            ecolor=st["color"],
            capsize=3.5,
            markersize=7.2,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )
    a_targets = {
        "mlp_64_32_32_qat4": (5.0, 1.24, "left"),
        "mlp_64_32_32_pruned90": (5.4, 0.94, "left"),
        "mlp_64_32_32_qat6": (11.0, 0.72, "left"),
        "mlp_64_32_32_onnx_int8": (16.0, 0.50, "left"),
        "mlp_64_32_32": (17.0, 0.14, "center"),
        "mlp_16_8_8_qat8": (0.70, 1.15, "center"),
        "mlp_32_16_16_qat6": (1.05, 0.15, "center"),
        "hist_gbdt": (2600.0, 0.62, "right"),
    }
    for k, (tx, ty, ha) in a_targets.items():
        if k in by_name:
            r = by_name[k]
            ax1.annotate(
                r["label"],
                xy=(r["effective_size_kb"], r["ece_mean"] * 100.0),
                xytext=(tx, ty),
                fontsize=7.3,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=1, shrinkB=4),
            )
    ax1.text(
        0.97,
        0.95,
        f"LogReg off-scale:\nECE = {lr['ece_mean']*100:.2f}% (0.33 KiB)",
        transform=ax1.transAxes,
        fontsize=7.4,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F5F5F5", ec="#BBBBBB", lw=0.7),
    )
    ax1.set_xscale("log")
    ax1.set_ylim(0.0, 1.65)
    ax1.set_xlabel("Effective Model Size (KiB, log)")
    ax1.set_ylabel("15-Bin Top-Label ECE (%)")
    ax1.set_title("A. Overall Calibration Error (ECE)")

    # Panel B: Signed overconfidence gap (mean conf - accuracy, pp)
    ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=1)
    ax2.axhspan(0.0, 1.8, color="#B22222", alpha=0.04, zorder=0)
    ax2.axhspan(-1.5, 0.0, color="#0055AA", alpha=0.04, zorder=0)
    for r in non_lr:
        st = FAMILY_STYLE[r["family"]]
        ax2.errorbar(
            r["effective_size_kb"],
            r["signed_overconf_mean"] * 100.0,
            yerr=[
                [(r["signed_overconf_mean"] - r["signed_overconf_min"]) * 100.0],
                [(r["signed_overconf_max"] - r["signed_overconf_mean"]) * 100.0],
            ],
            fmt=st["marker"],
            color=st["color"],
            ecolor=st["color"],
            capsize=3.5,
            markersize=7.2,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )
    b_targets = {
        "mlp_64_32_32_qat4": (5.2, 1.05, "left"),
        "mlp_64_32_32_pruned90": (5.5, -0.78, "left"),
        "mlp_64_32_32_onnx_int8": (16.0, 0.56, "left"),
        "mlp_64_32_32": (24.0, -0.35, "left"),
        "mlp_16_8_8_qat8": (0.70, 0.98, "center"),
        "mlp_32_16_16_qat6": (1.15, -0.46, "center"),
        "hist_gbdt": (2600.0, -0.48, "right"),
    }
    for k, (tx, ty, ha) in b_targets.items():
        if k in by_name:
            r = by_name[k]
            ax2.annotate(
                r["label"],
                xy=(r["effective_size_kb"], r["signed_overconf_mean"] * 100.0),
                xytext=(tx, ty),
                fontsize=7.3,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=1, shrinkB=4),
            )
    ax2.text(0.03, 0.95, "↑ Overconfident", transform=ax2.transAxes, fontsize=8, color="#B22222", va="top")
    ax2.text(0.03, 0.05, "↓ Underconfident", transform=ax2.transAxes, fontsize=8, color="#0055AA", va="bottom")
    ax2.text(
        0.97,
        0.95,
        f"LogReg off-scale:\ngap = {lr['signed_overconf_mean']*100:+.2f} pp (underconf.)",
        transform=ax2.transAxes,
        fontsize=7.4,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F5F5F5", ec="#BBBBBB", lw=0.7),
    )
    ax2.set_xscale("log")
    ax2.set_ylim(-1.4, 1.7)
    ax2.set_xlabel("Effective Model Size (KiB, log)")
    ax2.set_ylabel("Mean Confidence − Accuracy (pp)")
    ax2.set_title("B. Signed Overconfidence Gap")

    # Panel C: Per-jet-type 15-bin classwise ECE (%) heatmap (excl. LogReg so 0.17–1.33% pops clearly)
    heat_keys = [
        k
        for k in (
            "mlp_64_32_32",
            "mlp_64_32_32_onnx_int8",
            "mlp_64_32_32_qat8",
            "mlp_64_32_32_qat6",
            "mlp_64_32_32_qat4",
            "mlp_64_32_32_pruned50",
            "mlp_64_32_32_pruned75",
            "mlp_64_32_32_pruned90",
            "mlp_32_16_16",
            "mlp_32_16_16_qat8",
            "mlp_32_16_16_qat6",
            "mlp_16_8_8",
            "mlp_16_8_8_qat8",
            "hist_gbdt",
        )
        if k in by_name
    ]
    mat = np.zeros((len(heat_keys), len(CLASSES)), dtype=np.float64)
    for i, k in enumerate(heat_keys):
        for j, cls in enumerate(CLASSES):
            mat[i, j] = by_name[k]["classwise_ece"][cls]["mean"] * 100.0

    im = ax3.imshow(mat, cmap="YlOrRd", vmin=0.15, vmax=float(np.max(mat)), aspect="auto")
    ax3.grid(False)
    ax3.set_xticks(np.arange(len(CLASSES)))
    ax3.set_xticklabels(CLASSES, fontsize=9.5)
    ax3.set_yticks(np.arange(len(heat_keys)))
    ax3.set_yticklabels([by_name[k]["label"] for k in heat_keys], fontsize=8.3)
    ax3.set_title("C. Classwise 15-Bin ECE (%) by Jet Type")
    vmax = float(np.max(mat))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax3.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.4,
                color="white" if v > vmax * 0.62 else "#111111",
            )
    cbar = fig.colorbar(im, ax=ax3, shrink=0.82, pad=0.03)
    cbar.set_label("Classwise ECE (%)")

    # Shared family legend + LogReg footnote along bottom
    handles = [
        Line2D(
            [0],
            [0],
            marker=st["marker"],
            color=st["color"],
            linestyle="none",
            markersize=7,
            label=st["label"],
        )
        for fam, st in FAMILY_STYLE.items()
        if any(r["family"] == fam for r in rows)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.3,
        bbox_to_anchor=(0.35, -0.07),
    )
    lr_cw = ", ".join(f"{c} {lr['classwise_ece'][c]['mean']*100:.2f}%" for c in CLASSES)
    fig.text(
        0.82,
        -0.05,
        f"LogReg classwise ECE (omitted from color scale): {lr_cw}",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#444444",
    )

    fig.suptitle(
        "Chart 3: Do Small or Compressed Jet Classifiers Become Overconfident? (NNs & HistGBDT)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_path = RESULTS_DIR / "chart3_calibration_overconfidence.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] Saved {out_path}")
    return out_path


def main() -> None:
    _configure_style()
    rows, qat_meta, timing = _collect_models()
    summary = build_summary(rows, qat_meta, timing)

    out_json = RESULTS_DIR / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[plots] Saved {out_json}")

    plot_chart1_accuracy_vs_size(summary)
    plot_chart2_loss_by_jet_type(summary)
    plot_chart3_calibration(summary)

    sm = summary["smallest_within_1pt_of_best_nn"]
    print(
        f"[plots] Smallest NN within 1 pp of best NN ({summary['best_nn']['label']}): "
        f"{sm['label']} at {sm['effective_size_kb']:.2f} KiB "
        f"({sm['compression_vs_64_32_32_fp32']:.1f}x smaller than 64-32-32 FP32, "
        f"acc={sm['acc_mean']*100:.2f}%, delta={sm['delta_vs_best_nn_pp']:+.2f} pp)"
    )


if __name__ == "__main__":
    main()

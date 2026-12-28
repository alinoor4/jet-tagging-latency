"""Write the interactive page (docs/index.html), the README's chart, and the PDF guide's HTML.

The page explains the findings, the guide holds every detail. All numbers in both come from results/*.json,
so the documents cannot drift from the experiments.

A browser turns build/guide.html into docs/jet-tagging-latency-guide.pdf. With Edge or Chrome:

    msedge --headless --no-pdf-header-footer --generate-pdf-document-outline
        --print-to-pdf=<full path to the PDF> file:///<full path to build/guide.html>
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
SCRATCH_GUIDE = ROOT / "build" / "guide.html"
PDF_FILENAME = "jet-tagging-latency-guide.pdf"
REPO_URL = "https://github.com/alinoor4/jet-tagging-latency"
SITE_URL = "https://alinoor4.github.io/jet-tagging-latency/"

CLASSES = ["g", "q", "t", "w", "z"]
CLASS_META = {
    "g": {
        "name": "Gluon (g)",
        "prongs": "1-prong (color octet)",
        "physics": "Broad QCD shower with higher constituent multiplicity and wider angular energy spread than quark jets; overlaps heavily with quark jets.",
    },
    "q": {
        "name": "Quark (q)",
        "prongs": "1-prong (color triplet)",
        "physics": "Narrower QCD shower than gluons; intrinsically hardest jet class to isolate from background (lowest baseline rejection: {q_rejection:.1f}×).",
    },
    "t": {
        "name": "Top quark (t)",
        "prongs": "3-prong (t → bW → bqq′)",
        "physics": "High-mass hadronic decay (~173 GeV) with three distinct subjets; relies on nonlinear combinations of mass and energy correlation ratios.",
    },
    "w": {
        "name": "W boson (w)",
        "prongs": "2-prong (W → qq′)",
        "physics": "Boosted two-prong decay with a mass peak near 80.4 GeV, only 11 GeV below the Z; loses {w_loss:.1f} points of recall with 4-bit weights.",
    },
    "z": {
        "name": "Z boson (z)",
        "prongs": "2-prong (Z → qq̄)",
        "physics": "Boosted two-prong decay with a mass peak near 91.2 GeV; has the highest baseline rejection ({z_rejection:.1f}×) and loses {z_loss:.1f}% of it with 4-bit weights.",
    },
}

FAMILY_LABEL = {
    "baseline": "Baseline",
    "mlp_fp32": "Reference MLP",
    "mlp_small": "Small MLP (FP32)",
    "onnx_ptq": "ONNX INT8 PTQ",
    "pruned": "Unstructured Pruning",
    "qat": "PQuantML QAT",
    "qat_small": "Compact QAT",
}

FEATURES = {
    "zlogz": "Σ z log z, where z is the share of the jet that each particle carries",
    "c1_b0_mmdt": "C<sub>1</sub> with β = 0: radiation around a single prong",
    "c1_b1_mmdt": "C<sub>1</sub> with β = 1",
    "c1_b2_mmdt": "C<sub>1</sub> with β = 2",
    "c2_b1_mmdt": "C<sub>2</sub> with β = 1: radiation around two prongs",
    "c2_b2_mmdt": "C<sub>2</sub> with β = 2",
    "d2_b1_mmdt": "D<sub>2</sub> with β = 1: low for a jet with two prongs, such as W and Z",
    "d2_b2_mmdt": "D<sub>2</sub> with β = 2",
    "d2_a1_b1_mmdt": "D<sub>2</sub> with α = 1, β = 1: the same numbers as <code>d2_b1_mmdt</code> in every row",
    "d2_a1_b2_mmdt": "D<sub>2</sub> with α = 1, β = 2",
    "m2_b1_mmdt": "M<sub>2</sub> with β = 1: another measure of two prongs",
    "m2_b2_mmdt": "M<sub>2</sub> with β = 2",
    "n2_b1_mmdt": "N<sub>2</sub> with β = 1: the measure of two prongs that CMS often uses",
    "n2_b2_mmdt": "N<sub>2</sub> with β = 2",
    "mass_mmdt": "Mass in GeV, with peaks near 80 for W, 91 for Z and 173 for top",
    "multiplicity": "Number of particles, highest for gluon and top",
}


def load_json(name: str) -> dict[str, Any]:
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def fmt_ratio(r: dict[str, Any], ref_kb: float) -> str:
    if r["name"] == "hist_gbdt":
        return f"{r['effective_size_kb'] / ref_kb:.0f}× larger"
    return f"{r['compression_vs_64_32_32_fp32']:.1f}×"


def fmt_size(kb: float) -> str:
    if kb >= 100:
        return f"{kb:,.1f}"
    if kb >= 1:
        return f"{kb:.3f}"
    return f"{kb:.3f}"


def fmt_signed(val: float, digits: int = 2) -> str:
    s = f"{val:+.{digits}f}"
    return s.replace("-", "−")


# Colour group per family, then the side and anchor of each dot's label, picked so that no two labels
# collide. On the page only the "named" ones show, and the one that is chosen.
GROUP = {
    "mlp_fp32": "fp",
    "mlp_small": "fp",
    "onnx_ptq": "qt",
    "qat": "qt",
    "qat_small": "qt",
    "pruned": "pr",
    "baseline": "bl",
}
GROUP_LABEL = {"fp": "Full precision", "qt": "Quantized", "pr": "Pruned"}
DOT_LABEL = {
    "mlp_16_8_8_qat8": ("below", "start", "named"),
    "mlp_32_16_16_qat6": ("above", "middle", ""),
    "mlp_32_16_16_qat8": ("above", "middle", ""),
    "mlp_16_8_8": ("above", "end", ""),
    "mlp_64_32_32_qat4": ("right", "start", "named"),
    "mlp_64_32_32_pruned90": ("right", "start", "named"),
    "mlp_64_32_32_qat6": ("below", "middle", ""),
    "mlp_64_32_32_qat8": ("above", "end", ""),
    "mlp_64_32_32_onnx_int8": ("below", "start", ""),
    "mlp_64_32_32_pruned75": ("above", "end", ""),
    "mlp_32_16_16": ("right", "start", ""),
    "mlp_64_32_32_pruned50": ("right", "start", ""),
    "mlp_64_32_32": ("above", "end", "named"),
}
JET_NAME = {"g": "Gluon", "q": "Quark", "t": "Top", "w": "W", "z": "Z"}
JET_PRONGS = {  # angle, spread and number of lines per prong
    "g": [(0, 84, 9)],
    "q": [(0, 28, 5)],
    "t": [(-42, 12, 3), (0, 12, 3), (42, 12, 3)],
    "w": [(-21, 12, 3), (21, 12, 3)],
    "z": [(-26, 12, 3), (26, 12, 3)],
}


def jet_drawing(c: str) -> str:
    path = ""
    for angle, spread, n in JET_PRONGS[c]:
        for i in range(n):
            a = math.radians(angle - spread / 2 + spread * i / (n - 1))
            length = 22 if i % 2 else 27
            path += f"M16 30L{16 + length * math.sin(a):.1f} {30 - length * math.cos(a):.1f}"
    return f'<svg class="jet" viewBox="0 0 32 32" aria-hidden="true"><path d="{path}"/></svg>'


def tint(v: float, top: float) -> str:
    """Grey at zero, towards red for a loss and blue for a gain."""
    pole = (0xEC, 0x46, 0x47) if v < 0 else (0x25, 0x7D, 0xE0)
    return "#" + "".join(f"{round(0xF3 + (p - 0xF3) * 0.62 * min(1, abs(v) / top)):02x}" for p in pole)


def build_html(
    summary: dict[str, Any],
    timing: dict[str, Any],
    ds: dict[str, Any],
    onnx_ptq: dict[str, Any],
    qat: dict[str, Any],
    pruning: dict[str, Any],
    trained: dict[str, Any],
    demo: dict[str, Any],
) -> tuple[str, str, str]:
    """Return the page, the guide and the README's chart."""
    models = summary["models"]
    by_name = {m["name"]: m for m in models}
    ref = by_name["mlp_64_32_32"]
    ref_kb = ref["effective_size_kb"]
    win = by_name[summary["smallest_within_1pt_of_best_nn"]["name"]]
    strict = by_name["mlp_32_16_16_qat8"]
    small = by_name["mlp_16_8_8"]
    q4 = by_name["mlp_64_32_32_qat4"]
    p90 = by_name["mlp_64_32_32_pruned90"]
    ptq = by_name["mlp_64_32_32_onnx_int8"]
    logreg, gbdt = by_name["logreg"], by_name["hist_gbdt"]
    nets = [m for m in models if m["family"] != "baseline"]
    compressed = [m for m in nets if m is not ref]
    steady = [m for m in compressed if m is not q4 and m is not p90]
    limit = ref["acc_mean"] - 0.01
    impact = summary["jet_type_compression_impact"]

    def pct(v: float) -> str:
        return f"{v * 100:.2f}"

    def seeds(m: dict[str, Any], key: str, signed: bool = False) -> str:
        if m["n_seeds"] == 1:
            return "single run"
        lo, hi = m[f"{key}_min"] * 100, m[f"{key}_max"] * 100
        return f"{fmt_signed(lo)} to {fmt_signed(hi)}" if signed else f"{lo:.2f}–{hi:.2f}"

    def tag(m: dict[str, Any], classes: str = "") -> str:
        return f'class="{classes}{" on" if m is win else ""}" data-m="{m["name"]}"'

    def label(m: dict[str, Any]) -> str:
        return html.escape(m["label"])

    def recall(m: dict[str, Any], c: str) -> float:
        return (m["per_class_accuracy"][c]["mean"] - ref["per_class_accuracy"][c]["mean"]) * 100

    def rejection(m: dict[str, Any], c: str) -> float:
        return (m["bg_rejection_at_50"][c]["mean"] / ref["bg_rejection_at_50"][c]["mean"] - 1) * 100

    runs = {**trained["models"], **onnx_ptq["models"], **pruning["models"], **qat["models"]}

    def per_seed(m: dict[str, Any], key: str) -> list[Any]:
        return [run["metrics"][key] for run in runs[m["name"]]["per_seed"]]

    def size(m: dict[str, Any]) -> int:
        return math.floor(m["effective_size_kb"] * 1024 + 0.5)

    def true_gap(c: str) -> list[float]:
        return sorted(m["signed_gap_true"][c]["mean"] * 100 for m in nets)

    ref_bytes, win_bytes = round(ref_kb * 1024), round(win["effective_size_kb"] * 1024)

    # The prose says these things in words, so results that contradict one must stop the build.
    assert summary["best_overall"]["name"] == ref["name"]
    assert win["acc_min"] < limit <= win["acc_mean"]
    assert strict is min((m for m in nets if m["acc_min"] >= limit), key=lambda m: m["effective_size_kb"])
    assert 4 <= q4["effective_size_kb"] / win["effective_size_kb"] < 4.5
    assert 1.9 < q4["ece_mean"] / win["ece_mean"] < 2.1
    assert 154 * 114 == ref_bytes and 25 * 21 == win_bytes  # the two grids in the opening
    assert all(f(q4, c) < f(win, c) for f in (recall, rejection) for c in CLASSES)
    assert p90["signed_overconf_max"] < 0
    assert sorted(CLASSES, key=lambda c: impact[c]["mean_acc_delta_pp"])[:2] == ["g", "w"]
    assert sorted(CLASSES, key=lambda c: impact[c]["mean_bg_rej_delta_pct"])[:2] == ["t", "z"]
    assert true_gap("w")[0] > 0 < true_gap("z")[0] and true_gap("q")[-1] < 0 > true_gap("g")[-1]
    for c in CLASSES:
        for change, kind in ((recall, "acc_delta_pp"), (rejection, "bg_rej_delta_pct")):
            values = [change(m, c) for m in compressed]
            assert math.isclose(sum(values) / len(values), impact[c][f"mean_{kind}"], abs_tol=1e-6)
            assert math.isclose(min(values), impact[c][f"worst_{kind}"], abs_tol=1e-6)

    # Accuracy against size. Percentage coordinates let the chart fit any width with its text at full size.
    x0, x1, y0, y1 = math.log10(0.4), math.log10(22), 74.25, 77.15

    def sx(kb: float) -> str:
        return f"{(math.log10(kb) - x0) / (x1 - x0) * 100:.2f}%"

    def sy(acc: float) -> str:
        return f"{(y1 - acc) / (y1 - y0) * 100:.2f}%"

    axes = f'<rect class="zone" width="100%" height="{sy(limit * 100)}"/>'
    for t in (74.5, 75, 75.5, 76, 76.5, 77):
        axes += (
            f'<line class="grid" x1="0" x2="100%" y1="{sy(t)}" y2="{sy(t)}"/>'
            f'<text x="0" dx="-8" y="{sy(t)}" dy="4" text-anchor="end">{t:.1f}</text>'
        )
    for t in (0.5, 1, 2, 5, 10, 20):
        axes += f'<text x="{sx(t)}" y="100%" dy="20" text-anchor="middle">{t:g}</text>'
    axes += (
        '<text x="0" dx="-36" y="0" dy="-22">Accuracy (%)</text>'
        '<text x="100%" y="100%" dy="42" text-anchor="end">Effective size (KiB, log scale)</text>'
        f'<line class="limit" x1="0" x2="100%" y1="{sy(limit * 100)}" y2="{sy(limit * 100)}"/>'
        f'<text x="100%" y="{sy(limit * 100)}" dy="17" text-anchor="end">1 pp below the best ({pct(limit)}%)</text>'
    )

    def network_dots(name: Any, ring: str) -> str:
        marks = ""
        for m in nets:
            x, y = sx(m["effective_size_kb"]), sy(m["acc_mean"] * 100)
            top, bottom = sy(m["acc_max"] * 100), sy(m["acc_min"] * 100)
            side, anchor, shown = DOT_LABEL[m["name"]]
            ty, dy = {"above": (top, -11), "below": (bottom, 20), "right": (y, 4)}[side]
            dx = 14 if side == "right" else {"start": -6, "middle": 0, "end": 6}[anchor]
            classes = f'pt {GROUP[m["family"]]} {shown}'.strip()
            marks += (
                f'<g {tag(m, classes)}>'
                f'<line class="range" x1="{x}" x2="{x}" y1="{top}" y2="{bottom}"/>'
                f'<circle class="dot" cx="{x}" cy="{y}" r="6.5"/>{ring.format(x=x, y=y)}'
                f'<text x="{x}" dx="{dx}" y="{ty}" dy="{dy}" text-anchor="{anchor}">{name(m)}{" (best)" if m is ref else ""}</text></g>'
            )
        return marks

    chart = axes + network_dots(label, '<circle class="ring" cx="{x}" cy="{y}" r="9.5"/>')

    # Change per jet type
    jet_heads = "".join(f'<th scope="col">{jet_drawing(c)}{JET_NAME[c]}</th>' for c in CLASSES)

    def heat(kind: str, caption: str, unit: str, base_unit: str, base: list[str], change: Any, digits: int) -> str:
        top = max(abs(change(m, c)) for m in compressed for c in CLASSES)

        def shown(v: float) -> str:
            return fmt_signed(v, digits) if round(v, digits) else f"{0:.{digits}f}"

        rows = ""
        for m in compressed:
            cells = "".join(
                f'<td class="d" style="background:{tint(change(m, c), top)}">{shown(change(m, c))}</td>'
                for c in CLASSES
            )
            rows += f'<tr {tag(m)}><th scope="row">{label(m)}</th>{cells}</tr>\n'
        mean = "".join(
            f"<td>{shown(sum(change(m, c) for m in compressed) / len(compressed))}</td>" for c in CLASSES
        )
        return f"""<table class="heat {kind}"><caption class="sr">{caption}</caption>
<thead><tr><th scope="col">Change in {kind} ({unit})</th>{jet_heads}</tr></thead>
<tbody><tr class="plain"><th scope="row">Reference {kind} ({base_unit})</th>{"".join(f"<td>{b}</td>" for b in base)}</tr>
{rows}</tbody>
<tfoot><tr><th scope="row">Average of {len(compressed)}</th>{mean}</tr></tfoot></table>"""

    heat_recall = heat(
        "recall",
        "Change in recall per jet type, in percentage points",
        "pp",
        "%",
        [pct(ref["per_class_accuracy"][c]["mean"]) for c in CLASSES],
        recall,
        2,
    )
    heat_rejection = heat(
        "rejection",
        "Change in background rejection per jet type, in percent",
        "%",
        "×",
        [f'{ref["bg_rejection_at_50"][c]["mean"]:.1f}' for c in CLASSES],
        rejection,
        1,
    )
    def per_jet_table(caption: str, row: Any) -> str:
        heads = "".join(f'<th scope="col">{JET_NAME[c]}</th>' for c in CLASSES)
        rows = "".join(f'<tr {tag(m)}><th scope="row">{label(m)}</th>{row(m)}</tr>\n' for m in models)
        return f"""<div class="scroll" tabindex="0" role="region" aria-label="{caption}"><table><caption class="sr">{caption}</caption>
<thead><tr><th scope="col">Model</th>{heads}</tr></thead><tbody>
{rows}</tbody></table></div>"""

    def rejection_cells(m: dict[str, Any]) -> str:
        cells = ""
        for c in CLASSES:
            r = m["bg_rejection_at_50"][c]
            span = "" if m["n_seeds"] == 1 else f' <small>{r["min"]:.1f}–{r["max"]:.1f}</small>'
            cells += f'<td><b>{r["mean"]:.1f}</b>{span}</td>'
        return cells

    rejection_table = per_jet_table("Background rejection by jet type, mean and seed range", rejection_cells)

    # Calibration: one strip per model and measure
    scales = {"ece": (0, 1.6, (0, 0.5, 1, 1.5)), "signed_overconf": (-1.6, 1.6, (-1, 0, 1))}

    def strip(key: str, m: dict[str, Any] | None = None) -> str:
        lo, hi, ticks = scales[key]

        def pos(v: float) -> str:
            return f"{(v - lo) / (hi - lo) * 100:.2f}%"

        if m is None:
            names = [f"{t:g}" if lo == 0 or t == 0 else fmt_signed(t, 0) for t in ticks]
            marks = "".join(
                f'<text x="{pos(t)}" y="16" text-anchor="middle">{n}</text>' for t, n in zip(ticks, names)
            )
            return f'<svg class="strip">{marks}</svg>'
        marks = "".join(
            f'<line class="tick{" zero" if t == 0 else ""}" x1="{pos(t)}" x2="{pos(t)}" y1="0" y2="100%"/>' for t in ticks
        )
        mean = m[f"{key}_mean"] * 100
        if mean > hi:
            marks += '<text x="100%" y="50%" dy="4" text-anchor="end">off scale →</text>'
        elif mean < lo:
            marks += '<text x="0" y="50%" dy="4">← off scale</text>'
        else:
            a, b = pos(m[f"{key}_min"] * 100), pos(m[f"{key}_max"] * 100)
            marks += (
                f'<line class="range" x1="{a}" x2="{b}" y1="50%" y2="50%"/>'
                f'<circle class="dot" cx="{pos(mean)}" cy="50%" r="5.5"/>'
            )
        return f'<svg class="strip {GROUP[m["family"]]}" aria-hidden="true">{marks}</svg>'

    cal_rows = "".join(
        f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
        f'<td><div class="m"><b>{pct(m["ece_mean"])}</b>{strip("ece", m)}</div></td>'
        f'<td><div class="m"><b>{fmt_signed(m["signed_overconf_mean"] * 100)}</b>{strip("signed_overconf", m)}</div></td></tr>\n'
        for m in models
    )

    # Timing
    runs_timed = timing["models"]
    base = runs_timed["mlp_64_32_32_fp32"]

    def versus(ours: float, theirs: float) -> str:
        return f"{theirs / ours:.2f}× faster" if ours <= theirs else f"{ours / theirs:.2f}× slower"

    slowest = max(r["single_jet"]["median_us"] for r in runs_timed.values())
    time_rows = ""
    for key, m in (
        ("mlp_64_32_32_fp32", ref),
        ("mlp_64_32_32_int8", ptq),
        ("mlp_32_16_16_fp32", by_name["mlp_32_16_16"]),
        ("mlp_16_8_8_fp32", small),
    ):
        r = runs_timed[key]
        one, many = r["single_jet"], r["batch_1024"]
        is_base = r is base
        one_note = "" if is_base else f' <small>{versus(one["median_us"], base["single_jet"]["median_us"])}</small>'
        many_note = "" if is_base else f' <small>{versus(many["median_ms"], base["batch_1024"]["median_ms"])}</small>'
        time_rows += (
            f'<tr {tag(m, GROUP[m["family"]])}><th scope="row">{label(m)}</th>'
            f'<td><b>{one["median_us"]:.2f}</b>{one_note}'
            f'<span class="bar" style="width:{one["median_us"] / slowest * 100:.1f}%"></span></td>'
            f'<td><b>{many["median_ms"]:.4f}</b>{many_note}'
            f'<span class="bar" style="width:{many["median_ms"] / base["batch_1024"]["median_ms"] * 100:.1f}%"></span></td>'
            f'<td>{one["p95_us"]:.2f}</td><td>{many["p95_ms"]:.4f}</td><td>{many["per_jet_median_us"]:.3f}</td>'
            f'<td>{many["throughput_jets_per_s"] / 1e6:.2f}M</td><td>{r["disk_size_kb"]:.2f}</td></tr>\n'
        )
    int8, tiny = runs_timed["mlp_64_32_32_int8"], runs_timed["mlp_16_8_8_fp32"]
    int8_single = int8["single_jet"]["median_us"] / base["single_jet"]["median_us"]
    int8_batch = base["batch_1024"]["median_ms"] / int8["batch_1024"]["median_ms"]
    tiny_batch = base["batch_1024"]["median_ms"] / tiny["batch_1024"]["median_ms"]
    assert int8_single > 1 < int8_batch < tiny_batch

    # Every model
    guide_model_rows = ""
    for m in models:
        cells = [
            fmt_size(m["effective_size_kb"]),
            fmt_ratio(m, ref_kb),
            f'<b>{pct(m["acc_mean"])}</b> <small>{seeds(m, "acc")}</small>',
            "0.00" if m is ref else fmt_signed(m["delta_acc_vs_ref_pp"]),
            f'<b>{pct(m["ece_mean"])}</b> <small>{seeds(m, "ece")}</small>',
            f'<b>{fmt_signed(m["signed_overconf_mean"] * 100)}</b> <small>{seeds(m, "signed_overconf", True)}</small>',
        ]
        guide_model_rows += (
            f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
            + "".join(f"<td>{text}</td>" for text in cells)
            + "</tr>\n"
        )
    key = f"""<ul class="key"><li class="fp">{GROUP_LABEL["fp"]}</li><li class="qt">{GROUP_LABEL["qt"]}</li><li class="pr">{GROUP_LABEL["pr"]}</li></ul>"""
    cal_head = f"""<caption class="sr">Calibration error and confidence gap, mean of {win["n_seeds"]} seeds</caption>
<thead><tr><th scope="col">Smallest first</th><th scope="col" class="left">Calibration error, ECE (%)</th><th scope="col" class="left">Confidence gap (pp)</th></tr>
<tr aria-hidden="true"><td></td><td><div class="m"><b></b>{strip("ece")}</div></td><td><div class="m"><b></b>{strip("signed_overconf")}</div></td></tr></thead>"""
    time_head = f"""<caption class="sr">Single-thread CPU timing</caption>
<thead><tr><th scope="col">Network (seed {timing["seed"]})</th><th scope="col" class="left">One jet, median (µs)</th><th scope="col" class="left">Batch of {base["batch_1024"]["batch_size"]:,}, median (ms)</th><th scope="col">One jet, p95 (µs)</th><th scope="col">Batch, p95 (ms)</th><th scope="col">Per jet (µs)</th><th scope="col">Jets per second</th><th scope="col">File (KiB)</th></tr></thead>"""

    # The PDF guide: every result, every method and the reasons, for someone who wants all of it.
    guide_css = (ROOT / "scripts" / "guide.css").read_text(encoding="utf-8")
    gaps = "".join(f"M{i} 0V114" for i in range(155)) + "".join(f"M0 {i}H154" for i in range(115))
    seed_heads = "".join(f'<th scope="col">{s}</th>' for s in trained["seeds"])
    jet_columns = "".join(f'<th scope="col">{JET_NAME[c]}</th>' for c in CLASSES)

    def signed(v: float, digits: int = 2) -> str:
        return fmt_signed(v, digits) if round(v, digits) else f"{0:.{digits}f}"

    def plain(v: float, digits: int = 0) -> str:
        return fmt_signed(v, digits).lstrip("+") if round(v, digits) else f"{0:.{digits}f}"

    def shaded(v: float, top: float, text: str) -> str:
        return f'<td class="d" style="background:{tint(v, top)}">{text}</td>'

    order = "size steps jets labels calibration timing models types data networks compression bytes measures limits sources run".split()

    def chapter(name: str) -> str:
        return f'<a href="#{name}">chapter {order.index(name) + 1}</a>'

    # What each step costs, seed by seed. LogReg has one run to set against all seeds.
    def step(a: dict[str, Any], b: dict[str, Any]) -> list[float]:
        before, after = per_seed(a, "overall_accuracy"), per_seed(b, "overall_accuracy")
        return [(y - x) * 100 for x, y in zip(before, after * len(before) if len(after) == 1 else after)]

    def average(values: list[float]) -> float:
        return sum(values) / len(values)

    q8, q6 = by_name["mlp_64_32_32_qat8"], by_name["mlp_64_32_32_qat6"]
    mid, mid6 = by_name["mlp_32_16_16"], by_name["mlp_32_16_16_qat6"]
    p50, p75 = by_name["mlp_64_32_32_pruned50"], by_name["mlp_64_32_32_pruned75"]
    step_rows = ""
    for heading, pairs in (
        ("Fewer neurons", ((ref, mid), (mid, small), (small, logreg), (q8, strict), (strict, win))),
        ("Fewer bits", ((ref, ptq), (ref, q8), (q8, q6), (q6, q4), (mid, strict), (strict, mid6), (small, win))),
        ("Fewer weights", ((ref, p50), (p50, p75), (p75, p90))),
    ):
        step_rows += f'<tr class="group"><th scope="rowgroup" colspan="{4 + len(trained["seeds"])}">{heading}</th></tr>\n'
        for a, b in pairs:
            change = step(a, b)
            step_rows += (
                f'<tr><th scope="row">{label(a)} → {label(b)}</th><td>{size(a):,} → {size(b):,}</td>'
                f'<td>{size(a) / size(b):.1f}×</td><td><b>{signed(average(change))}</b></td>'
                + "".join(shaded(v, 2.5, signed(v)) for v in change)
                + "</tr>\n"
            )
    retrained = [v for a, b in ((ref, q8), (mid, strict), (small, win)) for v in step(a, b)]
    assert max(retrained) <= 0.005 and average(step(q8, strict)) > -0.5 > -2 > average(step(q8, q4))
    n_test = ds["split_sizes"]["test"]
    sampling = math.sqrt(ref["acc_mean"] * (1 - ref["acc_mean"]) / n_test) * 100

    # Where the jets of each type end up
    def confusion(m: dict[str, Any]) -> list[list[float]]:
        tables = per_seed(m, "confusion_matrix")
        return [[average([t[i][j] / sum(t[i]) * 100 for t in tables]) for j in range(5)] for i in range(5)]

    matrices = ""
    for m in models:
        rows = ""
        for i, row in enumerate(confusion(m)):
            cells = "".join(
                f'<td class="hit">{v:.1f}</td>' if i == j else shaded(-v, 20, f"{v:.1f}") for j, v in enumerate(row)
            )
            rows += f'<tr><th scope="row">{JET_NAME[CLASSES[i]]}</th>{cells}</tr>\n'
        matrices += f"""<table class="matrix{" on" if m is win else ""}"><caption>{label(m)}</caption>
<thead><tr><th></th>{jet_columns}</tr></thead><tbody>
{rows}</tbody></table>
"""

    def top_mistakes(m: dict[str, Any]) -> list[int]:
        return [max((j for j in range(5) if j != i), key=row.__getitem__) for i, row in enumerate(confusion(m))]

    G, Q, T, W, Z = range(5)
    assert all(top_mistakes(m) == [Q, G, G, Q, Q] for m in nets)
    mixed = confusion(ref)
    assert mixed[W][Z] < 2 and mixed[Z][W] < 7 and confusion(logreg)[W][Z] > 11 < confusion(logreg)[Z][W]
    typical_mass = demo["median_mass"]
    assert abs(typical_mass["w"]["q"] - typical_mass["q"]["q"]) < 1
    light = [
        sum(demo["spread"]["mass_mmdt 0-220"][c][:5]) / ds["class_counts"]["train"][c] * 100 for c in "wz"
    ]  # share below 10 GeV

    # Confidence minus accuracy in every bin and seed. Averages over seeds would hide it: they cancel.
    shown_bins = range(3, 15)

    def bins(m: dict[str, Any]) -> list[list[dict[str, float]]]:
        return [c["bins"] for c in per_seed(m, "calibration_overall")]

    bin_rows = ""
    for m in (ref, win, q4, p90, logreg):
        for s, run in enumerate(bins(m)):
            assert not any(run[b]["count"] for b in range(3))
            cells = ""
            for b in shown_bins:
                gap = (run[b]["avg_confidence"] - run[b]["avg_accuracy"]) * 100
                text = signed(gap, 1)
                cells += f'<td class="few">{text}</td>' if run[b]["count"] < 1000 else shaded(-gap, 5, text)
            name = f'<th scope="rowgroup" rowspan="{m["n_seeds"]}">{label(m)}</th>' if s == 0 else ""
            bin_rows += f'<tr{" class=first-of-model" if s == 0 else ""}>{name}<td>{trained["seeds"][s]}</td>{cells}</tr>\n'
    edges = [f"{b * 100 / 15:.0f}" for b in range(16)]
    bin_heads = "".join(f'<th scope="col">{edges[b]}–{edges[b + 1]}</th>' for b in shown_bins)
    q4_sides = [sum(1 for b in shown_bins if r[b]["count"] >= 1000 and r[b]["avg_accuracy"] < r[b]["avg_confidence"]) for r in bins(q4)]
    assert q4_sides[0] >= 10 and q4_sides[2] == 11 and q4_sides[4] <= 2  # seeds 42 and 44 too sure, 46 too modest

    def widest(m: dict[str, Any], kind: str) -> float:
        return max(abs(m[kind][c]["mean"]) for c in CLASSES) * 100

    assert widest(ref, "signed_gap_pred") < 0.5 and all(m["signed_gap_true"]["z"]["mean"] > 0.09 for m in nets)
    assert all(m["signed_gap_true"]["q"]["mean"] < -0.08 for m in nets)

    # ECE added up by hand, for one network and seed
    by_hand = bins(win)[0]
    parts = [r["count"] / n_test * abs(r["avg_accuracy"] - r["avg_confidence"]) * 100 for r in by_hand]
    assert math.isclose(sum(parts) / 100, per_seed(win, "calibration_overall")[0]["ece"], abs_tol=1e-9)
    hand_rows = "".join(
        f'<tr><th scope="row">{edges[b]}–{edges[b + 1]}%</th><td>{by_hand[b]["count"]:,}</td><td>{by_hand[b]["count"] / n_test * 100:.2f}</td>'
        f'<td>{by_hand[b]["avg_confidence"] * 100:.2f}</td><td>{by_hand[b]["avg_accuracy"] * 100:.2f}</td>'
        f'<td>{signed((by_hand[b]["avg_confidence"] - by_hand[b]["avg_accuracy"]) * 100)}</td><td>{parts[b]:.3f}</td></tr>\n'
        for b in shown_bins
    )

    # What every model is, and the measures the other tables leave out
    kind_rows = more_rows = ""
    for m in models:
        params = runs[m["name"]]["params"] if m is not gbdt else None
        bits = {"onnx_ptq": 8, "qat": None, "qat_small": None}.get(m["family"], 32) or qat["models"][m["name"]]["bit_width"]
        kind_rows += (
            f'<tr {tag(m)}><th scope="row">{label(m)}</th><td class="left">{FAMILY_LABEL[m["family"]]}</td>'
            + (
                f'<td>{bits}</td><td>{params["total_weights"]:,}</td><td>{params["nonzero_weights"]:,}</td><td>{params["total_biases"]}</td>'
                f'<td>{m["total_params"]:,}</td><td>{size(m):,}</td>'
                if params
                else f'<td class="left" colspan="4">trees with {gbdt["total_params"]:,} nodes, average of {gbdt["n_seeds"]} seeds</td><td>–</td><td>{size(m):,}</td>'
            )
            + "</tr>\n"
        )
        more_rows += (
            f'<tr {tag(m)}><th scope="row">{label(m)}</th><td>{average(per_seed(m, "macro_f1")) * 100:.2f}</td>'
            f'<td>{m["nll_mean"]:.4f}</td><td>{m["brier_mean"]:.4f}</td>'
            + "".join(f'<td>{m["roc_auc"][c]["mean"]:.4f}</td>' for c in CLASSES)
            + "</tr>\n"
        )

    def recall_cells(m: dict[str, Any]) -> str:
        cells = ""
        for c in CLASSES:
            r = m["per_class_accuracy"][c]
            span = "" if m["n_seeds"] == 1 else f' <small>{r["min"] * 100:.1f}–{r["max"] * 100:.1f}</small>'
            cells += f'<td><b>{r["mean"] * 100:.2f}</b>{span}</td>'
        return cells

    recall_table = per_jet_table("Recall by jet type (%), mean and seed range", recall_cells)
    type_rows = "".join(
        f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
        + "".join(f'<td>{pct(m["classwise_ece"][c]["mean"])}</td>' for c in CLASSES)
        + "".join(f'<td>{signed(m[kind][c]["mean"] * 100, 1)}</td>' for kind in ("signed_gap_pred", "signed_gap_true") for c in CLASSES)
        + "</tr>\n"
        for m in models
    )
    counts = ds["class_counts"]
    reject = {c: ref["bg_rejection_at_50"][c]["mean"] for c in CLASSES}
    assert min(reject, key=reject.get) == "q" and max(reject, key=reject.get) == "z"
    jet_facts = {
        "q_rejection": reject["q"],
        "z_rejection": reject["z"],
        "w_loss": -recall(q4, "w"),
        "z_loss": -rejection(q4, "z"),
    }
    jet_rows = "".join(
        f'<tr><th scope="row">{jet_drawing(c)}{JET_NAME[c]}</th><td class="left">{CLASS_META[c]["prongs"]}</td>'
        f'<td>{counts["total"][c]:,}</td><td>{counts["test"][c]:,}</td><td class="text">{CLASS_META[c]["physics"].format(**jet_facts)}</td></tr>\n'
        for c in CLASSES
    )
    feature_rows = "".join(
        f'<tr><td>{i}</td><th scope="row"><code>{name}</code></th><td class="text">{FEATURES[name]}</td>'
        f'<td>{f"{mean:.4f}".replace("-", "−")}</td><td>{scale:.4f}</td></tr>\n'
        for i, (name, mean, scale) in enumerate(zip(ds["feature_names"], ds["scaler_mean"], ds["scaler_scale"]), 1)
    )
    net_rows = ""
    for m, layers in (
        (ref, (16, 64, 32, 32, 5)),
        (mid, (16, 32, 16, 16, 5)),
        (small, (16, 16, 8, 8, 5)),
        (logreg, (16, 5)),
    ):
        weights, biases = sum(a * b for a, b in zip(layers, layers[1:])), sum(layers[1:])
        assert weights + biases == m["total_params"]
        by_layer = " + ".join(f"{(a + 1) * b:,}" for a, b in zip(layers, layers[1:]))
        net_rows += (
            f'<tr><th scope="row">{label(m)}</th><td class="left">{" → ".join(map(str, layers))}</td><td class="left">{by_layer}</td><td>{weights:,}</td>'
            f'<td>{biases}</td><td>{m["total_params"]:,}</td><td>{fmt_size(m["effective_size_kb"])}</td></tr>\n'
        )
    check_rows = ""
    for m in nets:
        if m["name"] in qat["models"]:
            run = qat["models"][m["name"]]
            found = run["quantization_check_seed0"]
            columns = (
                [str(x["max_unique_per_channel"]) for x in found["weights"].values()],
                [str(x["unique_levels_in_sample"]) for x in found["activations"].values()],
                [f'{x["i_bits"]:.0f}+{x["f_bits"]:.0f}' for x in found["activations"].values()],
            )
            check_rows += (
                f'<tr {tag(m)}><th scope="row">{label(m)}</th><td>{2 ** run["bit_width"]}</td>'
                + "".join(f'<td>{" / ".join(column)}</td>' for column in columns)
                + "</tr>\n"
            )
    int8_file = onnx_ptq["models"]["mlp_64_32_32_onnx_int8"]["size"]
    parity = max(run["max_diff_vs_pytorch"] for run in onnx_ptq["fp32_onnx_parity"]["per_seed"])
    probe = onnx_ptq["format_probe_seed0"]
    assert probe["QDQ"] == probe["QOperator"]
    zeros = [f'{m["per_seed"][0]["prune_info"]["actual_weight_sparsity"] * 100:.2f}' for m in pruning["models"].values()]

    # One neuron of the large network in every version, and the grid each version has to stay on
    inputs_1_to_16 = "".join(f'<th scope="col">{i}</th>' for i in range(1, 17))
    neuron_rows = ""
    for m in (ref, ptq, q8, q6, q4, p50, p75, p90):
        cell = demo["neuron"][m["name"]]
        grid = f'{cell["step"]:.4f}'.rstrip("0") if "step" in cell else "–"
        neuron_rows += (
            f'<tr><th scope="row">{label(m)}</th><td>{grid}</td>'
            + "".join(f'<td{"" if v else " class=none"}>{signed(v) if v else "·"}</td>' for v in cell["weights"])
            + "</tr>\n"
        )
    assert [demo["neuron"][m["name"]]["step"] for m in (q8, q6, q4)] == [1 / 64, 1 / 16, 1 / 4]

    # The smallest network, printed whole, and one jet worked through it
    net, jet = demo["network"], demo["typical_w"]

    def forward(inputs: list[int]) -> list[list[float]]:
        """The scaled features, then what every layer makes of them."""
        outputs = [[v / 2 ** net["input_fraction_bits"] for v in inputs]]
        for i, layer in enumerate(net["layers"]):
            sums = [
                sum(w * x for w, x in zip(row, outputs[-1])) / 2**f + b / 2 ** layer["bias_fraction_bits"]
                for row, f, b in zip(layer["weights"], layer["weight_fraction_bits"], layer["biases"])
            ]
            outputs.append(sums if i == 3 else [min(math.floor(max(v, 0) * 16 + 0.5), 255) / 16 for v in sums])
        return outputs

    outputs = forward(jet["inputs"][0])
    scaled, scores = outputs[0], outputs[-1]
    chances = [math.exp(v) / sum(map(math.exp, scores)) for v in scores]
    assert all(abs(a - b) < 1e-4 for a, b in zip(chances, jet["small"][0])) and jet["types"] == "w"
    assert sum(len(layer["biases"]) + sum(map(len, layer["weights"])) for layer in net["layers"]) == win_bytes
    assert net["moved"] == 0  # "just as the trained network did"

    # The same jet with one feature changed: where does the answer turn?
    i_mass, i_count = ds["feature_names"].index("mass_mmdt"), ds["feature_names"].index("multiplicity")

    def answer(i: int, value: float) -> str:
        inputs = list(jet["inputs"][0])
        inputs[i] = math.floor((value - ds["scaler_mean"][i]) / ds["scaler_scale"][i] * 2 ** net["input_fraction_bits"] + 0.5)
        return CLASSES[max(range(5), key=forward(inputs)[-1].__getitem__)]

    z_from = next(v / 10 for v in range(800, 950) if answer(i_mass, v / 10) != "w")
    g_from = next(v for v in range(40, 110) if answer(i_count, v) != "w")
    assert answer(i_mass, z_from) == "z" and answer(i_count, g_from) == "g"

    first = net["layers"][0]
    n0 = max(range(16), key=outputs[1].__getitem__)  # the neuron that reacts most to this jet
    steps = [w / 2 ** first["weight_fraction_bits"][n0] * x for w, x in zip(first["weights"][n0], scaled)]
    bias = first["biases"][n0] / 2 ** first["bias_fraction_bits"]
    work_rows = "".join(
        f'<tr><td>{i}</td><th scope="row"><code>{name}</code></th><td>{plain(x * sd + mean, 1 if sd > 5 else 4)}</td><td>{plain(x, 4)}</td>'
        f'<td>{plain(w)}/{2 ** first["weight_fraction_bits"][n0]}</td><td>{plain(s, 4)}</td></tr>\n'
        for i, (name, x, w, s, mean, sd) in enumerate(
            zip(ds["feature_names"], scaled, first["weights"][n0], steps, ds["scaler_mean"], ds["scaler_scale"]), 1
        )
    )

    def layer_table(number: int, name: str) -> str:
        layer = net["layers"][number]
        rows = "".join(
            f'<tr><th scope="row">{JET_NAME[CLASSES[i]] if number == 3 else i + 1}</th>'
            + "".join(f"<td>{plain(w)}</td>" for w in row)
            + f"<td class=bias>{plain(b)}</td><td class=by>{2**f}</td></tr>\n"
            for i, (row, b, f) in enumerate(zip(layer["weights"], layer["biases"], layer["weight_fraction_bits"]))
        )
        heads = "".join(f'<th scope="col">{i + 1}</th>' for i in range(len(layer["weights"][0])))
        return f"""<table class="ints"><caption>{name}</caption><thead><tr><th></th>{heads}<th scope="col">bias</th><th scope="col">÷</th></tr></thead><tbody>
{rows}</tbody></table>"""

    def listed(values: list[float]) -> str:
        return ", ".join(f"{v:g}".replace("-", "−") for v in values)

    saved = 1 - tiny["single_jet"]["median_us"] / base["single_jet"]["median_us"]
    assert 0 < saved < 0.15  # the size hardly matters for a single jet
    fp_mid = runs_timed["mlp_32_16_16_fp32"]
    mid_batch = base["batch_1024"]["median_ms"] / fp_mid["batch_1024"]["median_ms"]
    passing = [1000 / m["bg_rejection_at_50"]["z"]["mean"] for m in (ref, q4)]

    # address, name, heading, text beside the heading, what follows across the page
    chapters = [
        ("size", "Size", f'{fmt_ratio(win, ref_kb)} smaller costs {abs(win["delta_acc_vs_ref_pp"]):.2f} points of accuracy', f"""<p>The most accurate model is the 64-32-32 network at full precision, with {pct(ref["acc_mean"])}% in {ref_kb:.2f} KiB. Everything here is compared with it. The question is how small a model can get and stay within 1 percentage point (pp) of it, averaged over {win["n_seeds"]} seeds.</p>
<p>The answer is <strong>{label(win)}</strong>: {pct(win["acc_mean"])}% in {win["effective_size_kb"]:.2f} KiB. That is an average. Its weakest seed reaches {pct(win["acc_min"])}% and misses the line at {pct(limit)}%. If every single seed has to clear it, the smallest is <strong>{label(strict)}</strong>: {pct(strict["acc_mean"])}% in {strict["effective_size_kb"]:.2f} KiB, {fmt_ratio(strict, ref_kb)} smaller than the best.</p>
<p>Around 2.1 KiB, three approaches land side by side. The 16-8-8 network at full precision reaches {pct(small["acc_mean"])}%. The large network pruned by 90% reaches {pct(p90["acc_mean"])}%, and with 4-bit weights {pct(q4["acc_mean"])}%. The same bytes do more in a small network than in a large one that was squeezed hard.</p>""", f"""<figure>
{key}
<div class="plot"><svg role="img" aria-label="Accuracy against effective size for {len(nets)} neural networks. Every value is in the table of all models.">{chart}</svg></div>
<figcaption>In the names, 16-8-8 is the size of each hidden layer, FP32 is full precision, QAT 8b was trained with 8-bit weights, and PTQ was quantized after training. Bars run from the lowest to the highest of {win["n_seeds"]} seeds. The shaded band is within 1 pp of the best. {label(logreg)} ({logreg["effective_size_kb"]:.2f} KiB, {pct(logreg["acc_mean"])}%) and {label(gbdt)} ({gbdt["effective_size_kb"]:,.0f} KiB, {pct(gbdt["acc_mean"])}%) fall outside this range.</figcaption>
</figure>"""),
        ("steps", "Step by step", "Go to 8 bits, then halve the neurons, not the bits", f"""<p>Every model was trained with the same {win["n_seeds"]} seeds, and a compressed network starts from the full-precision one with its seed. So the cost of a step can be read seed by seed.</p>
<p>Going from 32 to 8 bits during training costs between {-max(retrained):.2f} and {-min(retrained):.2f} points, depending on the network and the seed. After that the paths part. The 64-32-32 network with 8 bits takes {size(q8):,} bytes. With half as many neurons in every hidden layer it needs {size(strict):,} and loses {-average(step(q8, strict)):.2f} points. With 4 bits instead of 8 it needs {size(q4):,} and loses {-average(step(q8, q4)):.2f}.</p>
<p>Rounding to 8 bits after training, without any more training, costs {-average(step(ref, ptq)):.2f} points. Half of the weights can go for {-average(step(ref, p50)):.2f}, but 90% cost {-average(step(ref, p90)):.2f}. Without hidden layers ({label(logreg)}) accuracy falls to {pct(logreg["acc_mean"])}%.</p>
<p>The test jets are a sample too. With {n_test:,} of them, an accuracy near 77% has a standard error of {sampling:.2f} points. Differences between two networks are steadier than that, because both are tested on the same jets.</p>""", f"""<table class="steps"><caption>Change in accuracy with each step, in percentage points</caption>
<thead><tr class="over"><th colspan="4"></th><th scope="colgroup" colspan="{len(trained["seeds"])}">Seed</th></tr>
<tr><th scope="col">Step</th><th scope="col">Bytes</th><th scope="col">Smaller by</th><th scope="col">Mean</th>{seed_heads}</tr></thead>
<tbody>
{step_rows}</tbody></table>
<p class="note">Steps compare finished models. The 4-bit network was not made from the 6-bit one: each starts from full precision.</p>"""),
        ("jets", "Jet types", "Gluon and W jets lose the most recall, top and Z the most rejection", f"""<p>Recall is the share of one jet type that gets the right label. Averaged over the {len(compressed)} compressed networks, gluon falls the most ({fmt_signed(impact["g"]["mean_acc_delta_pp"])} pp), then W ({fmt_signed(impact["w"]["mean_acc_delta_pp"])} pp). The worst drops are {fmt_signed(impact["g"]["worst_acc_delta_pp"])} pp on gluon ({html.escape(by_name[impact["g"]["worst_acc_model"]]["label"])}) and {fmt_signed(impact["w"]["worst_acc_delta_pp"])} pp on W ({html.escape(by_name[impact["w"]["worst_acc_model"]]["label"])}).</p>
<p>Background rejection is how many other jets it takes before one slips through, with the cut set to keep half of the real ones (1 / false-positive rate at 50% signal efficiency). Here top ({fmt_signed(impact["t"]["mean_bg_rej_delta_pct"], 1)}%) and Z ({fmt_signed(impact["z"]["mean_bg_rej_delta_pct"], 1)}%) lose the most. With 4-bit weights, Z falls from {impact["z"]["ref_bg_rej_50"]:.1f} to {q4["bg_rejection_at_50"]["z"]["mean"]:.1f}. The {win_bytes}-byte network pays here too: top falls from {impact["t"]["ref_bg_rej_50"]:.1f} to {win["bg_rejection_at_50"]["t"]["mean"]:.1f} ({fmt_signed(rejection(win, "t"), 1)}%).</p>
<p>Rejection can halve while recall hardly moves, because it counts rare events. Of 1,000 other jets, the reference lets {passing[0]:.1f} pass as Z and the 4-bit network {passing[1]:.1f}. Two more in a thousand are more than twice as many false alarms.</p>
<p>INT8 quantization after training looks harmless at {fmt_signed(ptq["delta_acc_vs_ref_pp"])} pp overall, but it moves the line between two jet types: gluon recall changes by {fmt_signed(recall(ptq, "g"))} pp and quark by {fmt_signed(recall(ptq, "q"))} pp.</p>""", f"""<figure>
<div class="pair">{heat_recall}
{heat_rejection}</div>
<figcaption>Change against the {label(ref)} reference, smallest model first. Red is a loss, blue is a gain. The outlined row is {label(win)}, here and in the tables that follow.</figcaption>
</figure>"""),
        ("labels", "Wrong labels", "W and Z jets are mostly mistaken for quark jets", f"""<p>Each row shows where the jets of one true type end up, in percent. The diagonal is recall.</p>
<p>In every neural network, the most common wrong label on a W or Z jet is quark. With the reference that is {mixed[W][Q]:.1f}% of the W and {mixed[Z][Q]:.1f}% of the Z jets. Mixing up W and Z is rarer ({mixed[W][Z]:.1f}% and {mixed[Z][W]:.1f}%), although their masses are only 11 GeV apart.</p>
<p>The mass shows why. The W jets that the reference calls quark have a median mass of {typical_mass["w"]["q"]} GeV instead of 80. For quark jets that it labels correctly the median is {typical_mass["q"]["q"]} (both seed {net["seed"]}). Most likely one of the two prongs is missing, outside the jet or removed by grooming, and the rest looks like a single quark. About {round(light[0])}% of the W and {round(light[1])}% of the Z jets have a mass below 10 GeV.</p>
<p>Compression changes how often this happens, not what happens. For each jet type, the most common wrong label is the same in all {len(nets)} networks. {label(logreg)}, which has no hidden layers, is the only model that often mixes up W and Z.</p>""", f"""<figure><div class="matrices">
{matrices}</div>
<figcaption>Mean of {win["n_seeds"]} seeds, smallest model first; {label(logreg)} is a single run. The redder, the more jets of that type get that wrong label.</figcaption></figure>"""),
        ("calibration", "Calibration", "Small networks stay well calibrated. Extreme compression breaks that.", f"""<p>Every label comes with a probability, the confidence. A model is well calibrated if it can be taken at its word: of all jets it labels with 80% confidence, 80% should be right. Calibration error (ECE) is the distance between the two, averaged over 15 confidence bins. The confidence gap gives the direction: above zero is overconfident, below is underconfident.</p>
<p>{len(steady)} of the {len(compressed)} compressed networks average between {pct(min(m["ece_mean"] for m in steady))}% and {pct(max(m["ece_mean"] for m in steady))}%, against {pct(ref["ece_mean"])}% for the reference. With 4-bit weights ECE reaches {pct(q4["ece_mean"])}%, {q4["ece_mean"] / ref["ece_mean"]:.1f}× the reference, and the gap lands anywhere from {seeds(q4, "signed_overconf", True)} pp depending on the seed. Pruning by 90% reaches {pct(p90["ece_mean"])}% and is underconfident in every seed.</p>""", f"""<figure>
<table class="cal">{cal_head}
<tbody>
{cal_rows}</tbody></table>
<figcaption>Dots are the mean and bars the range over {win["n_seeds"]} seeds, on {n_test:,} test jets. {label(logreg)} is a single run and off both scales.</figcaption>
</figure>
<div class="row again"><h3>Bin by bin</h3><div><p>The table below opens up five models. Each cell is the confidence gap of the jets in one bin: above zero (red) the model claimed too much, below zero (blue) too little.</p>
<p>With 4-bit weights the direction depends on the seed. Seeds 42 and 44 claim too much in nearly every bin, seed 46 too little. An average over seeds would cancel this out and look fine, so ECE is worked out per seed first and averaged afterwards.</p>
<p>{label(logreg)} shows what bad calibration looks like. Where it claims about 50%, it is right {bins(logreg)[0][7]["avg_accuracy"] * 100:.0f}% of the time.</p></div></div>
<table class="bins"><caption>Confidence gap (pp), by confidence bin (%) and seed</caption>
<thead><tr><th scope="col">Model</th><th scope="col">Seed</th>{bin_heads}</tr></thead>
<tbody>
{bin_rows}</tbody></table>
<p class="note">Bins with fewer than 1,000 jets are left grey, because chance alone moves them by several points.</p>
<div class="row again"><h3>By jet type</h3><div><p>Grouped by the label it gives, the reference stays within {math.ceil(widest(ref, "signed_gap_pred") * 10) / 10:.1f} points for all five types. Grouped by what the jets really are, every network looks overconfident on Z (by {true_gap("z")[0]:.0f} to {true_gap("z")[-1]:.0f} points) and underconfident on quark (by {-true_gap("q")[-1]:.0f} to {-true_gap("q")[0]:.0f}).</p>
<p>That is not a fault in the probabilities. It is the mix-up from {chapter("labels")}, seen from the other side. A Z jet that looks like a quark jet gets the label quark, and because such jets exist, a network has to stay cautious about every jet that looks like a quark. Both views for all models are in {chapter("types")}.</p></div></div>"""),
        ("timing", "Timing", "On a CPU, the gain mostly shows in batches", f"""<p>One jet at a time, a call takes {tiny["single_jet"]["median_us"]:.0f} to {int8["single_jet"]["median_us"]:.0f} µs, and the size of the network hardly matters. 16-8-8 is {fmt_ratio(small, ref_kb)} smaller than the reference, but saves only {saved * 100:.0f}% of the time. Most of a call goes into handing the jet from Python to ONNX Runtime, starting each layer and handing the answer back. In a batch of {base["batch_1024"]["batch_size"]:,}, which pays for that only once, the reference needs {base["batch_1024"]["per_jet_median_us"]:.3f} µs per jet.</p>
<p>For a single jet, INT8 is even {(int8_single - 1) * 100:.0f}% slower. Part of that is two extra steps in its file, one that turns the input into integers and one that turns the scores back.</p>
<p>In batches the size does count. INT8 is {int8_batch:.2f}× faster, 32-16-16 is {mid_batch:.2f}× and 16-8-8 is {tiny_batch:.2f}×. That is less than the difference in size, because some of the work stays the same however small the layers get.</p>
<p>These numbers stand in for the real hardware, they do not predict it. Level-1 trigger models at the LHC run on FPGAs (for example a Xilinx VU13P through hls4ml or da4ml) in about 36–105 ns, where fewer bits directly means fewer DSPs, lookup tables and flip-flops.</p>""", f"""<figure>
<table class="time">{time_head}
<tbody>
{time_rows}</tbody></table>
<figcaption>ONNX Runtime {timing["onnxruntime_version"]} on one thread of an {timing["cpu_name"]}. {base["single_jet"]["warmup"]:,} warm-up and {base["single_jet"]["n_runs"]:,} timed single calls; {base["batch_1024"]["warmup"]:,} warm-up and {base["batch_1024"]["n_runs"]:,} timed batches. “Per jet” and “jets per second” come from the batches. p95 is the time that 95% of the calls stay under.</figcaption>
</figure>"""),
        ("models", "All models", "Every model, with every overall measure", f"""<p>Size counts nonzero weights and biases at the bit width they are stored in; for {label(gbdt)} it is the uncompressed file. Small numbers show the lowest and highest seed.</p>
<p>Macro F1 is the average F1 score of the five types. Log loss and Brier score punish wrong probabilities, so lower is better. AUC is the chance that a random jet of one type gets a higher probability for that type than a random other jet; 1 is perfect.</p>""", f"""<table><caption>Size, accuracy and calibration</caption>
<thead><tr><th scope="col">Model</th>{"".join(f'<th scope="col">{name}</th>' for name in ("Size (KiB)", "Smaller by", "Accuracy (%)", "Change (pp)", "ECE (%)", "Gap (pp)"))}</tr></thead>
<tbody>
{guide_model_rows}</tbody></table>
<table><caption>What each model is</caption>
<thead><tr><th scope="col">Model</th><th scope="col" class="left">Method</th><th scope="col">Bits</th><th scope="col">Weights</th><th scope="col">Not zero</th><th scope="col">Biases</th><th scope="col">Parameters</th><th scope="col">Bytes</th></tr></thead>
<tbody>
{kind_rows}</tbody></table>
<table><caption>More measures, mean of {win["n_seeds"]} seeds</caption>
<thead><tr class="over"><th colspan="4"></th><th scope="colgroup" colspan="5">AUC, one type against the rest</th></tr>
<tr><th scope="col">Model</th><th scope="col">Macro F1 (%)</th><th scope="col">Log loss</th><th scope="col">Brier score</th>{jet_columns}</tr></thead>
<tbody>
{more_rows}</tbody></table>"""),
        ("types", "By jet type", "Every model, one jet type at a time", f"""<p>Small numbers are the lowest and highest of {win["n_seeds"]} seeds. The calibration error checks one jet type against all the others; INT8 quantization after training raises gluon from {pct(ref["classwise_ece"]["g"]["mean"])}% to {pct(ptq["classwise_ece"]["g"]["mean"])}%.</p>
<p>The gap is taken once by the label given and once by the true type. Why the two differ is explained in {chapter("calibration")}.</p>""", f"""{recall_table}
{rejection_table}
<table class="types"><caption>Calibration error and confidence gap by jet type</caption>
<thead><tr class="over"><th></th><th scope="colgroup" colspan="5">Calibration error (%)</th><th scope="colgroup" colspan="5">Gap by label (pp)</th><th scope="colgroup" colspan="5">Gap by true type (pp)</th></tr>
<tr><th scope="col">Model</th>{jet_columns * 3}</tr></thead>
<tbody>
{type_rows}</tbody></table>"""),
        ("data", "Data", f'{ds["n_rows"]:,} simulated jets, {ds["n_features"]} numbers for each', f"""<p>At the LHC, bunches of protons cross every 25 nanoseconds. Only a small part of what happens can be stored, so ATLAS and CMS choose in two steps. The Level-1 trigger runs on custom electronics, mostly FPGAs, and has a few microseconds. The high-level trigger runs on a computer farm, takes the roughly 100,000 events a second that Level-1 lets through, and keeps on the order of 1,000.</p>
<p>An FPGA has a fixed number of multipliers (DSPs), lookup tables and flip-flops, so the size of a network decides whether it fits at all.</p>
<p>A jet is the narrow spray of particles that a quark, gluon, W, Z or top quark leaves behind when it is produced at high energy. Its mass and the number of prongs inside it hint at what started it.</p>
<p>These jets are simulated: proton collisions at 13 TeV from MadGraph and Pythia, with jets of about 1 TeV in transverse momentum, built with the anti-k<sub>T</sub> algorithm (R = 0.8). They come from OpenML {ds["openml_data_id"]} (<code>{ds["dataset_name"]}</code>): 252,046,372 bytes, MD5 <code>b0cade1d843feb6199c746918453c378</code>.</p>
<p>A stratified 70/15/15 split with seed {ds["split_seed"]} gives {ds["split_sizes"]["train"]:,} training, {ds["split_sizes"]["val"]:,} validation and {n_test:,} test jets with the same mix of types. The row numbers are saved in <code>results/split_indices.npz</code>, so every model is tested on the same jets.</p>""", f"""<table class="jets"><caption>The five jet types</caption>
<thead><tr><th scope="col">Type</th><th scope="col" class="left">Prongs</th><th scope="col">Jets</th><th scope="col">Test jets</th><th scope="col" class="left">What sets it apart</th></tr></thead>
<tbody>
{jet_rows}</tbody></table>
<table class="features"><caption>The {ds["n_features"]} features, with their mean and standard deviation on the training jets</caption>
<thead><tr><th scope="col">No.</th><th scope="col" class="left">Column</th><th scope="col" class="left">What it holds</th><th scope="col">Mean</th><th scope="col">Std. dev.</th></tr></thead>
<tbody>
{feature_rows}</tbody></table>
<p class="note">Every feature is shifted and scaled to mean 0 and standard deviation 1 with these numbers, which come from the training jets only. <code>_mmdt</code> marks values computed after grooming, which strips soft radiation at wide angles (modified mass drop tagger). C, D, M and N are ratios of energy correlation functions; β sets how much angles count.</p>"""),
        ("networks", "Networks", "Three sizes of one network, and two baselines", f"""<p>A neuron multiplies each input by a weight, adds the results and a bias, and passes the sum on if it is above zero (ReLU). Each network here has three hidden layers of such neurons and one output score (logit) per jet type. Softmax turns the five scores into probabilities that add up to 1. 64-32-32 is the published reference; the other two halve and quarter every hidden layer.</p>
<p>Training uses PyTorch and Adam for {trained["epochs"]} epochs with batches of {trained["batch_size"]:,} jets. The learning rate falls from {trained["lr"]} to 0.00001 along a cosine. After every epoch the loss is measured on the validation jets, and the best epoch is kept. The test jets play no part in training or in that choice. The seeds are 42 to 46.</p>
<p>Gradient boosting ({label(gbdt)}, from scikit-learn) adds up to 200 rounds of trees with at most 31 leaves each, at a learning rate of 0.1 and over the same seeds. Logistic regression ({label(logreg)}, trained with L&#8209;BFGS) gives the same result every time, so it runs once.</p>""", f"""<table><caption>Weights and biases</caption>
<thead><tr><th scope="col">Model</th><th scope="col" class="left">Inputs, hidden layers, outputs</th><th scope="col" class="left">Parameters by layer</th><th scope="col">Weights</th><th scope="col">Biases</th><th scope="col">Parameters</th><th scope="col">Size (KiB)</th></tr></thead>
<tbody>
{net_rows}<tr><th scope="row">{label(gbdt)}</th><td class="left" colspan="2">trees with {gbdt["total_params"]:,} nodes, average of {gbdt["n_seeds"]} seeds</td><td>–</td><td>–</td><td>–</td><td>{fmt_size(gbdt["effective_size_kb"])}</td></tr>
</tbody></table>"""),
        ("compression", "Compression", "Three ways to shrink a trained network", """<p>Every compressed model starts from the trained network with the same seed, so a difference comes from the compression and not from a lucky start.</p>""", f"""<dl class="facts">
<div><dt>INT8 after training (PTQ)</dt><dd><p>The network is exported to ONNX and has to match PyTorch to within 0.0001 on 1,024 jets. The largest difference was {parity:.6f}.</p>
<p>Static quantization then uses {onnx_ptq["calibration_samples"]:,} training jets, the same number of each type, to set the range of every activation. Weights become signed and activations unsigned 8-bit integers, with one scale per layer. Biases keep 32 bits. Both ONNX formats, QDQ and QOperator, reach {pct(probe["QOperator"])}% on seed&nbsp;42; QOperator is used. The file shrinks from {int8_file["fp32_disk_size_kb"]:.2f} to {int8_file["disk_size_kb"]:.2f} KiB.</p></dd></div>
<div><dt>Pruning</dt><dd><p>The smallest weights of all four layers together are set to zero (global L1) until 50, 75 or 90% are gone. That takes three steps, to 50, 80 and 100% of the target, followed by {pruning["stage_epochs"]}, {pruning["stage_epochs"]} and {pruning["final_epochs"]} epochs of training during which removed weights stay at zero. Each step starts at a learning rate of 0.001. The best epoch of the last step is kept. Counted afterwards, {zeros[0]}, {zeros[1]} and {zeros[2]}% of the weights are zero. The rest keep full precision.</p></dd></div>
<div><dt>Quantization-aware training (QAT)</dt><dd><p>CERN’s PQuantML (<code>pquant-ml</code> 0.1.0) rounds weights, biases and ReLU outputs to 8, 6 or 4 bits while the network trains: {qat["epochs"]} epochs, batches of {qat["batch_size"]:,}, starting at a learning rate of {qat["lr"]}. Weights and biases are signed fixed-point numbers. Every output channel has its own split between integer and fractional bits, and training can move it. ReLU outputs are unsigned with one split per layer. Values that do not fit are clipped.</p>
<p>The input is signed 16-bit, as in the PQuantML paper. The output scores stay in floating point.</p></dd></div>
<div><dt>Two defaults that had to change</dt><dd><p>PQuantML 0.1.0 treats the input of a layer as unsigned unless told otherwise. The scaled features are centered on zero, so every value below it would have been cut off. The input is set to signed by hand.</p>
<p>It also gives every ReLU output one fractional bit more than asked for, so 8 bits would have been 9. The bits of each ReLU are set by hand too.</p></dd></div>
</dl>
<table><caption>Check: different values in the networks trained with PQuantML, layer by layer (seed 42)</caption>
<thead><tr><th scope="col">Model</th><th scope="col">Allowed</th><th scope="col">Weights, most in one channel</th><th scope="col">ReLU outputs</th><th scope="col">ReLU bits, integer + fractional</th></tr></thead>
<tbody>
{check_rows}</tbody></table>
<p class="note">With <i>b</i> bits, a channel may hold at most 2<sup><i>b</i></sup> different weights, and a ReLU layer may give at most 2<sup><i>b</i></sup> different values on 2,048 validation jets. A model that breaks this stops the run.</p>
<div class="row again"><h3>One neuron, eight ways</h3><div><p>A fixed-point number can only sit on a grid. With 8 bits, the neuron below has steps of 1/64, so its weights hardly move. With 6 bits the steps are 1/16. With 4 bits they are 1/4, and {demo["neuron"][q4["name"]]["weights"].count(0)} of its 16 weights end up at exactly zero.</p>
<p>The ReLU outputs suffer as well. With 4 bits they have no fraction left, so a neuron can only pass on a whole number from 0 to 15.</p>
<p>Pruning keeps the largest weights at full precision and drops the rest. At 90%, this neuron listens to little more than <code>c1_b2_mmdt</code> (4) and the mass (15).</p></div></div>
<table class="neuron"><caption>The {len(demo["neuron"]["mlp_64_32_32"]["weights"])} weights of one first-layer neuron of 64-32-32 (seed {net["seed"]}); the columns are the features by number</caption>
<thead><tr><th scope="col">Version</th><th scope="col">Step</th>{inputs_1_to_16}</tr></thead>
<tbody>
{neuron_rows}</tbody></table>
<p class="note">A dot is a weight of exactly zero.</p>"""),
        ("bytes", f"The {win_bytes} bytes", "The smallest network, printed whole", f"""<p>{label(win)} is small enough to print. These are the {win_bytes} numbers of seed {net["seed"]}: {sum(sum(map(len, layer["weights"])) for layer in net["layers"])} weights and {sum(len(layer["biases"]) for layer in net["layers"])} biases, each a whole number from −128 to 127, which is one byte.</p>
<p>Each row is one neuron. Its real weights are these numbers divided by the one in the last column. That is the place of the binary point, which each neuron settled on in training. Biases are always divided by 64.</p>
<p>The web page runs exactly these numbers. A check at export makes sure that they sort all {n_test:,} test jets just as the trained network did.</p>""", f"""{layer_table(0, "First hidden layer: 16 neurons, with one weight for each of the 16 features")}
{layer_table(1, "Second hidden layer: 8 neurons, with one weight for each neuron before")}
<div class="pair">{layer_table(2, "Third hidden layer: 8 neurons")}
{layer_table(3, "Output: one score per jet type")}</div>
<div class="row again"><h3>One jet, by hand</h3><div><p>Take a typical W jet from the test set, row {jet["rows"][0]:,} of the data. Each feature is shifted and scaled, then rounded to steps of 1/4,096. The table follows it into neuron {n0 + 1} of the first layer, the one that reacts most to this jet.</p>
<p>The products add up to {plain(sum(steps), 4)}. With the bias of {plain(bias, 4)} that makes {plain(sum(steps) + bias, 4)}. It is above zero, so it is passed on, rounded to steps of 1/16: <b>{outputs[1][n0]:g}</b>.</p>
<p>The answer can hang on a single feature. Raise only the mass, and at {z_from:.1f} GeV the answer turns from W to Z. Raise only the number of particles, and at {g_from} it turns from W to gluon.</p></div></div>
<div class="beside"><table class="work"><thead><tr><th scope="col">No.</th><th scope="col" class="left">Feature</th><th scope="col">Value</th><th scope="col">Scaled</th><th scope="col">Weight</th><th scope="col">Product</th></tr></thead>
<tbody>
{work_rows}</tbody></table>
<dl class="flow"><div><dt>First layer</dt><dd>{listed(outputs[1])}</dd></div>
<div><dt>Second layer</dt><dd>{listed(outputs[2])}</dd></div>
<div><dt>Third layer</dt><dd>{listed(outputs[3])}</dd></div>
<div><dt>Scores</dt><dd>{"<br>".join(f"{JET_NAME[c]} {signed(v, 4)}" for c, v in zip(CLASSES, scores))}</dd></div>
<div><dt>Probabilities</dt><dd>{"<br>".join(f"{'<b>' if c == 'w' else ''}{JET_NAME[c]} {v * 100:.2f}%{'</b>' if c == 'w' else ''}" for c, v in zip(CLASSES, chances))}</dd></div></dl></div>"""),
        ("measures", "Measures", "What is measured, and how the code is tested", f"""<p>Every model goes through the same code, <code>src/metrics.py</code>, on the same {n_test:,} test jets. A number is the mean of {win["n_seeds"]} seeds unless it says otherwise, and a range runs from the lowest seed to the highest.</p>""", f"""<dl class="facts">
<div><dt>Effective size</dt><dd><p>The bits of all weights that are not zero, plus the bits of all biases, in KiB (1,024 bytes). Where the remaining weights of a pruned network sit is not counted, so in practice those need somewhat more.</p></dd></div>
<div><dt>Recall</dt><dd><p>Of all jets of one type, the share that gets the right label.</p></dd></div>
<div><dt>Background rejection</dt><dd><p>For one jet type, the cut on its probability is set so that half of its jets pass. Rejection is 1 divided by the share of all other jets that pass too. Half the rejection means twice as many false alarms.</p></dd></div>
<div><dt>Calibration error (ECE)</dt><dd><p>Jets are sorted into 15 equally wide bins by the probability of the predicted type. ECE is the distance between accuracy and average confidence, averaged over the bins with each one weighted by its number of jets:</p>
<p>ECE = Σ<sub><i>b</i></sub> (<i>n<sub>b</sub></i> / <i>N</i>) · | accuracy<sub><i>b</i></sub> − confidence<sub><i>b</i></sub> |</p>
<p>By jet type, it compares the probability of that type with whether the jet really is one, over all test jets.</p></dd></div>
<div><dt>Confidence gap</dt><dd><p>Average confidence minus accuracy. Above zero is overconfident, below is underconfident.</p></dd></div>
</dl>
<table><caption>ECE added up by hand: {label(win)}, seed {trained["seeds"][0]}</caption>
<thead><tr><th scope="col">Confidence</th><th scope="col">Jets</th><th scope="col">Share (%)</th><th scope="col">Average confidence (%)</th><th scope="col">Accuracy (%)</th><th scope="col">Gap (pp)</th><th scope="col">Share × distance</th></tr></thead>
<tbody>
{hand_rows}</tbody>
<tfoot><tr><th scope="row">All bins</th><td>{n_test:,}</td><td>100.00</td><td colspan="3"></td><td>{sum(parts):.3f}</td></tr></tfoot></table>
<p class="note">The last column adds up to the calibration error, {sum(parts):.2f}%. The three bins below 20% are empty: the largest of five probabilities is never smaller than that.</p>
<table><caption>The nine tests</caption>
<thead><tr><th scope="col">Test</th><th scope="col" class="left">Passes when</th></tr></thead>
<tbody>
<tr><th scope="row">Softmax</th><td class="text">scores of ±10,000 give finite probabilities that add up to 1</td></tr>
<tr><th scope="row">Perfect calibration</th><td class="text">6 of 10 right at 60% confidence gives ECE 0 and gap 0</td></tr>
<tr><th scope="row">Sure and wrong</th><td class="text">always wrong at 100% confidence gives ECE 1 and gap +1</td></tr>
<tr><th scope="row">Right but unsure</th><td class="text">always right at 50% confidence gives ECE 0.5 and gap −0.5</td></tr>
<tr><th scope="row">Edges of the bins</th><td class="text">probabilities of exactly 0 and 1 are counted</td></tr>
<tr><th scope="row">Background rejection</th><td class="text">5 of 100 other jets above the cut gives 20; random scores give about 2</td></tr>
<tr><th scope="row">All measures together</th><td class="text">accuracy, F1, log-likelihood and Brier score match values worked out by hand, and probabilities that do not add up to 1 are refused</td></tr>
<tr><th scope="row">Several seeds</th><td class="text">mean, median, lowest, highest and standard deviation over two runs are right</td></tr>
<tr><th scope="row">Data split</th><td class="text">no jet is in two parts, sizes and type shares are right, and scaled training data have mean 0 and standard deviation 1</td></tr>
</tbody></table>"""),
        ("limits", "Limits", "What these results cannot tell", """<p>The comparisons in this guide are fair to each other: same jets, same split, same seeds, same code. How far they carry beyond that is a different question.</p>""", f"""<dl class="facts">
<div><dt>Simulated jets</dt><dd><p>Nothing here was recorded by a real detector. Accuracy on real collisions would differ, and so could the ranking of models that lie close together.</p></dd></div>
<div><dt>One dataset, one split</dt><dd><p>All five seeds use the same training and test jets. The seed changes how a network starts and in which order it sees the jets. So the ranges show the luck of training, not the luck of the data.</p></dd></div>
<div><dt>The winner was picked on the test jets</dt><dd><p>Which network is the smallest within one point was read off the test results, not decided beforehand. {label(win)} clears that line by {(win["acc_mean"] - limit) * 100:.2f} points, less than the standard error of {sampling:.2f}, so it is a close call. {label(strict)} is not: it clears the line in every seed, by {(strict["acc_min"] - limit) * 100:.2f} points or more.</p></dd></div>
<div><dt>Compressed networks trained longer</dt><dd><p>They start from a network that has already had {trained["epochs"]} epochs and get {pruning["stage_epochs"] * 2 + pruning["final_epochs"]} (pruning) or {qat["epochs"]} (QAT) more. Part of what they lose may be made up by that. INT8 after training gets none.</p></dd></div>
<div><dt>Size is a count of bits</dt><dd><p>It leaves out where the remaining weights of a pruned network sit, where the binary point of each neuron is, the {2 * len(ds["feature_names"])} numbers that scale the features, and the program around them. On an FPGA the first two become wiring.</p></dd></div>
<div><dt>Nothing ran on an FPGA</dt><dd><p>There is no measured latency or resource use for the hardware that Level-1 triggers use. The CPU times only show how the networks compare on one laptop processor.</p></dd></div>
</dl>"""),
        ("sources", "Earlier work", "What was done before, and what this adds", """<p>The <a href="https://arxiv.org/abs/2603.26595">PQuantML paper</a> (sections 6.1–6.2, Table 2) tests the same dataset and 16-64-32-32-5 network for overall accuracy (76.9% unpruned, 75.9–76.3% pruned and quantized to 8 bits) and FPGA resources. It does not cover losses per jet type, background rejection at 50% signal efficiency, calibration, or ranges over seeds. Those are the subject here.</p>""", """<dl class="facts"><div><dt>Data</dt><dd><ul>
<li>M. Pierini, J. Duarte, N. Tran and M. Freytsis (2020), <em>HLS4ML LHC Jet dataset (150 particles)</em>, <a href="https://doi.org/10.5281/zenodo.3602260">doi:10.5281/zenodo.3602260</a>, under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. The 16 features used here are <a href="https://api.openml.org/d/42468">OpenML 42468</a>.</li>
<li>How such jets are simulated, and the choice of features: Duarte et al. (2018), <em>Fast inference of deep neural networks in FPGAs for particle physics</em>, <a href="https://arxiv.org/abs/1804.06913">arXiv:1804.06913</a></li></ul></dd></div>
<div><dt>Networks and tools</dt><dd><ul>
<li>Reference network: Di Guglielmo et al. (2020), <em>Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML</em>, <a href="https://arxiv.org/abs/2003.06308">arXiv:2003.06308</a></li>
<li>PQuantML: Niemi et al. (2026), <em>PQuantML: A Tool for End-to-End Hardware-Aware Model Compression</em>, <a href="https://arxiv.org/abs/2603.26595">arXiv:2603.26595</a>, <a href="https://github.com/cern-nextgen/PQuantML">code</a></li>
<li>Training exercise on the same data: <a href="https://hsf-training.github.io/deep-learning-intro-for-hep/20-main-project.html">HSF Training, Deep Learning Intro for HEP</a></li>
</ul></dd></div></dl>"""),
        ("run", "Run it yourself", "One command rebuilds every result", f"""<pre>git clone {REPO_URL}.git
cd jet-tagging-latency
./scripts/run_all.sh</pre>
<p>This needs bash (Git Bash on Windows) and <a href="https://docs.astral.sh/uv/">uv</a>, which sets up Python 3.11. It runs the steps below in order. Each one also runs alone and reads what the earlier ones wrote.</p>""", """<table><caption>The steps</caption>
<thead><tr><th scope="col">Command</th><th scope="col" class="left">What it does</th><th scope="col" class="left">Writes</th></tr></thead>
<tbody>
<tr><th scope="row"><code>python -m pytest</code></th><td class="text">Runs the nine tests</td><td class="text">–</td></tr>
<tr><th scope="row"><code>python -m src.data</code></th><td class="text">Downloads the jets, makes the split and fits the scaler</td><td class="text"><code>data/</code>, <code>split_indices.npz</code>, <code>dataset_summary.json</code></td></tr>
<tr><th scope="row"><code>python -m src.train</code></th><td class="text">Trains the three networks and both baselines</td><td class="text"><code>baselines_and_mlps.json</code></td></tr>
<tr><th scope="row"><code>python -m src.compress</code></th><td class="text">Runs INT8 quantization, pruning and QAT</td><td class="text"><code>onnx_ptq.json</code>, <code>pruning.json</code>, <code>qat.json</code></td></tr>
<tr><th scope="row"><code>python -m src.timing</code></th><td class="text">Times four networks on one CPU thread</td><td class="text"><code>timing.json</code></td></tr>
<tr><th scope="row"><code>python -m src.plots</code></th><td class="text">Brings everything together, draws three charts</td><td class="text"><code>summary.json</code>, <code>chart1</code> to <code>chart3</code></td></tr>
<tr><th scope="row"><code>python -m src.demo</code></th><td class="text">Exports the smallest network and sample jets for the web page</td><td class="text"><code>demo.json</code></td></tr>
<tr><th scope="row"><code>python scripts/build_docs.py</code></th><td class="text">Writes the web page and the source of this guide (not run by the script)</td><td class="text"><code>docs/</code>, <code>build/guide.html</code></td></tr>
</tbody></table>
<p class="note">Files without a folder are in <code>results/</code>. Trained models go to <code>models/</code>. <code>src/models.py</code> holds the networks and the size count, <code>src/metrics.py</code> every measure. The code is under the MIT License.</p>"""),
    ]
    assert [c[0] for c in chapters] == order
    contents = sections = ""
    for i, (key_, name, heading, text, rest) in enumerate(chapters, 1):
        text = re.sub(r"\d+(?:-\d+)+|Level-1|flip-flops", r'<span class="keep">\g<0></span>', text)
        contents += f'<li><a href="#{key_}"><b><i>{i}</i>{name}</b><span>{heading}</span></a></li>\n'
        sections += f"""<section id="{key_}"{' class="on-same-page"' if key_ in ('types', 'networks', 'bytes', 'limits', 'run') else ''}>
<div class="head"><div><p class="no">{i}&ensp;{name}</p><h2>{heading}</h2></div>
<div>{text}</div></div>
{rest}
</section>
"""
    guide = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>How small can a particle-jet classifier get?</title>
<style>
{guide_css}</style>
</head>
<body>
<header class="first">
<p class="brand"><b>jet-tagging-latency</b> <a href="{SITE_URL}">{SITE_URL.removeprefix("https://").rstrip("/")}</a></p>
<h1>How small can a <span class="keep">particle-jet</span> classifier get?</h1>
<div class="row"><p class="side">{len(models)} models<br>{win["n_seeds"]} random seeds<br>{ds["n_rows"]:,} simulated LHC jets</p>
<p class="lead">A {win_bytes}-byte network stays within one percentage point of a model {fmt_ratio(win, ref_kb)} its size. How it gets small matters: the large network cut to 4-bit weights is still four times bigger than that, yet less accurate, worse on all five jet types, and twice as badly calibrated.</p></div>
<figure class="row"><figcaption>One square per byte. Grey is the best model, {ref_bytes:,} bytes. Orange is the smallest one within a point of it, {win_bytes} bytes.</figcaption>
<svg class="bytes" viewBox="0 0 154 114" role="img" aria-label="{ref_bytes:,} grey squares with {win_bytes} orange ones in the corner"><path class="all" d="M0 0H154V114H0z"/><path class="few" d="M0 0H25V21H0z"/><path class="gaps" d="{gaps}"/></svg></figure>
<nav aria-label="Contents"><ol class="contents">
{contents}</ol></nav>
</header>
{sections}</body>
</html>
"""

    # The chart on its own, for the README
    dots = "".join(
        f'<g class="{group}"><circle class="dot" cx="{x}" cy="22" r="6.5"/><text x="{x + 13}" y="26">{GROUP_LABEL[group]}</text></g>'
        for group, x in (("fp", 27), ("qt", 146), ("pr", 246))
    )
    chart_file = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 540" role="img" aria-label="Accuracy against effective size for {len(nets)} neural networks">
<style>{guide_css}</style>
<rect width="860" height="540" fill="#fff"/>{dots}
<svg x="56" y="76" width="784" height="404" overflow="visible">{chart}</svg>
</svg>
"""

    def glued(text: str) -> str:
        """A number never wraps away from its unit."""
        return re.sub(r"(?<=\d) (?=(?:KiB|pp|µs|ns|bits|GeV)\b)", "\u00a0", text)

    # The page: one figure to play with per finding. What every figure needs travels along as JSON.
    def recipe(m: dict[str, Any]) -> tuple[str, str, str]:
        """The three choices that make a network: neurons, bits, weights removed."""
        if m is logreg:
            return "none", "32", "0"
        neurons = "-".join(m["name"].split("_")[1:4])
        bits = "late" if m is ptq else str(qat["models"][m["name"]]["bit_width"]) if m["name"] in qat["models"] else "32"
        return neurons, bits, f"{m['weight_sparsity'] * 100:.0f}"

    def plain_name(m: dict[str, Any]) -> str:
        neurons, bits, removed = recipe(m)
        if neurons == "none":
            return "No hidden layers"
        if removed != "0":
            return f"{neurons}, {removed}% removed"
        return f"{neurons}, 8 bits afterwards" if bits == "late" else f"{neurons}, {bits} bits"

    def thousand(shares: list[float]) -> list[int]:
        """Percentages as whole jets that add up to 1,000."""
        whole = [math.floor(v * 10) for v in shares]
        by_rest = sorted(range(5), key=lambda i: whole[i] - shares[i] * 10)
        for i in by_rest[: 1000 - sum(whole)]:
            whole[i] += 1
        return whole

    def rectangle(n: int) -> tuple[int, int, int]:
        """Columns, full rows and leftover squares; a full rectangle about as wide as the big one if there is one."""
        exact = [c for c in range(1, 155) if n % c == 0 and 1.1 < c * c / n < 1.65]
        columns = min(exact, key=lambda c: abs(c * c / n - 154 / 114)) if exact else round(math.sqrt(n * 154 / 114))
        return columns, n // columns, n % columns

    shown_models = [m for m in models if m is not gbdt]
    recipes = {recipe(m) for m in shown_models}
    assert len(recipes) == len(shown_models) == 14
    best_by_size, record = [], 0.0
    for m in shown_models:  # smallest first; keep each one that beats everything smaller
        if m["acc_mean"] > record:
            best_by_size.insert(0, m)
            record = m["acc_mean"]
    assert best_by_size[0] is ref and best_by_size[-2] is win and best_by_size[-1] is logreg

    page_data = {
        "best": ref["name"],
        "start": win["name"],
        "models": {
            m["name"]: {
                "name": plain_name(m),
                "group": GROUP[m["family"]],
                "recipe": recipe(m),
                "bytes": size(m),
                "right": round(m["acc_mean"] * 100, 2),
                "cost": round(-m["delta_acc_vs_ref_pp"], 2),
                "ece": round(m["ece_mean"] * 100, 2),
                "labels": [thousand(row) for row in confusion(m)],
                "alarms": [round(10000 / m["bg_rejection_at_50"][c]["mean"]) for c in CLASSES],
                # confidence and accuracy in the bins above 27%; the one below holds too few jets to say anything
                "bins": [
                    [[round(run[b]["avg_confidence"] * 100, 2), round(run[b]["avg_accuracy"] * 100, 2)] for b in range(4, 15)]
                    for run in bins(m)
                ],
            }
            for m in shown_models
        },
        "squares": [[m["name"], *rectangle(size(m))] for m in best_by_size],
        "network": net,
        "jets": {key: demo["jets"][key] for key in ("types", "inputs", "large")},
        "typical": jet["inputs"][0],
        "scale": {key: [i, ds["scaler_mean"][i], ds["scaler_scale"][i]] for key, i in (("mass", i_mass), ("count", i_count))},
        "neuron": demo["neuron"],
        "kept": demo["kept"],
        "seeds": trained["seeds"],
        "timing": [
            {
                "model": m["name"],
                "one": runs_timed[key]["single_jet"]["median_us"],
                "batch": runs_timed[key]["batch_1024"]["median_ms"] * 1000,
                "shared": runs_timed[key]["batch_1024"]["per_jet_median_us"],
            }
            for key, m in (
                ("mlp_64_32_32_fp32", ref),
                ("mlp_64_32_32_int8", ptq),
                ("mlp_32_16_16_fp32", mid),
                ("mlp_16_8_8_fp32", small),
            )
        ],
    }

    # The page says these in words.
    assert all(sum(row) == 1000 for m in page_data["models"].values() for row in m["labels"])
    assert min(retrained) > -0.2 and size(win) < size(strict) < size(q4) and strict["acc_mean"] > win["acc_mean"] > q4["acc_mean"]
    assert ref["bg_rejection_at_50"]["z"]["mean"] > 2 * q4["bg_rejection_at_50"]["z"]["mean"]
    assert max(m["ece_mean"] for m in shown_models if size(m) < size(q4) and m is not logreg) < 0.006
    assert q4["signed_overconf_min"] < -0.01 and q4["signed_overconf_max"] > 0.01 and logreg["ece_mean"] > 5 * q4["ece_mean"]
    assert [t["batch"] for t in page_data["timing"]] == sorted((t["batch"] for t in page_data["timing"]), reverse=True)
    hills = [demo["spread"][key] for key in ("mass_mmdt 0-220", "multiplicity 0-132")]
    by_hills = 0  # how far the two hills alone get you
    for row, true in zip(demo["jets"]["inputs"], demo["jets"]["types"]):
        mass, count = (row[i] / 4096 * ds["scaler_scale"][i] + ds["scaler_mean"][i] for i in (i_mass, i_count))
        likely = {c: hills[0][c][min(int(mass / 2), 109)] * hills[1][c][min(int(count / 4), 32)] for c in CLASSES}
        by_hills += max(likely, key=likely.__getitem__) == true
    assert 0.64 < by_hills / len(demo["jets"]["types"]) < 0.69  # "two out of three"

    def hill(counts: list[int], total: int, top: float, root: bool = False) -> str:
        """An area chart, 100 high, one unit per bin."""
        heights = [n / total / top for n in counts]
        points = "".join(f"L{i + 0.5} {100 - (math.sqrt(v) if root else v) * 100:.1f}" for i, v in enumerate(heights))
        return f"M0.5 100{points}V100z"

    def tops(spread: dict[str, list[int]]) -> float:
        return max(max(spread[c]) / counts["train"][c] for c in CLASSES)

    rows = ""
    for c in CLASSES:
        pictures = "".join(
            f'<svg class="hill" viewBox="0 0 {len(h[c])} 100" preserveAspectRatio="none" aria-hidden="true">'
            f'<path d="{hill(h[c], counts["train"][c], tops(h), root=True)}"/><line class="here" y2="100"/></svg>'
            for h in hills
        )
        rows += f'<button type="button" class="guess" value="{c}">{jet_drawing(c)}<span>{JET_NAME[c]}<small></small></span>{pictures}</button>\n'

    def answers(large: bool) -> str:
        bars = "<i></i><i></i>" if large else "<i></i>"
        return "".join(f'<li><span>{JET_NAME[c]}</span><span class="say-bar">{bars}</span><b></b></li>' for c in CLASSES)

    def dial(name: str, text: str, key_: str, other: str, low: int, high: int, by: str, value: str) -> str:
        spread = demo["spread"][key_]
        shapes = "".join(
            f'<path class="{kind}" d="{hill(spread[c], counts["train"][c], tops(spread))}"/>' for c, kind in (("w", "first"), (other, "second"))
        )
        return f"""<div class="dial"><label for="{name}">{text} <output id="{name}-value" for="{name}">{value}</output></label>
<svg class="hills" viewBox="0 0 {len(spread["w"])} 100" preserveAspectRatio="none" aria-hidden="true">{shapes}</svg>
<input type="range" id="{name}" min="{low}" max="{high}" step="{by}" value="{value}">
<p class="ends"><span>{low}</span><span class="legend"><i class="first"></i>W jets <i class="second"></i>{JET_NAME[other]} jets</span><span>{high}</span></p></div>"""

    here = [jet["inputs"][0][i] / 4096 * ds["scaler_scale"][i] + ds["scaler_mean"][i] for i in (i_mass, i_count)]

    def chips(name: str, legend: str, options: list[tuple[str, str]], chosen: str) -> str:
        return f'<fieldset class="chips" id="{name}"><legend>{legend}</legend>' + "".join(
            f'<label class="chip"><input class="sr" type="radio" name="{name}" value="{value}"{" checked" if value == chosen else ""}><span>{text}</span></label>'
            for value, text in options
        ) + "</fieldset>"

    def switch(m: dict[str, Any], text: str, more: str = "") -> str:
        return f'<button type="button" class="set" data-model="{m["name"]}"{more}>{text}</button>'

    model_options = "".join(
        f'<option value="{m["name"]}"{" selected" if m is win else ""}>{plain_name(m)}</option>' for m in reversed(shown_models)
    )
    start_neurons, start_bits, start_removed = recipe(win)
    lanes = "".join(
        f'<li class="{page_data["models"][t["model"]]["group"]}"><span>{page_data["models"][t["model"]]["name"]}</span><span class="track"><i></i><i class="shared"></i></span><b></b></li>'
        for t in page_data["timing"]
    )
    contents_links = "".join(
        f'<li><a href="{PDF_FILENAME}#nameddest={key_}"><i>{i}</i><span><b>{name}</b> {heading}</span></a></li>\n'
        for i, (key_, name, heading, _, _) in enumerate(chapters, 1)
    )

    def more(*names: str) -> str:
        links = [f'<a href="{PDF_FILENAME}#nameddest={name}">chapter {order.index(name) + 1}</a>' for name in names]
        return f'<p class="note">In the guide: {" and ".join(links)}.</p>'

    css = (ROOT / "scripts" / "page.css").read_text(encoding="utf-8")
    js = (ROOT / "scripts" / "page.js").read_text(encoding="utf-8")
    icon = quote(jet_drawing("t").replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg" fill="none" stroke="#171717" stroke-width="2"'))

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#fcfcfc">
<title>How small can a particle-jet classifier get? | jet-tagging-latency</title>
<meta name="description" content="Sort particle jets against a {win_bytes}-byte neural network, shrink it yourself and see what breaks: accuracy, single jet types, confidence, speed. {len(models)} models, {win["n_seeds"]} seeds.">
<link rel="icon" href="data:image/svg+xml,{icon}">
<style>
{css}</style>
</head>
<body id="top">
<a class="btn skip" href="#main">Skip to the figures</a>
<nav class="nav" aria-label="Sections"><div class="wrap">
<a class="brand" href="#top">jet-tagging-latency</a>
<a href="#play">Play</a>
<a href="#shrink">Shrink</a>
<a href="#types">Jet types</a>
<a href="#trust">Trust</a>
<a href="#speed">Speed</a>
<a href="{PDF_FILENAME}">Guide<span class="wide"> (PDF)</span></a>
<a class="repo" href="{REPO_URL}">GitHub</a>
</div></nav>

<header class="hero wrap">
<div class="intro">
<h1>How small can a particle-jet classifier get?</h1>
<p class="lead">Detectors at the LHC have a few microseconds to decide which collisions to keep, so a network that helps them has to be tiny. This one tells what kind of particle started a jet, a spray of particles. Shrink it and see what it costs.</p>
<p class="actions"><a class="btn solid" href="{PDF_FILENAME}">Read the full guide (PDF)</a> <a class="btn" href="{REPO_URL}">Source on GitHub</a></p>
<p class="meta">{len(models)} models, {win["n_seeds"]} random seeds, {ds["n_rows"]:,} simulated LHC jets</p>
<noscript><p class="meta">The figures on this page need JavaScript. All results are also in the <a href="{PDF_FILENAME}">guide</a>.</p></noscript>
</div>
<figure class="squeeze">
<div class="bytes" aria-hidden="true"><i id="square" class="fp"></i></div>
<p class="read"><b id="square-bytes">{ref_bytes:,} bytes</b><b id="square-right">{pct(ref["acc_mean"])}% right</b><span id="square-what">64, 32 and 32 neurons, 32 bits per weight</span></p>
<label for="squeeze">Squeeze it</label>
<input type="range" id="squeeze" min="0" max="{len(best_by_size) - 1}" step="1" value="0">
<figcaption>One square per byte. Grey is the most accurate network, {ref_bytes:,} bytes.</figcaption>
</figure>
</header>

<main id="main">
<section id="play" class="wrap">
<div class="head">
<h2>You against {win_bytes} bytes</h2>
<div class="prose">
<p>Which particle started this jet: a gluon, a light quark, a top quark, a W or a Z? You see two of the {ds["n_features"]} numbers that describe it. The hills show how common each value is for each type, so look where the line crosses a tall one. Two out of three right is a very good score.</p>
<p>Then the {win_bytes}-byte network takes its turn with all {ds["n_features"]} numbers. It runs here, in your browser.</p>
</div>
</div>
<figure class="card game">
<div class="rows">
<p class="rows-head"><span>Mass <b id="jet-mass"></b></span><span>Particles <b id="jet-count"></b></span></p>
{rows}</div>
<div class="mind">
<p class="rows-head"><span>{ds["n_features"]} numbers in</span><span class="legend"><i class="qt"></i>{win_bytes} bytes <i class="fp"></i>{ref_bytes:,} bytes</span></p>
<canvas id="mind" aria-hidden="true"></canvas>
<ul class="say" id="say">{answers(True)}</ul>
</div>
<div class="foot">
<p id="verdict" aria-live="polite">Pick the type you think it is.</p>
<dl class="score"><div><dt>You</dt><dd id="score-you">0</dd></div><div><dt>{win_bytes} bytes</dt><dd id="score-small">0</dd></div><div><dt>{ref_bytes:,} bytes</dt><dd id="score-large">0</dd></div></dl>
<button type="button" class="btn solid" id="next">Next jet</button>
</div>
</figure>
<p class="note">{len(demo["jets"]["types"])} jets drawn at random from the test set. On all {n_test:,} test jets, the small network gets {pct(win["acc_mean"])}% right and the large one {pct(ref["acc_mean"])}% (mean of {win["n_seeds"]} seeds; here you play seed {net["seed"]}). Heights are square roots, so that low hills stay visible.</p>

<div class="head again">
<h3>Where a W ends and a Z begins</h3>
<p>This is a typical W jet. Change one number and watch the network change its mind. The other {ds["n_features"] - 1} stay as they are.</p>
</div>
<figure class="card dials">
{dial("mass", "Mass (GeV)", "mass_mmdt 75-95", "z", 75, 95, "0.1", f"{here[0]:.1f}")}
{dial("count", "Particles", "multiplicity 10-110", "g", 10, 110, "1", f"{here[1]:.0f}")}
<div class="now"><p id="now"></p>
<ul class="say" id="say-dials">{answers(False)}</ul></div>
</figure>
{more("bytes", "data")}
</section>

<section id="shrink" class="wrap">
<div class="head">
<h2>Three ways to make it smaller</h2>
<div class="prose">
<p>Take fewer neurons, spend fewer bits on each weight (quantization), or remove weights (pruning). Every network you can pick here was really built and tested.</p>
<p>Going down to 8 bits costs almost nothing. After that, halving the neurons beats halving the bits: {switch(strict, "32-16-16 with 8 bits", ' data-show=".map"')} is smaller and more accurate than {switch(q4, "64-32-32 with 4 bits", ' data-show=".map"')}.</p>
</div>
</div>
<figure class="card lab">
<div class="controls">
{chips("neurons", "Neurons in the hidden layers", [(v, v.capitalize()) for v in ("64-32-32", "32-16-16", "16-8-8", "none")], start_neurons)}
{chips("bits", "Bits per weight", [("32", "32"), ("8", "8"), ("6", "6"), ("4", "4"), ("late", "8, rounded afterwards")], start_bits)}
{chips("removed", "Weights removed", [("0", "None"), ("50", "50%"), ("75", "75%"), ("90", "90%")], start_removed)}
<p id="snap" class="note" aria-live="polite"></p>
</div>
<p class="read" aria-live="polite"><b id="lab-bytes"></b><b id="lab-right"></b><span id="lab-cost"></span></p>
<div class="wires"><canvas id="wires" aria-hidden="true"></canvas></div>
<div class="neuron">
<p class="title">One neuron up close</p>
<div class="weights"><span id="weight-top"></span><span>0</span><span id="weight-low"></span>
<svg id="weights" viewBox="0 -2.1 16 4.2" preserveAspectRatio="none" aria-hidden="true"></svg></div>
<p class="note" id="weights-note"></p>
</div>
<div class="map">
{key}
<div class="plot"><svg role="img" aria-label="Accuracy against size for {len(nets)} neural networks. The choices above go through the same networks.">{axes}{network_dots(plain_name, "")}</svg><div class="spot" aria-hidden="true"><i id="spot"></i></div><div class="tip" aria-hidden="true"></div></div>
</div>
</figure>
{more("steps", "compression")}
</section>

<section id="types" class="wrap">
<div class="head">
<h2>Who pays for it?</h2>
<div class="prose">
<p>One number for accuracy hides a lot. Pick a jet type and a network, and follow {1000:,} jets of that type to the labels they get.</p>
<p>The dots turn it around: of 10,000 other jets, how many slip through as that type? For Z, {switch(q4, "going down to 4 bits", ' data-type="z" data-show=".alarms"')} more than doubles that number.</p>
</div>
</div>
<figure class="card who">
<div class="bar">
{chips("type", "Jet type", [(c, f"{jet_drawing(c)}{JET_NAME[c]}") for c in CLASSES], "w")}
<p class="pick"><label for="types-model">Network</label> <select id="types-model" class="model">{model_options}</select></p>
</div>
<div class="flow">
<p class="title" id="flow-title"></p>
<ul>{"".join(f"<li>{JET_NAME[c]}</li>" for c in CLASSES)}</ul>
<canvas id="flow" aria-hidden="true"></canvas>
<ul id="flow-counts">{"<li></li>" * 5}</ul>
<p class="note" id="flow-note" aria-live="polite"></p>
</div>
<div class="alarms">
<p class="title" id="alarm-title"></p>
<canvas id="alarms" aria-hidden="true"></canvas>
<p class="note" id="alarm-note" aria-live="polite"></p>
</div>
</figure>
{more("jets", "labels")}
</section>

<section id="trust" class="wrap">
<div class="head">
<h2>Does it know when it is guessing?</h2>
<div class="prose">
<p>Every answer comes with a confidence. When a network says 80%, it should be right 80% of the time. The small networks keep to that.</p>
<p>Now take {switch(q4, "4 bits")} and go through the seeds. Each one is the same recipe with another random start, and it ends up too sure or too modest. {switch(logreg, "No hidden layers")} shows what broken looks like.</p>
</div>
</div>
<figure class="card trust">
<div class="bar">
{chips("seed", "Random seed", [(str(i), str(v)) for i, v in enumerate(trained["seeds"])], "0")}
<p class="pick"><label for="trust-model">Network</label> <select id="trust-model" class="model">{model_options}</select></p>
</div>
<div class="claims">
<label for="confidence">Jets it is <output id="confidence-value" for="confidence"></output> sure about</label>
<input type="range" id="confidence" min="0" max="10" step="1" value="3">
<div class="hundred" id="hundred" aria-hidden="true">{"<i></i>" * 100}<b id="claim"></b></div>
<p class="note" id="claims-note"></p>
</div>
<div class="gaps">
<p class="title">Too sure or too modest, at every level of confidence</p>
<div class="gap-plot"><span id="gap-top"></span><span>0</span><span id="gap-low"></span>
<svg id="gaps" viewBox="0 -1 11 2" preserveAspectRatio="none" aria-hidden="true"></svg></div>
<p class="ends"><span>less sure</span><span>very sure</span></p>
<p class="note" id="gaps-note"></p>
</div>
</figure>
{more("calibration", "measures")}
</section>

<section id="speed" class="wrap">
<div class="head">
<h2>Is smaller also faster?</h2>
<div class="prose">
<p>One jet at a time, barely. On a laptop processor most of the time goes into making the call. With many jets per call, small wins.</p>
<p>The LHC experiments run such networks on FPGAs, chips wired for the task, in well under a microsecond. Nothing here ran on one.</p>
</div>
</div>
<figure class="card race">
<div class="bar">
{chips("load", "Jets per call", [("one", "One"), ("batch", f'{base["batch_1024"]["batch_size"]:,}')], "one")}
<button type="button" class="btn" id="again">Run again</button>
</div>
<ul id="lanes">{lanes}</ul>
<p class="note" id="race-note"></p>
</figure>
{more("timing")}
</section>

<section id="guide" class="wrap">
<div class="head">
<h2>Everything else is in the guide</h2>
<div class="prose">
<p>Every table, how it was all done, what these results cannot tell, and the {win_bytes} bytes printed in full.</p>
<p><a class="btn solid" href="{PDF_FILENAME}">Read the full guide (PDF)</a></p>
</div>
</div>
<ol class="contents">
{contents_links}</ol>
</section>
</main>

<footer><div class="wrap">
<p>Data: <a href="https://doi.org/10.5281/zenodo.3602260">HLS4ML LHC Jet dataset</a> by M. Pierini, J. Duarte, N. Tran and M. Freytsis (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>), from <a href="https://api.openml.org/d/42468">OpenML 42468</a>. Quantized training: <a href="https://github.com/cern-nextgen/PQuantML">PQuantML</a> from CERN.</p>
<p>Code: <a href="{REPO_URL}">GitHub</a>, MIT License.</p>
</div></footer>
<script type="application/json" id="data">{json.dumps(page_data, separators=(",", ":"))}</script>
<script>
{js}</script>
</body>
</html>
"""

    return glued(page), glued(guide), chart_file


def main() -> None:
    summary = load_json("summary.json")
    timing = load_json("timing.json")
    ds = load_json("dataset_summary.json")
    onnx_ptq = load_json("onnx_ptq.json")
    qat = load_json("qat.json")
    pruning = load_json("pruning.json")
    trained = load_json("baselines_and_mlps.json")
    demo = load_json("demo.json")

    DOCS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    SCRATCH_GUIDE.parent.mkdir(parents=True, exist_ok=True)

    # Disable Jekyll on GitHub Pages
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    page, guide, chart = build_html(summary, timing, ds, onnx_ptq, qat, pruning, trained, demo)
    for path, text in ((DOCS / "index.html", page), (SCRATCH_GUIDE, guide), (ASSETS / "accuracy-vs-size.svg", chart)):
        path.write_text(text, encoding="utf-8")
        print(f"[build_docs] Wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

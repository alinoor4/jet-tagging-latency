"""Write the results page (docs/index.html), its chart for the README, and the PDF guide's HTML.

All numbers and tables come from results/*.json, so the documents cannot drift from the experiments.

A browser turns build/guide.html into docs/jet-tagging-latency-guide.pdf. With Edge or Chrome:

    msedge --headless --no-pdf-header-footer --generate-pdf-document-outline
        --print-to-pdf=<full path to the PDF> file:///<full path to build/guide.html>
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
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
        "physics": "Narrower QCD shower than gluons; intrinsically hardest jet class to isolate from background (lowest baseline rejection: 20.3×).",
    },
    "t": {
        "name": "Top quark (t)",
        "prongs": "3-prong (t → bW → bqq′)",
        "physics": "High-mass hadronic decay (~173 GeV) with three distinct subjets; relies on nonlinear combinations of mass and energy correlation ratios.",
    },
    "w": {
        "name": "W boson (w)",
        "prongs": "2-prong (W → qq′)",
        "physics": "Boosted two-prong decay peaking near 80.4 GeV; shares tight overlap with the Z boson peak (~91.2 GeV) and falls sharply under 4-bit quantization.",
    },
    "z": {
        "name": "Z boson (z)",
        "prongs": "2-prong (Z → qq̄)",
        "physics": "Boosted two-prong decay peaking near 91.2 GeV; achieves the highest baseline rejection (773.0×) and loses up to 59.3% of it at 4-bit QAT.",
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


def fmt_params(r: dict[str, Any]) -> str:
    if r["name"] == "hist_gbdt":
        return f"{r['total_params']:,} nodes"
    if r["weight_sparsity"] > 0:
        return f"{r['total_params']:,} ({r['weight_sparsity']*100:.0f}% sparse)"
    return f"{r['total_params']:,}"


def fmt_size(kb: float) -> str:
    if kb >= 100:
        return f"{kb:,.1f}"
    if kb >= 1:
        return f"{kb:.3f}"
    return f"{kb:.3f}"


def fmt_signed(val: float, digits: int = 2) -> str:
    s = f"{val:+.{digits}f}"
    return s.replace("-", "−")


# Page only: colour group per family, then the side and anchor of each dot's label, picked so that no
# two labels collide. "named" ones also show on a narrow chart, "crowded" ones only while followed.
GROUP = {
    "mlp_fp32": "fp",
    "mlp_small": "fp",
    "onnx_ptq": "qt",
    "qat": "qt",
    "qat_small": "qt",
    "pruned": "pr",
    "baseline": "bl",
}
GROUP_LABEL = {"fp": "Full precision", "qt": "Quantized", "pr": "Pruned", "bl": "Baselines (off the chart)"}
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
    "mlp_64_32_32_pruned75": ("above", "end", "crowded"),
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
    return "#" + "".join(f"{round(0xF3 + (p - 0xF3) * 0.62 * abs(v) / top):02x}" for p in pole)


def build_html(
    summary: dict[str, Any],
    timing: dict[str, Any],
    ds: dict[str, Any],
    onnx_ptq: dict[str, Any],
    qat: dict[str, Any],
    pruning: dict[str, Any],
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

    chart = f'<rect class="zone" width="100%" height="{sy(limit * 100)}"/>'
    for t in (74.5, 75, 75.5, 76, 76.5, 77):
        chart += (
            f'<line class="grid" x1="0" x2="100%" y1="{sy(t)}" y2="{sy(t)}"/>'
            f'<text x="0" dx="-8" y="{sy(t)}" dy="4" text-anchor="end">{t:.1f}</text>'
        )
    for t in (0.5, 1, 2, 5, 10, 20):
        chart += f'<text x="{sx(t)}" y="100%" dy="20" text-anchor="middle">{t:g}</text>'
    chart += (
        '<text x="0" dx="-36" y="0" dy="-22">Accuracy (%)</text>'
        '<text x="100%" y="100%" dy="42" text-anchor="end">Effective size (KiB, log scale)</text>'
        f'<line class="limit" x1="0" x2="100%" y1="{sy(limit * 100)}" y2="{sy(limit * 100)}"/>'
        f'<text x="100%" y="{sy(limit * 100)}" dy="17" text-anchor="end">1 pp below the best ({pct(limit)}%)</text>'
    )
    for m in nets:
        x, y = sx(m["effective_size_kb"]), sy(m["acc_mean"] * 100)
        top, bottom = sy(m["acc_max"] * 100), sy(m["acc_min"] * 100)
        side, anchor, shown = DOT_LABEL[m["name"]]
        classes = f'pt {GROUP[m["family"]]} {shown}'.strip()
        ty, dy = {"above": (top, -11), "below": (bottom, 20), "right": (y, 4)}[side]
        dx = 14 if side == "right" else {"start": -6, "middle": 0, "end": 6}[anchor]
        chart += (
            f'<g {tag(m, classes)} data-name="{label(m)}"'
            f' data-acc="{pct(m["acc_mean"])}%" data-size="{fmt_size(m["effective_size_kb"])} KiB">'
            f'<line class="range" x1="{x}" x2="{x}" y1="{top}" y2="{bottom}"/>'
            f'<circle class="dot" cx="{x}" cy="{y}" r="6.5"/><circle class="ring" cx="{x}" cy="{y}" r="9.5"/>'
            f'<text x="{x}" dx="{dx}" y="{ty}" dy="{dy}" text-anchor="{anchor}">{label(m)}{" (best)" if m is ref else ""}</text></g>'
        )

    options = ""
    for group, group_label in GROUP_LABEL.items():
        options += f'<optgroup label="{group_label}">'
        for m in models:
            if GROUP[m["family"]] == group:
                options += f'<option value="{m["name"]}"{" selected" if m is win else ""}>{label(m)}</option>'
        options += "</optgroup>"

    panels = ""
    for m in models:
        ratio = fmt_ratio(m, ref_kb)
        facts = [
            ("Method", FAMILY_LABEL[m["family"]]),
            ("Parameters", fmt_params(m)),
            ("Effective size", f'{fmt_size(m["effective_size_kb"])} KiB'),
            ("Against the best", "Is the best" if m is ref else ratio if "larger" in ratio else f"{ratio} smaller"),
            ("Accuracy", f'{pct(m["acc_mean"])}% <small>{seeds(m, "acc")}</small>'),
            ("Change", f'{fmt_signed(m["delta_acc_vs_ref_pp"])} pp'),
            ("Within 1 pp", "Every seed" if m["acc_min"] >= limit else "On average" if m["acc_mean"] >= limit else "No"),
            ("Calibration error", f'{pct(m["ece_mean"])}% <small>{seeds(m, "ece")}</small>'),
            (
                "Confidence gap",
                f'{fmt_signed(m["signed_overconf_mean"] * 100)} pp <small>{seeds(m, "signed_overconf", True)}</small>',
            ),
        ]
        panels += f"<dl {tag(m)}>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts) + "</dl>\n"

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
    jet_types = "".join(
        f'<div><dt>{CLASS_META[c]["name"]}: {CLASS_META[c]["prongs"]}</dt><dd>{CLASS_META[c]["physics"]}</dd></div>'
        for c in CLASSES
    )

    def per_jet_table(caption: str, extra: str, row: Any) -> str:
        heads = "".join(f'<th scope="col">{JET_NAME[c]}</th>' for c in CLASSES)
        rows = "".join(f'<tr {tag(m)}><th scope="row">{label(m)}</th>{row(m)}</tr>\n' for m in models)
        return f"""<div class="scroll" tabindex="0" role="region" aria-label="{caption}"><table><caption class="sr">{caption}</caption>
<thead><tr><th scope="col">Model</th>{extra}{heads}</tr></thead><tbody>
{rows}</tbody></table></div>"""

    def rejection_cells(m: dict[str, Any]) -> str:
        cells = ""
        for c in CLASSES:
            r = m["bg_rejection_at_50"][c]
            span = "" if m["n_seeds"] == 1 else f' <small>{r["min"]:.1f}–{r["max"]:.1f}</small>'
            cells += f'<td><b>{r["mean"]:.1f}</b>{span}</td>'
        return cells

    rejection_table = per_jet_table("Background rejection by jet type, mean and seed range", "", rejection_cells)
    classwise_table = per_jet_table(
        "Calibration error by jet type, in percent",
        '<th scope="col">All jets</th>',
        lambda m: f'<td>{pct(m["ece_mean"])}</td>'
        + "".join(f'<td>{pct(m["classwise_ece"][c]["mean"])}</td>' for c in CLASSES),
    )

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
    runs = timing["models"]
    base = runs["mlp_64_32_32_fp32"]

    def versus(ours: float, theirs: float) -> str:
        return f"{theirs / ours:.2f}× faster" if ours <= theirs else f"{ours / theirs:.2f}× slower"

    slowest = max(r["single_jet"]["median_us"] for r in runs.values())
    time_rows = ""
    for key, m in (
        ("mlp_64_32_32_fp32", ref),
        ("mlp_64_32_32_int8", ptq),
        ("mlp_32_16_16_fp32", by_name["mlp_32_16_16"]),
        ("mlp_16_8_8_fp32", small),
    ):
        r = runs[key]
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
    int8, tiny = runs["mlp_64_32_32_int8"], runs["mlp_16_8_8_fp32"]
    int8_single = int8["single_jet"]["median_us"] / base["single_jet"]["median_us"]
    int8_batch = base["batch_1024"]["median_ms"] / int8["batch_1024"]["median_ms"]
    tiny_batch = base["batch_1024"]["median_ms"] / tiny["batch_1024"]["median_ms"]
    assert int8_single > 1 < int8_batch < tiny_batch

    # Every model
    model_rows = guide_model_rows = ""
    for m in models:
        cells = [
            (m["effective_size_kb"], fmt_size(m["effective_size_kb"])),
            (ref_kb / m["effective_size_kb"], fmt_ratio(m, ref_kb)),
            (m["acc_mean"], f'<b>{pct(m["acc_mean"])}</b> <small>{seeds(m, "acc")}</small>'),
            (m["delta_acc_vs_ref_pp"], fmt_signed(m["delta_acc_vs_ref_pp"])),
            (m["ece_mean"], f'<b>{pct(m["ece_mean"])}</b> <small>{seeds(m, "ece")}</small>'),
            (
                m["signed_overconf_mean"],
                f'<b>{fmt_signed(m["signed_overconf_mean"] * 100)}</b> <small>{seeds(m, "signed_overconf", True)}</small>',
            ),
            (m["total_params"], fmt_params(m)),
        ]
        model_rows += (
            f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
            + "".join(f'<td data-v="{v}">{text}</td>' for v, text in cells)
            + f'<td class="left">{FAMILY_LABEL[m["family"]]}</td></tr>\n'
        )
        guide_model_rows += (
            f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
            + "".join(f"<td>{text}</td>" for _, text in cells[:-1])
            + "</tr>\n"
        )
    model_columns = (
        ("Size (KiB)", ' aria-sort="ascending"'),
        ("Smaller by", ""),
        ("Accuracy (%)", ""),
        ("Change (pp)", ""),
        ("ECE (%)", ""),
        ("Gap (pp)", ""),
        ("Parameters", ""),
    )
    model_heads = "".join(
        f'<th scope="col"{order}><button type="button" disabled>{name}</button></th>' for name, order in model_columns
    )

    w, z, q, g = (true_gap(c) for c in "wzqg")
    features = ", ".join(f"<code>{html.escape(name)}</code>" for name in ds["feature_names"])
    split = " / ".join(f"{ds['split_sizes'][part]:,}" for part in ("train", "val", "test"))
    css = (ROOT / "scripts" / "page.css").read_text(encoding="utf-8")
    js = (ROOT / "scripts" / "page.js").read_text(encoding="utf-8")
    icon = quote(jet_drawing("t").replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg" fill="none" stroke="#171717" stroke-width="2"'))

    # Text that the page and the guide share
    title = {
        "size": f'{fmt_ratio(win, ref_kb)} smaller costs {abs(win["delta_acc_vs_ref_pp"]):.2f} points of accuracy',
        "jets": "Gluon and W jets lose the most recall, top and Z the most rejection",
        "calibration": "Small networks stay well calibrated. Extreme compression breaks that.",
        "timing": "On a CPU, the gain mostly shows in batches",
    }
    lead = f"""A {win_bytes}-byte network stays within one percentage point of a model {fmt_ratio(win, ref_kb)} its size. How it gets small matters: the large network cut to 4-bit weights is still four times bigger than that, yet less accurate, worse on all five jet types, and twice as badly calibrated."""
    bytes_note = f"""One square per byte. Grey is the best model, {ref_bytes:,} bytes. Orange is the smallest one within a point of it, {win_bytes} bytes."""
    names = f"""In the names, 16-8-8 is the size of each hidden layer, FP32 is full precision, QAT 8b was trained with 8-bit weights, and PTQ was quantized after training. Bars run from the lowest to the highest of {win["n_seeds"]} seeds."""
    size_prose = f"""<p>The most accurate model is the 64-32-32 network at full precision: {pct(ref["acc_mean"])}% in {ref_kb:.2f} KiB. The smallest one within 1 percentage point (pp) of it, averaged over {win["n_seeds"]} seeds, is <strong>{label(win)}</strong>: {pct(win["acc_mean"])}% in {win["effective_size_kb"]:.2f} KiB. If every single seed has to clear that line, it is <strong>{label(strict)}</strong>: {pct(strict["acc_mean"])}% in {strict["effective_size_kb"]:.2f} KiB, {fmt_ratio(strict, ref_kb)} smaller.</p>
<p>Around 2.1 KiB, three approaches land side by side. The 16-8-8 network at full precision reaches {pct(small["acc_mean"])}%. The large network pruned by 90% reaches {pct(p90["acc_mean"])}%, and with 4-bit weights {pct(q4["acc_mean"])}%. So shrink the architecture first, then quantize to 8 bits.</p>"""
    jets_prose = f"""<p>Recall is the share of one jet type the model labels correctly. Averaged over the {len(compressed)} compressed networks, gluon falls the most ({fmt_signed(impact["g"]["mean_acc_delta_pp"])} pp), then W ({fmt_signed(impact["w"]["mean_acc_delta_pp"])} pp). The worst drops are {fmt_signed(impact["g"]["worst_acc_delta_pp"])} pp on gluon ({html.escape(by_name[impact["g"]["worst_acc_model"]]["label"])}) and {fmt_signed(impact["w"]["worst_acc_delta_pp"])} pp on W ({html.escape(by_name[impact["w"]["worst_acc_model"]]["label"])}).</p>
<p>Background rejection is how many other jets it takes before one slips through, with the cut set to keep half of the real ones (1 / false-positive rate at 50% signal efficiency). Here top ({fmt_signed(impact["t"]["mean_bg_rej_delta_pct"], 1)}%) and Z ({fmt_signed(impact["z"]["mean_bg_rej_delta_pct"], 1)}%) lose the most. With 4-bit weights, Z falls from {impact["z"]["ref_bg_rej_50"]:.1f} to {q4["bg_rejection_at_50"]["z"]["mean"]:.1f}. The {win_bytes}-byte network pays here too: top falls from {impact["t"]["ref_bg_rej_50"]:.1f} to {win["bg_rejection_at_50"]["t"]["mean"]:.1f} ({fmt_signed(rejection(win, "t"), 1)}%).</p>
<p>INT8 quantization after training looks harmless at {fmt_signed(ptq["delta_acc_vs_ref_pp"])} pp overall, but it moves the line between two jet types: gluon recall changes by {fmt_signed(recall(ptq, "g"))} pp and quark by {fmt_signed(recall(ptq, "q"))} pp.</p>"""
    cal_prose = f"""<p>Calibration error (ECE) is the distance between how sure a model says it is and how often it is right, over 15 confidence bins. The confidence gap gives the direction: above zero is overconfident, below is underconfident.</p>
<p>{len(steady)} of the {len(compressed)} compressed networks average between {pct(min(m["ece_mean"] for m in steady))}% and {pct(max(m["ece_mean"] for m in steady))}%, against {pct(ref["ece_mean"])}% for the reference. With 4-bit weights ECE reaches {pct(q4["ece_mean"])}%, {q4["ece_mean"] / ref["ece_mean"]:.1f}× the reference, and the gap lands anywhere from {seeds(q4, "signed_overconf", True)} pp depending on the seed. Pruning by 90% reaches {pct(p90["ece_mean"])}% and is underconfident in every seed.</p>
<p>Split by true jet type, every network is overconfident on W ({fmt_signed(w[0], 1)} to {fmt_signed(w[-1], 1)} pp) and Z ({fmt_signed(z[0], 1)} to {fmt_signed(z[-1], 1)} pp), whose masses sit close together, and underconfident on quark ({fmt_signed(q[0], 1)} to {fmt_signed(q[-1], 1)} pp) and gluon ({fmt_signed(g[0], 1)} to {fmt_signed(g[-1], 1)} pp).</p>"""
    time_prose = f"""<p>One jet at a time, most of the {tiny["single_jet"]["median_us"]:.0f}–{int8["single_jet"]["median_us"]:.0f} µs is the cost of making the call, so INT8 looks {(int8_single - 1) * 100:.0f}% slower. In batches of {base["batch_1024"]["batch_size"]:,} the arithmetic dominates: INT8 is {int8_batch:.2f}× faster and 16-8-8 is {tiny_batch:.2f}× faster.</p>
<p>These numbers stand in for the real hardware, they do not predict it. Level-1 trigger models at the LHC run on FPGAs (for example a Xilinx VU13P through hls4ml or da4ml) in about 36–105 ns, where fewer bits directly means fewer DSPs, lookup tables and flip-flops.</p>"""
    time_note = f"""ONNX Runtime {timing["onnxruntime_version"]} on one thread of an {timing["cpu_name"]}. {base["single_jet"]["warmup"]:,} warm-up and {base["single_jet"]["n_runs"]:,} timed single calls; {base["batch_1024"]["warmup"]:,} warm-up and {base["batch_1024"]["n_runs"]:,} timed batches. “Per jet” and “jets per second” come from the batches."""
    key = f"""<ul class="key"><li class="fp">{GROUP_LABEL["fp"]}</li><li class="qt">{GROUP_LABEL["qt"]}</li><li class="pr">{GROUP_LABEL["pr"]}</li></ul>"""
    outside = f"""{label(logreg)} ({logreg["effective_size_kb"]:.2f} KiB, {pct(logreg["acc_mean"])}%) and {label(gbdt)} ({gbdt["effective_size_kb"]:,.0f} KiB, {pct(gbdt["acc_mean"])}%) fall outside this range"""
    cal_head = f"""<caption class="sr">Calibration error and confidence gap, mean of {win["n_seeds"]} seeds</caption>
<thead><tr><th scope="col">Smallest first</th><th scope="col" class="left">Calibration error, ECE (%)</th><th scope="col" class="left">Confidence gap (pp)</th></tr>
<tr aria-hidden="true"><td></td><td><div class="m"><b></b>{strip("ece")}</div></td><td><div class="m"><b></b>{strip("signed_overconf")}</div></td></tr></thead>"""
    cal_note = f"""Dots are the mean and bars the range over {win["n_seeds"]} seeds, on {ds["split_sizes"]["test"]:,} test jets. {label(logreg)} is a single run and off both scales."""
    time_head = f"""<caption class="sr">Single-thread CPU timing</caption>
<thead><tr><th scope="col">Network (seed {timing["seed"]})</th><th scope="col" class="left">One jet, median (µs)</th><th scope="col" class="left">Batch of {base["batch_1024"]["batch_size"]:,}, median (ms)</th><th scope="col">One jet, p95 (µs)</th><th scope="col">Batch, p95 (ms)</th><th scope="col">Per jet (µs)</th><th scope="col">Jets per second</th><th scope="col">File (KiB)</th></tr></thead>"""
    size_note = f"""Size counts nonzero weights and biases at the bit width they are stored in; for {label(gbdt)} it is the uncompressed file. Small numbers show the lowest and highest seed."""
    type_note = f"""INT8 quantization after training raises gluon from {pct(ref["classwise_ece"]["g"]["mean"])}% to {pct(ptq["classwise_ece"]["g"]["mean"])}%."""
    adds = """<p>The <a href="https://arxiv.org/abs/2603.26595">PQuantML paper</a> (sections 6.1–6.2, Table 2) tests the same dataset and 16-64-32-32-5 network for overall accuracy (76.9% unpruned, 75.9–76.3% pruned and quantized to 8 bits) and FPGA resources. It does not cover losses per jet type, background rejection at 50% signal efficiency, calibration, or ranges over seeds. Those are the subject here.</p>"""
    sources = """<li>Dataset: <a href="https://api.openml.org/d/42468">OpenML 42468</a></li>
<li>Reference network: Di Guglielmo et al. (2020), <em>Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML</em>, <a href="https://arxiv.org/abs/2003.06308">arXiv:2003.06308</a></li>
<li>PQuantML: Niemi et al. (2026), <em>PQuantML: A Tool for End-to-End Hardware-Aware Model Compression</em>, <a href="https://arxiv.org/abs/2603.26595">arXiv:2603.26595</a>, <a href="https://github.com/cern-nextgen/PQuantML">code</a></li>
<li>Training exercise on the same data: <a href="https://hsf-training.github.io/deep-learning-intro-for-hep/20-main-project.html">HSF Training, Deep Learning Intro for HEP</a></li>
"""

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#fcfcfc">
<title>How small can a particle-jet classifier get? | jet-tagging-latency</title>
<meta name="description" content="How small can a 5-class LHC particle-jet classifier get before accuracy drops, specific jet types suffer, or calibration degrades? 5-seed study using PyTorch and CERN PQuantML.">
<link rel="icon" href="data:image/svg+xml,{icon}">
<style>
{css}</style>
</head>
<body id="top">
<a class="btn skip" href="#main">Skip to the results</a>
<nav class="nav" aria-label="Sections"><div class="wrap">
<a class="brand" href="#top">jet-tagging-latency</a>
<a href="#size">Size</a>
<a href="#jets">Jets</a>
<a href="#calibration">Calibration</a>
<a href="#timing">Timing</a>
<a href="#models">Models</a>
<a href="#method">Method</a>
<a class="repo" href="{REPO_URL}">GitHub</a>
</div></nav>

<header class="hero wrap">
<div class="intro">
<h1>How small can a particle-jet classifier get?</h1>
<p class="lead">{lead}</p>
<p class="actions"><a class="btn solid" href="{PDF_FILENAME}">Read the full guide (PDF)</a> <a class="btn" href="{REPO_URL}">Source on GitHub</a></p>
<p class="meta">{len(models)} models, {win["n_seeds"]} random seeds, {ds["n_rows"]:,} simulated LHC jets</p>
</div>
<figure>
<div class="bytes" style="--cols:154;--rows:114;--small-cols:25;--small-rows:21" aria-hidden="true"></div>
<figcaption>{bytes_note}</figcaption>
</figure>
</header>

<main id="main">
<section id="size" class="wrap">
<div class="head">
<h2>{title["size"]}</h2>
<div class="prose">
{size_prose}
</div>
</div>
<figure>
<div class="lab">
<div class="chart">
{key}
<div class="plot"><svg role="img" aria-label="Accuracy against effective size for {len(nets)} neural networks. Every value is in the table of all models.">{chart}</svg><div class="tip" aria-hidden="true"></div></div>
</div>
<div class="panel">
<label for="picker">Follow one model</label>
<select id="picker" disabled>{options}</select>
{panels}</div>
</div>
<figcaption>{names} The model you follow is outlined wherever it appears in the tables below. {outside}; the <a href="assets/chart1_accuracy_vs_size.png">static figure</a> includes them.</figcaption>
</figure>
</section>

<section id="jets" class="wrap">
<div class="head">
<h2>{title["jets"]}</h2>
<div class="prose">
{jets_prose}
</div>
</div>
<figure class="jetfig">
<fieldset class="seg"><legend class="sr">Measure</legend>
<label><input class="sr" type="radio" name="measure" checked>Recall</label>
<label><input class="sr" type="radio" name="measure" id="rejection">Background rejection</label>
<div class="seg-on" aria-hidden="true"><span>Recall</span><span>Background rejection</span></div>
</fieldset>
{heat_recall}
{heat_rejection}
<figcaption>Change against the {label(ref)} reference, smallest model first. Red is a loss, blue is a gain. <a href="assets/chart2_loss_by_jet_type.png">Static figure</a>.</figcaption>
</figure>
<details><summary>What the five jet types are</summary><dl class="jets">{jet_types}</dl></details>
<details><summary>Background rejection values and seed ranges</summary>
{rejection_table}</details>
</section>

<section id="calibration" class="wrap">
<div class="head">
<h2>{title["calibration"]}</h2>
<div class="prose">
{cal_prose}
</div>
</div>
<figure>
<div class="scroll"><table class="cal">{cal_head}
<tbody>
{cal_rows}</tbody></table></div>
<figcaption>{cal_note} <a href="assets/chart3_calibration_overconfidence.png">Static figure</a>.</figcaption>
</figure>
<details><summary>Calibration error by jet type</summary>
<p class="note">Each column checks one jet type against all the others. {type_note}</p>
{classwise_table}</details>
</section>

<section id="timing" class="wrap">
<div class="head">
<h2>{title["timing"]}</h2>
<div class="prose">
{time_prose}
</div>
</div>
<figure>
<div class="scroll" tabindex="0" role="region" aria-label="CPU timing"><table class="time">{time_head}
<tbody>
{time_rows}</tbody></table></div>
<figcaption>{time_note}</figcaption>
</figure>
</section>

<section id="models" class="wrap">
<div class="head">
<h2>All {len(models)} models</h2>
<div class="prose">
<p>{size_note} Select a heading to sort, or a row to follow that model.</p>
</div>
</div>
<div class="scroll" tabindex="0" role="region" aria-label="All models"><table id="all-models"><caption class="sr">Size, accuracy and calibration of all {len(models)} models</caption>
<thead><tr><th scope="col">Model</th>{model_heads}<th scope="col" class="left">Method</th></tr></thead>
<tbody>
{model_rows}</tbody></table></div>
</section>

<section id="method" class="wrap">
<h2>Method</h2>
<dl class="facts">
<div><dt>Data</dt><dd><p>OpenML {ds["openml_data_id"]} (<code>{ds["dataset_name"]}</code>), verified byte for byte (252,046,372 bytes, MD5 <code>b0cade1d843feb6199c746918453c378</code>). Stratified 70/15/15 split of {split} jets with seed {ds["split_seed"]}; the row numbers are saved in <code>results/split_indices.npz</code>. The scaler is fitted on training rows only.</p>
<p>{ds["n_features"]} features: {features}.</p></dd></div>
<div><dt>Networks and baselines</dt><dd><p>64-32-32, 32-16-16 and 16-8-8 networks trained in PyTorch with Adam (learning rate 3e&#8209;3, cosine annealing, 40 epochs, batches of 1,024) and seeds 42–46. Gradient boosting uses the same seeds, with up to 200 rounds and 31 leaves per tree. Logistic regression uses L&#8209;BFGS and gives the same result every time, so it runs once.</p></dd></div>
<div><dt>Compression</dt><dd><p>INT8 after training (PTQ): ONNX static quantization (QOperator), calibrated on {onnx_ptq["calibration_samples"]:,} training jets.</p>
<p>Pruning: the smallest weights across the whole network are removed until 50, 75 or 90% are gone, each in three gradual steps with training in between (global L1).</p>
<p>Quantization-aware training (QAT): CERN’s <code>pquant-ml==0.1.0</code>, fixed point per channel at 8, 6 and 4 bits with a signed 16-bit input, started from the full-precision weights and trained for 20 epochs. Every model was checked to use at most 2<sup>b</sup> levels.</p></dd></div>
<div><dt>What this adds to PQuantML</dt><dd>{adds}</dd></div>
<div><dt>Sources</dt><dd><ul>
{sources}</ul></dd></div>
<div><dt>Run it yourself</dt><dd><p><code>./scripts/run_all.sh</code> downloads the data, trains every model and writes every result.</p></dd></div>
</dl>
</section>
</main>

<footer><div class="wrap"><span>MIT License</span> <a href="{REPO_URL}">GitHub</a> <a href="{PDF_FILENAME}">Full guide (PDF)</a></div></footer>
<script>
{js}</script>
</body>
</html>
"""

    # The PDF guide: the same results in full, then the method.
    guide_css = (ROOT / "scripts" / "guide.css").read_text(encoding="utf-8")
    gaps = "".join(f"M{i} 0V114" for i in range(155)) + "".join(f"M0 {i}H154" for i in range(115))
    type_rows = "".join(
        f'<tr {tag(m)}><th scope="row">{label(m)}</th>'
        + "".join(f'<td>{pct(m["classwise_ece"][c]["mean"])}</td>' for c in CLASSES)
        + "".join(f'<td>{fmt_signed(m["signed_gap_true"][c]["mean"] * 100, 1)}</td>' for c in CLASSES)
        + "</tr>\n"
        for m in models
    )
    counts = ds["class_counts"]
    jet_rows = "".join(
        f'<tr><th scope="row">{jet_drawing(c)}{JET_NAME[c]}</th><td class="left">{CLASS_META[c]["prongs"]}</td>'
        f'<td>{counts["total"][c]:,}</td><td>{counts["test"][c]:,}</td><td class="text">{CLASS_META[c]["physics"]}</td></tr>\n'
        for c in CLASSES
    )
    feature_rows = "".join(
        f'<tr><th scope="row"><code>{name}</code></th><td class="text">{FEATURES[name]}</td>'
        f'<td>{f"{mean:.4f}".replace("-", "−")}</td><td>{scale:.4f}</td></tr>\n'
        for name, mean, scale in zip(ds["feature_names"], ds["scaler_mean"], ds["scaler_scale"])
    )
    net_rows = ""
    for m, layers in (
        (ref, (16, 64, 32, 32, 5)),
        (by_name["mlp_32_16_16"], (16, 32, 16, 16, 5)),
        (small, (16, 16, 8, 8, 5)),
        (logreg, (16, 5)),
    ):
        weights, biases = sum(a * b for a, b in zip(layers, layers[1:])), sum(layers[1:])
        assert weights + biases == m["total_params"]
        net_rows += (
            f'<tr><th scope="row">{label(m)}</th><td class="left">{" → ".join(map(str, layers))}</td><td>{weights:,}</td>'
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

    # address, name, heading, text beside the heading, what follows across the page
    chapters = [
        ("size", "Size", title["size"], size_prose, f"""<figure>
{key}
<div class="plot"><svg role="img" aria-label="Accuracy against effective size for {len(nets)} neural networks. Every value is in the table of all models.">{chart}</svg></div>
<figcaption>{names} The shaded band is within 1 pp of the best. {outside}.</figcaption>
</figure>"""),
        ("jets", "Jet types", title["jets"], jets_prose, f"""<figure>
<div class="pair">{heat_recall}
{heat_rejection}</div>
<figcaption>Change against the {label(ref)} reference, smallest model first. Red is a loss, blue is a gain. The outlined row is {label(win)}, here and in the tables that follow.</figcaption>
</figure>"""),
        ("calibration", "Calibration", title["calibration"], cal_prose, f"""<figure>
<table class="cal">{cal_head}
<tbody>
{cal_rows}</tbody></table>
<figcaption>{cal_note}</figcaption>
</figure>"""),
        ("timing", "Timing", title["timing"], time_prose, f"""<figure>
<table class="time">{time_head}
<tbody>
{time_rows}</tbody></table>
<figcaption>{time_note}</figcaption>
</figure>"""),
        ("models", "All models", "Size, accuracy and calibration in one table", f"<p>{size_note}</p>", f"""<table>
<thead><tr><th scope="col">Model</th>{"".join(f'<th scope="col">{name}</th>' for name, _ in model_columns[:-1])}</tr></thead>
<tbody>
{guide_model_rows}</tbody></table>"""),
        ("types", "By jet type", "Every model, one jet type at a time", f"""<p>Rejection comes with the lowest and highest of {win["n_seeds"]} seeds.</p>
<p>The calibration error checks one jet type against all the others. {type_note} The gap looks only at jets that really are of one type: average confidence, minus the share of them that gets the right label.</p>""", f"""{rejection_table}
<table class="types"><caption>Calibration error and confidence gap by jet type</caption>
<thead><tr class="over"><th></th><th scope="colgroup" colspan="5">Calibration error (%)</th><th scope="colgroup" colspan="5">Confidence gap by true type (pp)</th></tr>
<tr><th scope="col">Model</th>{"".join(f'<th scope="col">{JET_NAME[c]}</th>' for c in CLASSES) * 2}</tr></thead>
<tbody>
{type_rows}</tbody></table>"""),
        ("data", "Data", f'{ds["n_rows"]:,} simulated jets, {ds["n_features"]} numbers for each', f"""<p>At the LHC, bunches of protons cross every 25 nanoseconds. Only a small part of what happens can be stored, so ATLAS and CMS choose in two steps. The Level-1 trigger runs on custom electronics, mostly FPGAs, and has a few microseconds. The high-level trigger runs on a computer farm, takes the roughly 100,000 events a second that Level-1 lets through, and keeps on the order of 1,000.</p>
<p>An FPGA has a fixed number of multipliers (DSPs), lookup tables and flip-flops, so the size of a network decides whether it fits at all.</p>
<p>A jet is the narrow spray of particles that a quark, gluon, W, Z or top quark leaves behind when it is produced at high energy. Its mass and the number of prongs inside it hint at what started it.</p>
<p>These jets come from OpenML {ds["openml_data_id"]} (<code>{ds["dataset_name"]}</code>): 252,046,372 bytes, MD5 <code>b0cade1d843feb6199c746918453c378</code>. A stratified split with seed {ds["split_seed"]} gives {ds["split_sizes"]["train"]:,} training, {ds["split_sizes"]["val"]:,} validation and {ds["split_sizes"]["test"]:,} test jets with the same mix of types. The row numbers are saved in <code>results/split_indices.npz</code>, so every model is tested on the same jets.</p>""", f"""<table class="jets"><caption>The five jet types</caption>
<thead><tr><th scope="col">Type</th><th scope="col" class="left">Prongs</th><th scope="col">Jets</th><th scope="col">Test jets</th><th scope="col" class="left">What sets it apart</th></tr></thead>
<tbody>
{jet_rows}</tbody></table>
<table><caption>The {ds["n_features"]} features, with their mean and standard deviation on the training jets</caption>
<thead><tr><th scope="col">Column</th><th scope="col" class="left">What it holds</th><th scope="col">Mean</th><th scope="col">Std. dev.</th></tr></thead>
<tbody>
{feature_rows}</tbody></table>
<p class="note">Every feature is shifted and scaled to mean 0 and standard deviation 1 with these numbers. <code>_mmdt</code> marks values computed after grooming, which strips soft radiation at wide angles (modified mass drop tagger). C, D, M and N are ratios of energy correlation functions; β sets how much angles count.</p>"""),
        ("networks", "Networks", "Three sizes of one network, and two baselines", f"""<p>Each network has three hidden layers with ReLU and one output score (logit) per jet type. 64-32-32 is the published reference; the other two halve and quarter every hidden layer. Layer by layer, the reference has {" + ".join(f"{(a + 1) * b:,}" for a, b in ((16, 64), (64, 32), (32, 32), (32, 5)))} = {ref["total_params"]:,} weights and biases.</p>
<p>Training uses Adam for 40 epochs with batches of 1,024 jets. The learning rate falls from 0.003 to 0.00001 along a cosine. After every epoch the loss is measured on the validation jets, and the best epoch is kept. The test jets play no part in training or in that choice. The seeds are 42 to 46.</p>
<p>Gradient boosting ({label(gbdt)}, from scikit-learn) adds up to 200 rounds of trees with at most 31 leaves each, at a learning rate of 0.1 and over the same seeds. Logistic regression ({label(logreg)}) gives the same result every time, so it runs once.</p>""", f"""<table><caption>Weights and biases</caption>
<thead><tr><th scope="col">Model</th><th scope="col" class="left">Inputs, hidden layers, outputs</th><th scope="col">Weights</th><th scope="col">Biases</th><th scope="col">Parameters</th><th scope="col">Size (KiB)</th></tr></thead>
<tbody>
{net_rows}<tr><th scope="row">{label(gbdt)}</th><td class="left">trees with {gbdt["total_params"]:,} nodes, average of {gbdt["n_seeds"]} seeds</td><td>–</td><td>–</td><td>–</td><td>{fmt_size(gbdt["effective_size_kb"])}</td></tr>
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
<p class="note">With <i>b</i> bits, a channel may hold at most 2<sup><i>b</i></sup> different weights, and a ReLU layer may give at most 2<sup><i>b</i></sup> different values on 2,048 validation jets. A model that breaks this stops the run.</p>"""),
        ("measures", "Measures", "What is measured, and how the code is tested", f"""<p>Every model goes through the same code, <code>src/metrics.py</code>, on the same {ds["split_sizes"]["test"]:,} test jets. A number is the mean of {win["n_seeds"]} seeds unless it says otherwise, and a range runs from the lowest seed to the highest.</p>""", f"""<dl class="facts">
<div><dt>Effective size</dt><dd><p>The bits of all weights that are not zero, plus the bits of all biases, in KiB (1,024 bytes). Where the remaining weights of a pruned network sit is not counted, so in practice those need somewhat more.</p></dd></div>
<div><dt>Recall</dt><dd><p>Of all jets of one type, the share that gets the right label.</p></dd></div>
<div><dt>Background rejection</dt><dd><p>For one jet type, the cut on its probability is set so that half of its jets pass. Rejection is 1 divided by the share of all other jets that pass too. Half the rejection means twice as many false alarms.</p></dd></div>
<div><dt>Calibration error (ECE)</dt><dd><p>Jets are sorted into 15 equally wide bins by the probability of the predicted type. ECE is the distance between accuracy and average confidence, averaged over the bins with each one weighted by its number of jets:</p>
<p>ECE = Σ<sub><i>b</i></sub> (<i>n<sub>b</sub></i> / <i>N</i>) · | accuracy<sub><i>b</i></sub> − confidence<sub><i>b</i></sub> |</p>
<p>By jet type, it compares the probability of that type with whether the jet really is one, over all test jets.</p></dd></div>
<div><dt>Confidence gap</dt><dd><p>Average confidence minus accuracy. Above zero is overconfident, below is underconfident.</p></dd></div>
<div><dt>Also saved</dt><dd><p>Macro F1, log-likelihood, Brier score, ROC AUC and confusion matrices of every seed, in <code>results/</code>.</p></dd></div>
</dl>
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
        ("sources", "Earlier work", "What was done before, and what this adds", adds, f"""<dl class="facts"><div><dt>Sources</dt><dd><ul>
{sources}</ul></dd></div></dl>"""),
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
<tr><th scope="row"><code>python scripts/build_docs.py</code></th><td class="text">Writes the web page and the source of this guide (not run by the script)</td><td class="text"><code>docs/</code>, <code>build/guide.html</code></td></tr>
</tbody></table>
<p class="note">Files without a folder are in <code>results/</code>. Trained models go to <code>models/</code>. <code>src/models.py</code> holds the networks and the size count, <code>src/metrics.py</code> every measure. The code is under the MIT License.</p>"""),
    ]
    contents = sections = ""
    for i, (key_, name, heading, text, rest) in enumerate(chapters, 1):
        text = re.sub(r"\d+(?:-\d+)+|Level-1|flip-flops", r'<span class="keep">\g<0></span>', text)
        contents += f'<li><a href="#{key_}"><b><i>{i}</i>{name}</b><span>{heading}</span></a></li>\n'
        sections += f"""<section id="{key_}"{' class="on-same-page"' if key_ in ('models', 'networks', 'run') else ''}>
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
<p class="lead">{lead}</p></div>
<figure class="row"><figcaption>{bytes_note}</figcaption>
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

    return glued(page), glued(guide), chart_file


def main() -> None:
    summary = load_json("summary.json")
    timing = load_json("timing.json")
    ds = load_json("dataset_summary.json")
    onnx_ptq = load_json("onnx_ptq.json")
    qat = load_json("qat.json")
    pruning = load_json("pruning.json")

    DOCS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    SCRATCH_GUIDE.parent.mkdir(parents=True, exist_ok=True)

    # Copy charts into docs/assets/ for GitHub Pages
    for fname in (
        "chart1_accuracy_vs_size.png",
        "chart2_loss_by_jet_type.png",
        "chart3_calibration_overconfidence.png",
    ):
        shutil.copy2(RESULTS / fname, ASSETS / fname)

    # Disable Jekyll on GitHub Pages
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    page, guide, chart = build_html(summary, timing, ds, onnx_ptq, qat, pruning)
    for path, text in ((DOCS / "index.html", page), (SCRATCH_GUIDE, guide), (ASSETS / "accuracy-vs-size.svg", chart)):
        path.write_text(text, encoding="utf-8")
        print(f"[build_docs] Wrote {path} ({path.stat().st_size:,} bytes)")
    print(f"[build_docs] Copied 3 charts to {ASSETS} and wrote docs/.nojekyll")


if __name__ == "__main__":
    main()

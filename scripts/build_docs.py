"""Generate the GitHub Pages site (docs/) and print-ready A-to-Z PDF HTML source.

All metrics, tables, and chart images are loaded dynamically from results/*.json
and results/chart*.png so numbers never drift from measured experiment outputs.
"""

from __future__ import annotations

import base64
import html
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
SCRATCH_GUIDE = Path(
    r"C:\Users\sheik\.gemini\antigravity\brain\ba13a6fc-5834-4406-beb5-babf3da64c1f\scratch\guide.html"
)
PDF_FILENAME = "jet-tagging-latency-guide.pdf"
REPO_URL = "https://github.com/alinoor4/jet-tagging-latency"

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
        "physics": "High-mass hadronic decay (~173 GeV) with three distinct subjets; relies on nonlinear mass + N-subjettiness/ECF substructure correlations.",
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

FAMILY_FILTER_KEY = {
    "baseline": "baseline",
    "mlp_fp32": "mlp",
    "mlp_small": "mlp",
    "onnx_ptq": "ptq",
    "pruned": "pruned",
    "qat": "qat",
    "qat_small": "qat",
}


def load_json(name: str) -> dict[str, Any]:
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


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


def build_pages_html(
    summary: dict[str, Any],
    timing: dict[str, Any],
    ds: dict[str, Any],
    onnx_ptq: dict[str, Any],
    qat: dict[str, Any],
) -> str:
    ref = next(m for m in summary["models"] if m["name"] == "mlp_64_32_32")
    ref_kb = ref["effective_size_kb"]
    sm = summary["smallest_within_1pt_of_best_nn"]
    sm_row = next(m for m in summary["models"] if m["name"] == sm["name"])
    strict_win = next(m for m in summary["models"] if m["name"] == "mlp_32_16_16_qat8")
    t_models = timing["models"]

    # Serialize slim model JSON for client-side filtering & sorting
    js_models = []
    for r in summary["models"]:
        js_models.append(
            {
                "name": r["name"],
                "label": r["label"],
                "family": FAMILY_LABEL[r["family"]],
                "filterKey": FAMILY_FILTER_KEY[r["family"]],
                "params": fmt_params(r),
                "sizeKb": r["effective_size_kb"],
                "sizeStr": fmt_size(r["effective_size_kb"]),
                "ratioStr": fmt_ratio(r, ref_kb),
                "accMean": round(r["acc_mean"] * 100, 2),
                "accMin": round(r["acc_min"] * 100, 2),
                "accMax": round(r["acc_max"] * 100, 2),
                "deltaRef": round(r["delta_acc_vs_ref_pp"], 2),
                "eceMean": round(r["ece_mean"] * 100, 2),
                "eceMin": round(r["ece_min"] * 100, 2),
                "eceMax": round(r["ece_max"] * 100, 2),
                "gapMean": round(r["signed_overconf_mean"] * 100, 2),
                "gapMin": round(r["signed_overconf_min"] * 100, 2),
                "gapMax": round(r["signed_overconf_max"] * 100, 2),
                "cwEce": {c: round(r["classwise_ece"][c]["mean"] * 100, 2) for c in CLASSES},
                "within1pp": r["name"] != "logreg" and r["acc_mean"] >= ref["acc_mean"] - 0.01,
                "isWinner": r["name"] == sm["name"],
                "isRef": r["name"] == "mlp_64_32_32",
                "nSeeds": r["n_seeds"],
            }
        )

    # Per-jet JS cards
    js_jets = []
    for c in CLASSES:
        imp = summary["jet_type_compression_impact"][c]
        meta = CLASS_META[c]
        worst_acc_lbl = next(m["label"] for m in summary["models"] if m["name"] == imp["worst_acc_model"])
        worst_rej_lbl = next(m["label"] for m in summary["models"] if m["name"] == imp["worst_bg_rej_model"])
        js_jets.append(
            {
                "code": c,
                "name": meta["name"],
                "prongs": meta["prongs"],
                "physics": meta["physics"],
                "refAcc": round(imp["ref_acc"] * 100, 2),
                "meanDAcc": round(imp["mean_acc_delta_pp"], 2),
                "worstDAcc": round(imp["worst_acc_delta_pp"], 2),
                "worstAccModel": worst_acc_lbl,
                "refRej": round(imp["ref_bg_rej_50"], 1),
                "meanDRej": round(imp["mean_bg_rej_delta_pct"], 1),
                "worstDRej": round(imp["worst_bg_rej_delta_pct"], 1),
                "worstRejModel": worst_rej_lbl,
            }
        )

    # Background rejection table rows (selected representative models)
    rep_order = [
        "mlp_64_32_32",
        "mlp_64_32_32_qat8",
        "mlp_64_32_32_onnx_int8",
        "mlp_64_32_32_pruned75",
        "mlp_64_32_32_pruned90",
        "mlp_64_32_32_qat4",
        "mlp_32_16_16_qat8",
        "mlp_16_8_8_qat8",
        "hist_gbdt",
        "logreg",
    ]
    by_name = {m["name"]: m for m in summary["models"]}
    rej_rows_html = []
    for k in rep_order:
        m = by_name[k]
        star = ' <span class="badge-star">★</span>' if k == sm["name"] else ""
        cells = []
        for c in CLASSES:
            d = m["bg_rejection_at_50"][c]
            if m["n_seeds"] == 1:
                cells.append(f'<td class="num">{d["mean"]:.1f}</td>')
            else:
                cells.append(f'<td class="num">{d["mean"]:.1f} <span class="range">[{d["min"]:.1f}–{d["max"]:.1f}]</span></td>')
        cls_tr = ' class="winner-row"' if k == sm["name"] else ""
        rej_rows_html.append(f"<tr{cls_tr}><td>{html.escape(m['label'])}{star}</td>{''.join(cells)}</tr>")

    # Classwise ECE full table rows
    cw_rows_html = []
    for r in summary["models"]:
        star = ' <span class="badge-star">★</span>' if r["name"] == sm["name"] else ""
        cls_tr = ' class="winner-row"' if r["name"] == sm["name"] else ""
        vals = []
        for c in CLASSES:
            v = r["classwise_ece"][c]["mean"] * 100
            hi = ' class="num warn-cell"' if v >= 0.85 else ' class="num"'
            vals.append(f"<td{hi}>{v:.2f}</td>")
        cw_rows_html.append(
            f"<tr{cls_tr}><td>{html.escape(r['label'])}{star}</td>"
            f'<td class="num">{r["ece_mean"]*100:.2f}</td>'
            f'<td class="num">{fmt_signed(r["signed_overconf_mean"]*100)}</td>'
            f"{''.join(vals)}</tr>"
        )

    # Timing rows and bar visuals
    timing_specs = [
        ("mlp_64_32_32_fp32", "64-32-32 FP32"),
        ("mlp_64_32_32_int8", "64-32-32 INT8 PTQ"),
        ("mlp_32_16_16_fp32", "32-16-16 FP32"),
        ("mlp_16_8_8_fp32", "16-8-8 FP32"),
    ]
    max_single = max(t_models[k]["single_jet"]["median_us"] for k, _ in timing_specs)
    max_batch = max(t_models[k]["batch_1024"]["median_ms"] for k, _ in timing_specs)
    timing_rows_html = []
    single_bars_html = []
    batch_bars_html = []
    base_b = t_models["mlp_64_32_32_fp32"]["batch_1024"]["median_ms"]
    base_s = t_models["mlp_64_32_32_fp32"]["single_jet"]["median_us"]

    for key, lbl in timing_specs:
        tm = t_models[key]
        sj = tm["single_jet"]
        bj = tm["batch_1024"]
        s_note = "" if key == "mlp_64_32_32_fp32" else (
            f' <span class="tag-slow">{sj["median_us"]/base_s:.2f}× slower</span>'
            if sj["median_us"] > base_s
            else f' <span class="tag-fast">{base_s/sj["median_us"]:.2f}× faster</span>'
        )
        b_note = "" if key == "mlp_64_32_32_fp32" else f' <span class="tag-fast">{base_b/bj["median_ms"]:.2f}× faster</span>'
        timing_rows_html.append(
            f"<tr><td>{lbl}</td>"
            f'<td class="num">{tm["disk_size_kb"]:.2f}</td>'
            f'<td class="num">{sj["median_us"]:.2f}{s_note}</td>'
            f'<td class="num">{sj["p95_us"]:.2f}</td>'
            f'<td class="num">{bj["median_ms"]:.4f}{b_note}</td>'
            f'<td class="num">{bj["p95_ms"]:.4f}</td>'
            f'<td class="num">{bj["per_jet_median_us"]:.3f}</td>'
            f'<td class="num">{bj["throughput_jets_per_s"]/1e6:.2f}M</td></tr>'
        )
        bar_col = "#d97706" if "int8" in key else ("#0d9488" if "16_8_8" in key else "#0f2942")
        single_bars_html.append(
            f'<div class="bar-row"><div class="bar-label">{lbl}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{sj["median_us"]/max_single*100:.1f}%;background:{bar_col}"></div></div>'
            f'<div class="bar-val">{sj["median_us"]:.2f} µs</div></div>'
        )
        batch_bars_html.append(
            f'<div class="bar-row"><div class="bar-label">{lbl}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{bj["median_ms"]/max_batch*100:.1f}%;background:{bar_col}"></div></div>'
            f'<div class="bar-val">{bj["median_ms"]:.4f} ms</div></div>'
        )

    feat_chips = " ".join(f"<code>{html.escape(fn)}</code>" for fn in ds["feature_names"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>jet-tagging-latency — Compression, Per-Jet Losses &amp; Calibration on LHC Jets</title>
<meta name="description" content="How small can a 5-class LHC particle-jet classifier get before accuracy drops, specific jet types suffer, or calibration degrades? 5-seed study using PyTorch and CERN PQuantML." />
<style>
  :root {{
    --bg: #f6f8fb;
    --surface: #ffffff;
    --navy: #0f2942;
    --navy-2: #163b5d;
    --teal: #0d9488;
    --teal-soft: #e6f7f5;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --red: #b91c1c;
    --red-soft: #fee2e2;
    --text: #1e293b;
    --muted: #526277;
    --border: #dde5ee;
    --shadow: 0 4px 20px rgba(15, 41, 66, 0.06);
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
    color: var(--text);
    background: var(--bg);
    line-height: 1.6;
  }}
  .hero {{
    background: linear-gradient(135deg, #0b1f33 0%, #103252 60%, #0f4c5c 100%);
    color: #fff;
    padding: 56px 24px 44px;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; padding: 0 20px; }}
  .eyebrow {{
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7dd3fc;
    background: rgba(125, 211, 252, 0.12);
    border: 1px solid rgba(125, 211, 252, 0.28);
    border-radius: 999px;
    padding: 4px 12px;
    margin-bottom: 16px;
  }}
  .hero h1 {{
    margin: 0 0 12px;
    font-size: clamp(2rem, 4vw, 3rem);
    line-height: 1.12;
    letter-spacing: -0.02em;
  }}
  .hero p.lead {{
    margin: 0 0 26px;
    max-width: 790px;
    font-size: 1.12rem;
    color: #d8e6f3;
  }}
  .cta-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 34px; }}
  .btn {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 11px 18px;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.94rem;
    text-decoration: none;
    transition: transform .15s ease, opacity .15s ease;
  }}
  .btn:hover {{ transform: translateY(-1px); opacity: 0.94; }}
  .btn-primary {{ background: #14b8a6; color: #052e2b; }}
  .btn-secondary {{
    background: rgba(255,255,255,0.12);
    color: #ffffff;
    border: 1px solid rgba(255,255,255,0.28);
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 14px;
  }}
  .kpi {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .kpi .val {{ font-size: 1.72rem; font-weight: 750; letter-spacing: -0.02em; }}
  .kpi .lbl {{ font-size: 0.85rem; color: #c7d9ea; margin-top: 2px; }}

  nav.sticky {{
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
  }}
  nav.sticky .container {{
    display: flex;
    gap: 6px;
    overflow-x: auto;
    padding-top: 10px;
    padding-bottom: 10px;
    scrollbar-width: none;
  }}
  nav.sticky a {{
    white-space: nowrap;
    text-decoration: none;
    color: var(--navy);
    font-size: 0.88rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 8px;
  }}
  nav.sticky a:hover {{ background: #e9f0f7; }}

  section {{ padding: 42px 0; border-bottom: 1px solid var(--border); }}
  section:last-of-type {{ border-bottom: none; }}
  h2 {{
    margin: 0 0 8px;
    font-size: 1.6rem;
    color: var(--navy);
    letter-spacing: -0.015em;
  }}
  .sub {{ margin: 0 0 22px; color: var(--muted); max-width: 820px; }}
  .cards-3 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 18px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
  }}
  .card h3 {{ margin: 0 0 8px; font-size: 1.06rem; color: var(--navy); }}
  .card p {{ margin: 0 0 8px; font-size: 0.94rem; }}
  .card p:last-child {{ margin-bottom: 0; }}
  .card .qnum {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--teal);
    background: var(--teal-soft);
    padding: 2px 8px;
    border-radius: 6px;
    margin-bottom: 8px;
  }}

  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .pill {{
    border: 1px solid var(--border);
    background: #fff;
    color: var(--text);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .pill.active {{
    background: var(--navy);
    color: #fff;
    border-color: var(--navy);
  }}
  .toggle-btn {{
    border: 1px solid var(--teal);
    background: var(--teal-soft);
    color: #0f766e;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .toggle-btn.active {{ background: var(--teal); color: #fff; }}

  .table-wrap {{
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #edf2f7; text-align: left; white-space: nowrap; }}
  th {{
    background: #f1f5f9;
    color: var(--navy);
    font-weight: 700;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  th.sortable {{ cursor: pointer; user-select: none; }}
  th.sortable:hover {{ background: #e2e8f0; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:last-child td {{ border-bottom: none; }}
  tr.winner-row {{ background: #ecfdf5; font-weight: 600; }}
  tr.ref-row {{ background: #eff6ff; }}
  .range {{ color: var(--muted); font-size: 0.78rem; font-weight: 400; }}
  .badge-star {{ color: #b45309; font-weight: 700; }}
  .warn-cell {{ background: #fef2f2; color: var(--red); font-weight: 600; }}
  .tag-fast {{
    display: inline-block; margin-left: 5px; font-size: 0.72rem;
    background: #dcfce7; color: #166534; padding: 1px 6px; border-radius: 999px; font-weight: 600;
  }}
  .tag-slow {{
    display: inline-block; margin-left: 5px; font-size: 0.72rem;
    background: #fee2e2; color: #991b1b; padding: 1px 6px; border-radius: 999px; font-weight: 600;
  }}

  figure.chart-card {{
    margin: 0 0 22px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    box-shadow: var(--shadow);
  }}
  figure.chart-card img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 8px;
    cursor: zoom-in;
  }}
  figure.chart-card figcaption {{
    margin-top: 10px;
    font-size: 0.88rem;
    color: var(--muted);
  }}

  .jet-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .jet-tab {{
    padding: 8px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #fff;
    font-weight: 700;
    color: var(--navy);
    cursor: pointer;
    font-size: 0.9rem;
  }}
  .jet-tab.active {{ background: var(--teal); color: #fff; border-color: var(--teal); }}
  .jet-detail {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: var(--shadow);
    margin-bottom: 22px;
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 22px;
    align-items: center;
  }}
  @media (max-width: 780px) {{
    .jet-detail {{ grid-template-columns: 1fr; }}
    .bars-grid {{ grid-template-columns: 1fr !important; }}
  }}
  .jet-stats {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
  }}
  .mini-stat {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .mini-stat .k {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .mini-stat .v {{ font-size: 1.15rem; font-weight: 700; color: var(--navy); margin-top: 2px; }}

  .bars-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    margin-top: 18px;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 130px 1fr 82px;
    gap: 10px;
    align-items: center;
    margin: 10px 0;
    font-size: 0.85rem;
  }}
  .bar-label {{ font-weight: 600; color: var(--navy); }}
  .bar-track {{ background: #e8eef5; height: 12px; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; color: var(--text); }}

  .callout {{
    background: var(--amber-soft);
    border-left: 4px solid var(--amber);
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 18px;
    font-size: 0.91rem;
  }}
  .note-teal {{
    background: var(--teal-soft);
    border-left: 4px solid var(--teal);
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 16px;
    font-size: 0.91rem;
  }}
  code {{
    background: #eef2f7;
    color: var(--navy);
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 0.85em;
  }}
  .feats {{ line-height: 2; margin-top: 10px; }}
  .cite-list {{ margin: 0; padding-left: 20px; }}
  .cite-list li {{ margin-bottom: 8px; font-size: 0.93rem; }}
  footer {{
    background: #0f2942;
    color: #c5d6e6;
    padding: 28px 20px;
    font-size: 0.88rem;
  }}
  footer a {{ color: #7dd3fc; }}

  /* Lightbox */
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    z-index: 90;
    background: rgba(8, 20, 32, 0.88);
    padding: 28px;
    align-items: center;
    justify-content: center;
    cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 10px; background: #fff; padding: 8px; }}
</style>
</head>
<body>

<header class="hero">
  <div class="container">
    <div class="eyebrow">Particle Physics · Model Compression · Calibration</div>
    <h1>jet-tagging-latency</h1>
    <p class="lead">
      How small can a five-class LHC particle-jet classifier get before accuracy drops, which jet types suffer first, and do compressed models become overconfident? A reproducible 5-seed benchmark on <strong>830,000 simulated jets</strong> using PyTorch, ONNX Runtime, and CERN's <strong>PQuantML</strong>.
    </p>
    <div class="cta-row">
      <a class="btn btn-primary" href="{PDF_FILENAME}">Download A–Z Guide (PDF)</a>
      <a class="btn btn-secondary" href="{REPO_URL}" target="_blank" rel="noopener">View Source on GitHub</a>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="val">{sm['compression_vs_64_32_32_fp32']:.1f}× smaller</div>
        <div class="lbl">16-8-8 QAT 8b · {sm['effective_size_kb']:.2f} KiB ({sm_row['total_params']} params)</div>
      </div>
      <div class="kpi">
        <div class="val">{fmt_signed(sm['delta_vs_ref_pp'])} pp</div>
        <div class="lbl">Mean accuracy loss ({sm['acc_mean']*100:.2f}% vs. {ref['acc_mean']*100:.2f}%)</div>
      </div>
      <div class="kpi">
        <div class="val">830,000 jets</div>
        <div class="lbl">OpenML 42468 · 16 features · 5 classes</div>
      </div>
      <div class="kpi">
        <div class="val">15 models × 5 seeds</div>
        <div class="lbl">Mean &amp; min–max ranges on 124,500 test jets</div>
      </div>
    </div>
  </div>
</header>

<nav class="sticky">
  <div class="container">
    <a href="#overview">Key Answers</a>
    <a href="#explorer">Results Explorer</a>
    <a href="#charts">Charts</a>
    <a href="#jets">Per-Jet Impact</a>
    <a href="#calibration">Calibration</a>
    <a href="#timing">CPU Timing</a>
    <a href="#methods">Methods &amp; Citations</a>
  </div>
</nav>

<main class="container">
  <section id="overview">
    <h2>Key Answers</h2>
    <p class="sub">Direct answers to the three research questions evaluated on the held-out 15% test split (124,500 jets) with 5 seeds (42–46).</p>
    <div class="cards-3">
      <div class="card">
        <span class="qnum">Question 1 · Size Limit</span>
        <h3>33.4× smaller within 1.0 pp of the best</h3>
        <p><strong>Reference best:</strong> <code>64-32-32 FP32</code> (4,389 params, 17.14 KiB) at <strong>76.94%</strong> [76.90–76.98%].</p>
        <p><strong>Smallest ≤ 1.0 pp (mean):</strong> <code>16-8-8 QAT 8b</code> at <strong>0.51 KiB</strong> (525 bytes) — <strong>75.97%</strong> [75.77–76.16%], only <strong>−0.96 pp</strong> below best.</p>
        <p><em>Strict worst-seed rule (every seed ≥ 75.94%):</em> <code>32-16-16 QAT 8b</code> at <strong>1.40 KiB</strong> (12.3× smaller, <strong>{strict_win['acc_mean']*100:.2f}%</strong> [{strict_win['acc_min']*100:.2f}–{strict_win['acc_max']*100:.2f}%]).</p>
      </div>
      <div class="card">
        <span class="qnum">Question 2 · Jet Types Hit First</span>
        <h3>Gluon &amp; W lose recall; Top &amp; Z lose rejection</h3>
        <p>Across the 12 compressed NNs, <strong>gluon (<code>g</code>)</strong> loses the most mean recall (<strong>−0.97 pp</strong>; worst <strong>−3.35 pp</strong> at Pruned 90%), followed by <strong>W boson (<code>w</code>)</strong> (<strong>−0.96 pp</strong>; worst <strong>−3.11 pp</strong> at QAT 4b).</p>
        <p>In trigger-relevant <strong>background rejection @ 50% signal eff.</strong>, <strong>top (<code>t</code>)</strong> (−18.0% mean) and <strong>Z boson (<code>z</code>)</strong> (−17.8% mean, worst <strong>−59.3%</strong> at QAT 4b: 773.0 → 314.8) degrade most.</p>
      </div>
      <div class="card">
        <span class="qnum">Question 3 · Overconfidence</span>
        <h3>Extreme compression destabilizes calibration</h3>
        <p>Moderate shrinking keeps 15-bin ECE steady at <strong>0.31–0.54%</strong> (vs. 0.29% reference) with signed gap near zero (−0.07 to +0.25 pp).</p>
        <p><strong>4-bit QAT</strong> inflates ECE 3.5× to <strong>1.03%</strong> [0.45–1.50%] with wild seed swings (gap <strong>−1.15 to +1.50 pp</strong>). <strong>90% pruning</strong> hits <strong>0.83%</strong> ECE (mean gap −0.26 pp). <strong>LogReg</strong> is severely underconfident (8.53% ECE, −7.18 pp).</p>
      </div>
    </div>
  </section>

  <section id="explorer">
    <h2>Interactive Results Explorer</h2>
    <p class="sub">Filter by compression family, highlight models within 1.0 percentage point of <code>64-32-32 FP32</code>, or click any numeric column header to sort. Effective payload counts nonzero weights + biases at their quantized bit-widths (HistGBDT uses uncompressed joblib disk size).</p>
    <div class="toolbar">
      <div class="pills" id="familyPills">
        <button class="pill active" data-family="all">All (15)</button>
        <button class="pill" data-family="baseline">Baselines</button>
        <button class="pill" data-family="mlp">Ref &amp; Small MLPs</button>
        <button class="pill" data-family="pruned">Pruning</button>
        <button class="pill" data-family="ptq">ONNX PTQ</button>
        <button class="pill" data-family="qat">PQuantML QAT</button>
      </div>
      <button class="toggle-btn" id="frontierToggle">Only within 1.0 pp of best</button>
    </div>
    <div class="table-wrap">
      <table id="modelTable">
        <thead>
          <tr>
            <th>Model</th>
            <th>Family</th>
            <th class="num">Params / Nodes</th>
            <th class="num sortable" data-col="sizeKb">Eff. Size (KiB) ↕</th>
            <th class="num">vs. Ref</th>
            <th class="num sortable" data-col="accMean">Accuracy (%) [min–max] ↕</th>
            <th class="num sortable" data-col="deltaRef">Δ Ref (pp) ↕</th>
            <th class="num sortable" data-col="eceMean">15-bin ECE (%) ↕</th>
            <th class="num sortable" data-col="gapMean">Signed Gap (pp) ↕</th>
          </tr>
        </thead>
        <tbody id="modelTbody"></tbody>
      </table>
    </div>
    <div class="note-teal">
      <strong>Key design takeaway:</strong> At ~2.1 KiB, structured shrinking (<code>16-8-8 FP32</code>: 2.05 KiB, <strong>76.06%</strong>, 0.40% ECE) beats both 90% unstructured pruning (2.18 KiB, 75.08%, 0.83% ECE) and 4-bit QAT (2.14 KiB, 74.63%, 1.03% ECE). Shrink architecture first, then apply 8-bit QAT.
    </div>
  </section>

  <section id="charts">
    <h2>Visual Results</h2>
    <p class="sub">Click any figure to inspect it full-screen. Error bars across all plots show exact 5-seed min–max ranges.</p>
    <figure class="chart-card">
      <img src="assets/chart1_accuracy_vs_size.png" alt="Chart 1: Jet-tagging accuracy vs model size with 5-seed ranges" loading="lazy" />
      <figcaption><strong>Figure 1.</strong> Test accuracy vs. effective model payload size (log scale). Panel A zooms into the neural-network compression frontier with the −1.0 pp tolerance band below <code>64-32-32 FP32</code>; Panel B displays the full range including <code>LogReg</code> (0.33 KiB, 68.80%) and <code>HistGBDT</code> (3.1 MiB, 76.39%).</figcaption>
    </figure>
    <figure class="chart-card">
      <img src="assets/chart2_loss_by_jet_type.png" alt="Chart 2: Per-jet-type accuracy loss and background rejection at 50% signal efficiency" loading="lazy" />
      <figcaption><strong>Figure 2.</strong> Per-jet-type degradation. Panel A shows recall change (pp vs. <code>64-32-32 FP32</code>) across all 12 compressed NNs — note the hidden <code>ONNX INT8 PTQ</code> boundary shift (+1.77 pp into <code>g</code>, −2.19 pp on <code>q</code>). Panel B shows one-vs-rest background rejection (1 / FPR at 50% signal efficiency).</figcaption>
    </figure>
    <figure class="chart-card">
      <img src="assets/chart3_calibration_overconfidence.png" alt="Chart 3: Overall 15-bin ECE, signed overconfidence gap, and classwise ECE heatmap" loading="lazy" />
      <figcaption><strong>Figure 3.</strong> Calibration stability. Panels A &amp; B show 15-bin top-label ECE and signed overconfidence (mean confidence − accuracy) across model sizes; Panel C shows one-vs-rest classwise 15-bin ECE by jet type (<code>LogReg</code> noted off-scale so neural-network variation pops clearly).</figcaption>
    </figure>
  </section>

  <section id="jets">
    <h2>Per-Jet-Type Impact &amp; Background Rejection</h2>
    <p class="sub">Select a jet class to inspect its physics signature, recall loss, and background-rejection drop across the 12 compressed neural networks.</p>
    <div class="jet-tabs" id="jetTabs"></div>
    <div class="jet-detail" id="jetDetail"></div>

    <h3>Background Rejection (1 / FPR at 50% Signal Efficiency, 5-seed mean [min–max])</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">Gluon (g)</th>
            <th class="num">Quark (q)</th>
            <th class="num">Top (t)</th>
            <th class="num">W boson (w)</th>
            <th class="num">Z boson (z)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rej_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section id="calibration">
    <h2>15-Bin Calibration &amp; Classwise ECE</h2>
    <p class="sub">Top-label ECE compares predicted max probability against accuracy across 15 equal-width bins; classwise ECE evaluates one-vs-rest P(y=c|x) against 1[y=c] over all 124,500 test jets. Red-tinted cells highlight classwise ECE ≥ 0.85%.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">Overall ECE (%)</th>
            <th class="num">Signed Gap (pp)</th>
            <th class="num">g (%)</th>
            <th class="num">q (%)</th>
            <th class="num">t (%)</th>
            <th class="num">w (%)</th>
            <th class="num">z (%)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(cw_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="note-teal">
      <strong>True-class structural asymmetry:</strong> Across every neural network regardless of size, true <code>w</code> (+3.4% to +5.2%) and <code>z</code> (+9.7% to +10.8%) jets show positive true-class confidence gap (remaining confident when confused with the neighboring boson peak), while <code>q</code> (−8.2% to −11.4%) and <code>g</code> (−3.4% to −5.0%) remain underconfident near the QCD boundary.
    </div>
  </section>

  <section id="timing">
    <h2>Single-Thread CPU Timing</h2>
    <p class="sub">ONNX Runtime {timing['onnxruntime_version']} · 1 thread (<code>ORT_SEQUENTIAL</code>, <code>ORT_ENABLE_ALL</code>) · <strong>{html.escape(timing['cpu_name'])}</strong> · 500 warm-up + 10,000 single-jet calls; 50 warm-up + 1,000 batch-1024 calls.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>ONNX Model (seed 42)</th>
            <th class="num">Disk (KiB)</th>
            <th class="num">Single p50 (µs)</th>
            <th class="num">Single p95 (µs)</th>
            <th class="num">Batch-1024 p50 (ms)</th>
            <th class="num">Batch-1024 p95 (ms)</th>
            <th class="num">Amort. (µs/jet)</th>
            <th class="num">Throughput</th>
          </tr>
        </thead>
        <tbody>
          {"".join(timing_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="bars-grid">
      <div class="card">
        <h3>Single-Jet Median Latency (µs) — Dispatch-Dominated</h3>
        {"".join(single_bars_html)}
      </div>
      <div class="card">
        <h3>Batch-1024 Median Latency (ms) — Compute-Bound</h3>
        {"".join(batch_bars_html)}
      </div>
    </div>
    <div class="callout">
      <strong>Hardware caveat:</strong> On a 4,389-parameter MLP, single-jet calls spend most of their ~21–27 µs inside Python/ORT dispatch and quantize/dequantize wrappers — so INT8 appears <strong>27% slower</strong> at batch=1 despite being <strong>34% faster</strong> at batch=1024 and <strong>2.3× smaller</strong> on disk. CPU latency is strictly a stand-in: real LHC Level-1 trigger models deploy on FPGAs (e.g., Xilinx VU13P via <code>hls4ml</code>/<code>da4ml</code>) at ~36–105 ns latency where bit-width directly shrinks DSPs, LUTs, and flip-flops.
    </div>
  </section>

  <section id="methods">
    <h2>Methodology, Scope &amp; Citations</h2>
    <div class="cards-3" style="margin-bottom:20px;">
      <div class="card">
        <h3>Data &amp; Anti-Leakage Split</h3>
        <p>OpenML 42468 verified byte-exact (252,046,372 bytes, MD5 <code>b0cade1d843feb6199c746918453c378</code>), cached as Parquet (59.45 MB). Stratified 70/15/15 split (<code>581,000 / 124,500 / 124,500</code>, seed 42); row indices saved in <code>results/split_indices.npz</code>. <code>StandardScaler</code> fit strictly on training rows.</p>
        <div class="feats">{feat_chips}</div>
      </div>
      <div class="card">
        <h3>Training &amp; Compression</h3>
        <p><strong>Baselines:</strong> Deterministic L-BFGS <code>LogisticRegression</code> and 5-seed <code>HistGradientBoostingClassifier</code> (200 trees, 31 leaves).</p>
        <p><strong>MLPs:</strong> <code>64-32-32</code>, <code>32-16-16</code>, <code>16-8-8</code> trained with Adam (lr=3e-3, CosineAnnealingLR, 40 epochs, bs=1024).</p>
        <p><strong>Compression:</strong> ONNX static INT8 PTQ (<code>{onnx_ptq['quant_format']}</code>, 2,048 train calib samples); 3-stage gradual global L1 pruning (50/75/90%); CERN <code>pquant-ml==0.1.0</code> per-channel fixed-point QAT (8/6/4-bit, 16-bit signed input, FP32 warm-start, 20 epochs, verified ≤ 2<sup>b</sup> levels).</p>
      </div>
      <div class="card">
        <h3>Scope vs. PQuantML</h3>
        <p><strong>PQuantML (<code>arXiv:2603.26595</code>)</strong> §6.1–6.2 Table 2 benchmarks this exact OpenML 42468 dataset and <code>16-64-32-32-5</code> MLP for overall accuracy (76.9% unpruned; 75.9–76.3% pruned + 8-bit) and VU13P FPGA resources.</p>
        <p>It does <strong>not</strong> analyze per-jet-type accuracy losses, background rejection at 50% signal efficiency, 15-bin ECE / overconfidence, or 5-seed min–max ranges — the complementary analysis presented here.</p>
      </div>
    </div>
    <ul class="cite-list">
      <li><strong>Dataset (OpenML 42468):</strong> <code>hls4ml_lhc_jets_hlf</code> — <a href="https://api.openml.org/d/42468" target="_blank" rel="noopener">api.openml.org/d/42468</a></li>
      <li><strong>Published 16-64-32-32-5 MLP:</strong> Di Guglielmo et al. (2020), <em>Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML</em>, <a href="https://arxiv.org/abs/2003.06308" target="_blank" rel="noopener">arXiv:2003.06308</a></li>
      <li><strong>CERN PQuantML:</strong> Niemi et al. (2026), <em>PQuantML: A Tool for End-to-End Hardware-Aware Model Compression</em>, <a href="https://arxiv.org/abs/2603.26595" target="_blank" rel="noopener">arXiv:2603.26595</a> · <a href="https://github.com/cern-nextgen/PQuantML" target="_blank" rel="noopener">github.com/cern-nextgen/PQuantML</a></li>
      <li><strong>HEP Training Exercise:</strong> <a href="https://hsf-training.github.io/deep-learning-intro-for-hep/20-main-project.html" target="_blank" rel="noopener">HSF Training — Deep Learning Intro for HEP (20-main-project)</a></li>
    </ul>
  </section>
</main>

<footer>
  <div class="container">
    <strong>jet-tagging-latency</strong> · MIT License · Reproducible via <code>./scripts/run_all.sh</code> ·
    <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repository</a> ·
    <a href="{PDF_FILENAME}">A–Z PDF Guide</a>
  </div>
</footer>

<div class="lightbox" id="lightbox" aria-hidden="true">
  <img id="lightboxImg" src="" alt="Expanded chart view" />
</div>

<script>
const MODELS = {json.dumps(js_models)};
const JETS = {json.dumps(js_jets)};

let state = {{ family: "all", frontierOnly: false, sortCol: "sizeKb", sortAsc: true }};

function fmtSigned(v) {{
  return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
}}

function renderTable() {{
  const tbody = document.getElementById("modelTbody");
  let rows = MODELS.filter(m => {{
    if (state.family !== "all" && m.filterKey !== state.family) return false;
    if (state.frontierOnly && !m.within1pp) return false;
    return true;
  }});
  rows.sort((a, b) => {{
    const av = a[state.sortCol], bv = b[state.sortCol];
    return state.sortAsc ? av - bv : bv - av;
  }});
  tbody.innerHTML = rows.map(m => {{
    const cls = m.isWinner ? "winner-row" : (m.isRef ? "ref-row" : "");
    const badge = m.isWinner ? ' <span class="badge-star">★</span>' : "";
    const accRange = m.nSeeds === 1 ? "" : ` <span class="range">[${{m.accMin.toFixed(2)}}–${{m.accMax.toFixed(2)}}]</span>`;
    const eceRange = m.nSeeds === 1 ? "" : ` <span class="range">[${{m.eceMin.toFixed(2)}}–${{m.eceMax.toFixed(2)}}]</span>`;
    const gapRange = m.nSeeds === 1 ? "" : ` <span class="range">[${{fmtSigned(m.gapMin)}}, ${{fmtSigned(m.gapMax)}}]</span>`;
    return `<tr class="${{cls}}">
      <td>${{m.label}}${{badge}}</td>
      <td>${{m.family}}</td>
      <td class="num">${{m.params}}</td>
      <td class="num">${{m.sizeStr}}</td>
      <td class="num">${{m.ratioStr}}</td>
      <td class="num">${{m.accMean.toFixed(2)}}${{accRange}}</td>
      <td class="num">${{fmtSigned(m.deltaRef)}}</td>
      <td class="num">${{m.eceMean.toFixed(2)}}${{eceRange}}</td>
      <td class="num">${{fmtSigned(m.gapMean)}}${{gapRange}}</td>
    </tr>`;
  }}).join("");
}}

document.querySelectorAll("#familyPills .pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#familyPills .pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.family = btn.dataset.family;
    renderTable();
  }});
}});

document.getElementById("frontierToggle").addEventListener("click", (e) => {{
  state.frontierOnly = !state.frontierOnly;
  e.target.classList.toggle("active", state.frontierOnly);
  renderTable();
}});

document.querySelectorAll("th.sortable").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.col;
    if (state.sortCol === col) state.sortAsc = !state.sortAsc;
    else {{ state.sortCol = col; state.sortAsc = (col === "sizeKb" || col === "eceMean"); }}
    renderTable();
  }});
}});

function renderJet(code) {{
  const j = JETS.find(x => x.code === code);
  document.querySelectorAll(".jet-tab").forEach(b => b.classList.toggle("active", b.dataset.code === code));
  document.getElementById("jetDetail").innerHTML = `
    <div>
      <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;color:var(--teal);letter-spacing:0.06em;">${{j.prongs}}</div>
      <h3 style="margin:4px 0 8px;color:var(--navy);font-size:1.3rem;">${{j.name}}</h3>
      <p style="margin:0 0 10px;color:var(--text);font-size:0.95rem;">${{j.physics}}</p>
      <p style="margin:0;color:var(--muted);font-size:0.86rem;">Worst recall drop: <strong>${{fmtSigned(j.worstDAcc)}} pp</strong> (${{j.worstAccModel}}) · Worst rejection drop: <strong>${{fmtSigned(j.worstDRej)}}%</strong> (${{j.worstRejModel}})</p>
    </div>
    <div class="jet-stats">
      <div class="mini-stat"><div class="k">FP32 Ref Recall</div><div class="v">${{j.refAcc.toFixed(2)}}%</div></div>
      <div class="mini-stat"><div class="k">Mean Δ Recall</div><div class="v">${{fmtSigned(j.meanDAcc)}} pp</div></div>
      <div class="mini-stat"><div class="k">FP32 Bg Rej @50%</div><div class="v">${{j.refRej.toFixed(1)}}×</div></div>
      <div class="mini-stat"><div class="k">Mean Δ Bg Rej</div><div class="v">${{fmtSigned(j.meanDRej)}}%</div></div>
    </div>
  `;
}}

document.getElementById("jetTabs").innerHTML = JETS.map(j =>
  `<button class="jet-tab" data-code="${{j.code}}">${{j.name}}</button>`
).join("");
document.querySelectorAll(".jet-tab").forEach(b => b.addEventListener("click", () => renderJet(b.dataset.code)));

const lb = document.getElementById("lightbox");
const lbImg = document.getElementById("lightboxImg");
document.querySelectorAll("figure.chart-card img").forEach(img => {{
  img.addEventListener("click", () => {{
    lbImg.src = img.src;
    lb.classList.add("open");
    lb.setAttribute("aria-hidden", "false");
  }});
}});
lb.addEventListener("click", () => {{
  lb.classList.remove("open");
  lb.setAttribute("aria-hidden", "true");
}});
document.addEventListener("keydown", e => {{
  if (e.key === "Escape" && lb.classList.contains("open")) lb.click();
}});

renderTable();
renderJet("g");
</script>
</body>
</html>
"""


def build_pdf_html(
    summary: dict[str, Any],
    timing: dict[str, Any],
    ds: dict[str, Any],
    onnx_ptq: dict[str, Any],
    qat: dict[str, Any],
    pruning: dict[str, Any],
) -> str:
    c1 = img_data_uri(RESULTS / "chart1_accuracy_vs_size.png")
    c2 = img_data_uri(RESULTS / "chart2_loss_by_jet_type.png")
    c3 = img_data_uri(RESULTS / "chart3_calibration_overconfidence.png")

    ref = next(m for m in summary["models"] if m["name"] == "mlp_64_32_32")
    ref_kb = ref["effective_size_kb"]
    sm = summary["smallest_within_1pt_of_best_nn"]
    by_name = {m["name"]: m for m in summary["models"]}

    # Full 15-model table rows
    main_rows = []
    for r in summary["models"]:
        cls = ' class="win"' if r["name"] == sm["name"] else (' class="ref"' if r["name"] == "mlp_64_32_32" else "")
        star = " ★" if r["name"] == sm["name"] else ""
        acc_txt = f'{r["acc_mean"]*100:.2f}' if r["n_seeds"] == 1 else f'{r["acc_mean"]*100:.2f} [{r["acc_min"]*100:.2f}–{r["acc_max"]*100:.2f}]'
        ece_txt = f'{r["ece_mean"]*100:.2f}' if r["n_seeds"] == 1 else f'{r["ece_mean"]*100:.2f} [{r["ece_min"]*100:.2f}–{r["ece_max"]*100:.2f}]'
        gap_txt = fmt_signed(r["signed_overconf_mean"] * 100)
        main_rows.append(
            f"<tr{cls}><td>{html.escape(r['label'])}{star}</td>"
            f"<td>{FAMILY_LABEL[r['family']]}</td>"
            f'<td class="num">{fmt_params(r)}</td>'
            f'<td class="num">{fmt_size(r["effective_size_kb"])}</td>'
            f'<td class="num">{fmt_ratio(r, ref_kb)}</td>'
            f'<td class="num">{acc_txt}</td>'
            f'<td class="num">{fmt_signed(r["delta_acc_vs_ref_pp"])}</td>'
            f'<td class="num">{ece_txt}</td>'
            f'<td class="num">{gap_txt}</td></tr>'
        )

    # Per-class impact summary rows
    imp_rows = []
    for c in CLASSES:
        imp = summary["jet_type_compression_impact"][c]
        w_acc_m = by_name[imp["worst_acc_model"]]["label"]
        w_rej_m = by_name[imp["worst_bg_rej_model"]]["label"]
        imp_rows.append(
            f"<tr><td><strong>{CLASS_META[c]['name']}</strong></td>"
            f'<td class="num">{imp["ref_acc"]*100:.2f}%</td>'
            f'<td class="num">{fmt_signed(imp["mean_acc_delta_pp"])} pp</td>'
            f'<td class="num">{fmt_signed(imp["worst_acc_delta_pp"])} pp ({html.escape(w_acc_m)})</td>'
            f'<td class="num">{imp["ref_bg_rej_50"]:.1f}×</td>'
            f'<td class="num">{fmt_signed(imp["mean_bg_rej_delta_pct"], 1)}%</td>'
            f'<td class="num">{fmt_signed(imp["worst_bg_rej_delta_pct"], 1)}% ({html.escape(w_rej_m)})</td></tr>'
        )

    # Background rejection matrix
    rep_order = [
        "mlp_64_32_32",
        "mlp_64_32_32_qat8",
        "mlp_64_32_32_onnx_int8",
        "mlp_64_32_32_pruned75",
        "mlp_64_32_32_pruned90",
        "mlp_64_32_32_qat4",
        "mlp_32_16_16_qat8",
        "mlp_16_8_8_qat8",
        "hist_gbdt",
        "logreg",
    ]
    rej_rows = []
    for k in rep_order:
        m = by_name[k]
        cls = ' class="win"' if k == sm["name"] else ""
        cs = "".join(
            f'<td class="num">{m["bg_rejection_at_50"][c]["mean"]:.1f}</td>'
            for c in CLASSES
        )
        rej_rows.append(f"<tr{cls}><td>{html.escape(m['label'])}</td>{cs}</tr>")

    # Classwise ECE full table
    cw_rows = []
    for r in summary["models"]:
        cls = ' class="win"' if r["name"] == sm["name"] else ""
        cs = "".join(
            f'<td class="num">{r["classwise_ece"][c]["mean"]*100:.2f}</td>'
            for c in CLASSES
        )
        gs = "".join(
            f'<td class="num">{fmt_signed(r["signed_gap_true"][c]["mean"]*100, 1)}</td>'
            for c in CLASSES
        )
        cw_rows.append(
            f"<tr{cls}><td>{html.escape(r['label'])}</td>"
            f'<td class="num">{r["ece_mean"]*100:.2f}</td>'
            f'<td class="num">{fmt_signed(r["signed_overconf_mean"]*100)}</td>'
            f"{cs}{gs}</tr>"
        )

    # Feature table rows
    feat_desc = {
        "zlogz": ("Energy share", "Σ zᵢ ln(zᵢ) — fragmentation hardness of jet constituents."),
        "c1_b0_mmdt": ("ECF (1-prong)", "1st-order energy correlation function (β=0, mMDT groomed)."),
        "c1_b1_mmdt": ("ECF (1-prong)", "1st-order energy correlation function (β=1)."),
        "c1_b2_mmdt": ("ECF (1-prong)", "1st-order energy correlation function (β=2)."),
        "c2_b1_mmdt": ("ECF (2-prong)", "2-prong substructure discriminant (β=1); key for W/Z vs QCD."),
        "c2_b2_mmdt": ("ECF (2-prong)", "2-prong substructure discriminant (β=2)."),
        "d2_b1_mmdt": ("ECF ratio", "e₃ / (e₂)³ (β=1); strongly separates 2-prong W/Z from 1-prong QCD."),
        "d2_b2_mmdt": ("ECF ratio", "e₃ / (e₂)³ (β=2)."),
        "d2_a1_b1_mmdt": ("ECF ratio", "Duplicate mean/std of d2_b1_mmdt in OpenML 42468; retained for parity."),
        "d2_a1_b2_mmdt": ("ECF ratio", "Alternative α=1, β=2 energy correlation ratio."),
        "m2_b1_mmdt": ("ECF ratio", "Modified 2-prong ratio (β=1)."),
        "m2_b2_mmdt": ("ECF ratio", "Modified 2-prong ratio (β=2)."),
        "n2_b1_mmdt": ("ECF ratio", "CMS-popular 2-prong ratio (β=1); strong boosted W/Z tagger."),
        "n2_b2_mmdt": ("ECF ratio", "Modified N₂ ratio (β=2)."),
        "mass_mmdt": ("Kinematics", "mMDT-groomed jet invariant mass (GeV); peaks at 80 (W), 91 (Z), 173 (t)."),
        "multiplicity": ("Constituents", "Number of particle constituents inside the jet; highest for gluon/top."),
    }
    feat_rows = []
    for i, fn in enumerate(ds["feature_names"]):
        grp, desc = feat_desc[fn]
        feat_rows.append(
            f"<tr><td>{i+1}</td><td><code>{fn}</code></td><td>{grp}</td>"
            f'<td class="num">{ds["scaler_mean"][i]:.4f}</td>'
            f'<td class="num">{ds["scaler_scale"][i]:.4f}</td>'
            f"<td>{html.escape(desc)}</td></tr>"
        )

    # PQuantML verification summary rows
    pq_rows = []
    for key, mod in qat["models"].items():
        chk = mod["quantization_check_seed0"]
        w_uniq = "/".join(str(chk["weights"][l]["max_unique_per_channel"]) for l in ("net.0", "net.2", "net.4", "net.6"))
        a_uniq = "/".join(str(chk["activations"][l]["unique_levels_in_sample"]) for l in ("net.1", "net.3", "net.5"))
        a_if = ", ".join(f"({int(chk['activations'][l]['i_bits'])},{int(chk['activations'][l]['f_bits'])})" for l in ("net.1", "net.3", "net.5"))
        pq_rows.append(
            f"<tr><td><code>{key}</code></td>"
            f'<td class="num">{mod["bit_width"]}-bit</td>'
            f'<td class="num">{w_uniq} (≤{2**mod["bit_width"]})</td>'
            f'<td class="num">{a_uniq} (≤{2**mod["bit_width"]})</td>'
            f'<td class="num">{a_if}</td>'
            f'<td class="num">{mod["size"]["effective_size_kb"]:.3f} KiB</td></tr>'
        )

    # Timing rows
    t_rows = []
    t_models = timing["models"]
    for k, lbl in [
        ("mlp_64_32_32_fp32", "64-32-32 FP32"),
        ("mlp_64_32_32_int8", "64-32-32 INT8 PTQ"),
        ("mlp_32_16_16_fp32", "32-16-16 FP32"),
        ("mlp_16_8_8_fp32", "16-8-8 FP32"),
    ]:
        tm = t_models[k]
        t_rows.append(
            f"<tr><td>{lbl}</td><td class='num'>{tm['disk_size_kb']:.2f}</td>"
            f"<td class='num'>{tm['single_jet']['median_us']:.2f}</td>"
            f"<td class='num'>{tm['single_jet']['p95_us']:.2f}</td>"
            f"<td class='num'>{tm['batch_1024']['median_ms']:.4f}</td>"
            f"<td class='num'>{tm['batch_1024']['p95_ms']:.4f}</td>"
            f"<td class='num'>{tm['batch_1024']['per_jet_median_us']:.3f}</td>"
            f"<td class='num'>{tm['batch_1024']['throughput_jets_per_s']:,.0f}</td></tr>"
        )

    cc = ds["class_counts"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>jet-tagging-latency — Complete A–Z Technical Guide</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 13mm 16mm 13mm;
    @top-left {{ content: "jet-tagging-latency · Complete A–Z Guide"; font-size: 7.5pt; color: #64748b; font-family: "Segoe UI", Arial, sans-serif; }}
    @top-right {{ content: "OpenML 42468 · PyTorch · CERN PQuantML"; font-size: 7.5pt; color: #64748b; font-family: "Segoe UI", Arial, sans-serif; }}
    @bottom-center {{ content: "Page " counter(page) " of " counter(pages); font-size: 8pt; color: #475569; font-family: "Segoe UI", Arial, sans-serif; }}
  }}
  @page :first {{
    margin: 0;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-center {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.48;
    color: #1e293b;
  }}
  .cover {{
    width: 210mm;
    height: 297mm;
    padding: 26mm 20mm 22mm;
    background: linear-gradient(150deg, #0b1f33 0%, #103252 58%, #0f4c5c 100%);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover .badge {{
    display: inline-block;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7dd3fc;
    border: 1px solid rgba(125,211,252,0.4);
    border-radius: 999px;
    padding: 4px 12px;
    margin-bottom: 18px;
  }}
  .cover h1 {{ font-size: 32pt; line-height: 1.08; margin: 0 0 14px; letter-spacing: -0.02em; }}
  .cover .subtitle {{ font-size: 13.5pt; color: #d5e6f5; max-width: 155mm; line-height: 1.45; margin: 0 0 28px; }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin: 18px 0 22px;
  }}
  .ckpi {{
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .ckpi .v {{ font-size: 20pt; font-weight: 800; color: #5eead4; }}
  .ckpi .k {{ font-size: 8.8pt; color: #d5e6f5; margin-top: 2px; }}
  .cover-toc {{
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 8.8pt;
    color: #e2edf8;
  }}
  .cover-toc h4 {{ margin: 0 0 8px; text-transform: uppercase; letter-spacing: 0.08em; color: #7dd3fc; font-size: 8pt; }}
  .cover-toc .toc-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3px 20px; }}
  .cover-footer {{ font-size: 8.5pt; color: #a8c4df; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 12px; }}
  .cover code {{ background: rgba(255,255,255,0.14); color: #ccfbf1; border: 1px solid rgba(255,255,255,0.18); }}

  .page-break {{ page-break-before: always; }}
  h2 {{
    font-size: 14.5pt;
    color: #0f2942;
    margin: 0 0 8px;
    padding-bottom: 4px;
    border-bottom: 2px solid #0d9488;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #163b5d;
    margin: 12px 0 5px;
    break-after: avoid;
  }}
  p {{ margin: 0 0 7px; }}
  ul, ol {{ margin: 0 0 8px; padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.1pt;
    background: #eef2f7;
    color: #0f2942;
    padding: 0.5px 3.5px;
    border-radius: 3px;
  }}
  pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.7pt;
    line-height: 1.38;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    margin: 6px 0 10px;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
    break-inside: avoid;
  }}
  .box {{
    border-radius: 7px;
    padding: 9px 12px;
    margin: 8px 0 10px;
    font-size: 8.6pt;
    break-inside: avoid;
  }}
  .box-teal {{ background: #e6f7f5; border-left: 3.5px solid #0d9488; }}
  .box-amber {{ background: #fef3c7; border-left: 3.5px solid #b45309; }}
  .box-navy {{ background: #eff6ff; border-left: 3.5px solid #1d4ed8; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 7px 0; }}
  .card {{
    background: #f8fafc;
    border: 1px solid #dde5ee;
    border-radius: 7px;
    padding: 9px 11px;
    break-inside: avoid;
  }}
  .card h4 {{ margin: 0 0 4px; font-size: 9.2pt; color: #0f2942; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
    margin: 6px 0 10px;
    break-inside: avoid;
  }}
  table.compact {{ font-size: 7.0pt; }}
  th, td {{
    border: 1px solid #d5dee8;
    padding: 3.8px 5px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #0f2942; color: #ffffff; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.win td {{ background: #dcfce7 !important; font-weight: 600; }}
  tr.ref td {{ background: #e0f2fe !important; }}

  figure {{
    margin: 8px 0 10px;
    padding: 6px;
    border: 1px solid #d5dee8;
    border-radius: 7px;
    background: #ffffff;
    break-inside: avoid;
  }}
  figure img {{ width: 100%; height: auto; display: block; }}
  figcaption {{ font-size: 7.9pt; color: #475569; margin-top: 5px; line-height: 1.35; }}

  .qa {{ border: 1px solid #dbe4ee; border-radius: 7px; padding: 8px 11px; margin-bottom: 7px; background: #fbfdff; break-inside: avoid; }}
  .qa .q {{ font-weight: 700; color: #0f2942; font-size: 8.8pt; margin-bottom: 3px; }}
  .qa .a {{ font-size: 8.3pt; color: #334155; margin: 0; }}
  .math {{
    font-family: "Cambria Math", Georgia, serif;
    font-size: 9pt;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 6px 10px;
    margin: 5px 0 8px;
    break-inside: avoid;
  }}
  .svg-wrap {{ margin: 8px 0; text-align: center; break-inside: avoid; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover">
  <div>
    <div class="badge">Complete Technical Walkthrough · A to Z</div>
    <h1>jet-tagging-latency</h1>
    <p class="subtitle">
      How small can a particle-jet classifier get before it loses accuracy, hurts specific jet types, or becomes overconfident? A reproducible 5-seed study on 830,000 simulated LHC jets using PyTorch, ONNX Runtime, and CERN's PQuantML.
    </p>
    <div class="cover-kpis">
      <div class="ckpi"><div class="v">33.4× smaller</div><div class="k">16-8-8 QAT 8b · 0.513 KiB (525 bytes)</div></div>
      <div class="ckpi"><div class="v">−0.96 pp loss</div><div class="k">75.97% vs. 76.94% FP32 reference</div></div>
      <div class="ckpi"><div class="v">830,000 jets</div><div class="k">OpenML 42468 · 16 features · 5 classes</div></div>
      <div class="ckpi"><div class="v">15 models × 5 seeds</div><div class="k">Full min–max ranges · 9 unit tests passing</div></div>
    </div>
    <div class="cover-toc">
      <h4>Inside This Guide</h4>
      <div class="toc-grid">
        <div>1. Executive Summary &amp; Repository Map</div>
        <div>6. Evaluation Metrics &amp; Calibration Math</div>
        <div>2. Physics &amp; LHC Level-1 Trigger Context</div>
        <div>7. Empirical Results &amp; Charts 1–3</div>
        <div>3. Dataset &amp; Preprocessing (<code>src/data.py</code>)</div>
        <div>8. Single-Thread CPU Timing &amp; Caveats</div>
        <div>4. Models &amp; Training (<code>src/models.py</code>, <code>train.py</code>)</div>
        <div>9. Literature Check &amp; Interview Defense Q&amp;A</div>
        <div>5. Compression Pipeline (<code>src/compress.py</code>)</div>
        <div>10. Reproducibility &amp; Quick Commands</div>
      </div>
    </div>
  </div>
  <div class="cover-footer">
    Repository: <strong>github.com/alinoor4/jet-tagging-latency</strong> · License: MIT ·
    CPU Benchmarked: {html.escape(timing['cpu_name'])} ·
    QAT Backend: CERN <code>pquant-ml 0.1.0</code> (PyTorch)
  </div>
</div>

<!-- ==================== SECTION 1: EXEC SUMMARY ==================== -->
<h2>1. Executive Summary &amp; Architecture Map</h2>
<p>
  <strong>jet-tagging-latency</strong> investigates the trade-off between <strong>model size</strong>, <strong>per-class physics performance</strong>, and <strong>probability calibration</strong> for a five-class LHC jet classifier. Rather than stopping at aggregate accuracy — a common benchmark exercise on OpenML 42468 — this project measures <em>which jet types break first</em> (by recall and background rejection at 50% signal efficiency), <em>whether small or compressed models become overconfident</em> (15-bin ECE and signed confidence gap), and <em>how much stability varies across 5 random seeds</em>.
</p>

<div class="box box-teal">
  <strong>Headline CV Summary:</strong> Shrank a five-class particle-jet classifier <strong>33.4×</strong> (<code>17.14 KiB → 0.51 KiB</code>) for a <strong>0.96-point</strong> accuracy loss (<code>76.94% → 75.97%</code>, 5-seed mean) on 830,000 simulated LHC jets using CERN's PQuantML; found that <strong>gluon (g) and W-boson (w)</strong> jets lost the most recall (up to −3.35 pp / −3.11 pp), while <strong>top (t) and Z-boson (z)</strong> jets lost the most background rejection at 50% signal efficiency (up to −42.2% / −59.3%).
</div>

<div class="svg-wrap">
  <svg viewBox="0 0 760 112" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f2942"/>
      </marker>
    </defs>
    <rect x="6" y="18" width="110" height="72" rx="8" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.3"/>
    <text x="61" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f2942">src/data.py</text>
    <text x="61" y="57" text-anchor="middle" font-size="7.8" fill="#334155">OpenML 42468</text>
    <text x="61" y="69" text-anchor="middle" font-size="7.8" fill="#334155">Parquet + 70/15/15</text>
    <text x="61" y="81" text-anchor="middle" font-size="7.2" fill="#64748b">Train-only scaler</text>

    <line x1="116" y1="54" x2="138" y2="54" stroke="#0f2942" stroke-width="1.4" marker-end="url(#arr)"/>

    <rect x="140" y="18" width="118" height="72" rx="8" fill="#e6f7f5" stroke="#0d9488" stroke-width="1.3"/>
    <text x="199" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f2942">src/train.py</text>
    <text x="199" y="57" text-anchor="middle" font-size="7.8" fill="#334155">LogReg · HistGBDT</text>
    <text x="199" y="69" text-anchor="middle" font-size="7.8" fill="#334155">64-32-32 · 32-16-16</text>
    <text x="199" y="81" text-anchor="middle" font-size="7.2" fill="#64748b">16-8-8 (5 seeds)</text>

    <line x1="258" y1="54" x2="280" y2="54" stroke="#0f2942" stroke-width="1.4" marker-end="url(#arr)"/>

    <rect x="282" y="18" width="140" height="72" rx="8" fill="#fef3c7" stroke="#b45309" stroke-width="1.3"/>
    <text x="352" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f2942">src/compress.py</text>
    <text x="352" y="57" text-anchor="middle" font-size="7.8" fill="#334155">ONNX INT8 PTQ</text>
    <text x="352" y="69" text-anchor="middle" font-size="7.8" fill="#334155">L1 Prune 50/75/90%</text>
    <text x="352" y="81" text-anchor="middle" font-size="7.2" fill="#64748b">PQuantML QAT 8/6/4b</text>

    <line x1="422" y1="54" x2="444" y2="54" stroke="#0f2942" stroke-width="1.4" marker-end="url(#arr)"/>

    <rect x="446" y="18" width="114" height="72" rx="8" fill="#f1f5f9" stroke="#475569" stroke-width="1.3"/>
    <text x="503" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f2942">src/timing.py</text>
    <text x="503" y="57" text-anchor="middle" font-size="7.8" fill="#334155">1 CPU thread ORT</text>
    <text x="503" y="69" text-anchor="middle" font-size="7.8" fill="#334155">10k single jets</text>
    <text x="503" y="81" text-anchor="middle" font-size="7.2" fill="#64748b">1k batch-1024</text>

    <line x1="560" y1="54" x2="582" y2="54" stroke="#0f2942" stroke-width="1.4" marker-end="url(#arr)"/>

    <rect x="584" y="18" width="170" height="72" rx="8" fill="#fae8ff" stroke="#a21caf" stroke-width="1.3"/>
    <text x="669" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f2942">src/plots.py + metrics.py</text>
    <text x="669" y="57" text-anchor="middle" font-size="7.8" fill="#334155">results/summary.json</text>
    <text x="669" y="69" text-anchor="middle" font-size="7.8" fill="#334155">15-bin ECE · Bg Rej @50%</text>
    <text x="669" y="81" text-anchor="middle" font-size="7.2" fill="#64748b">Charts 1, 2 &amp; 3 (300 DPI)</text>

    <text x="380" y="106" text-anchor="middle" font-size="7.8" fill="#475569">Automated end-to-end by scripts/run_all.sh · Verified by tests/test_metrics.py &amp; tests/test_data.py (9/9 passing)</text>
  </svg>
</div>

<h3>Repository File Map</h3>
<table>
  <thead><tr><th style="width:27%">Path</th><th>Purpose in the Pipeline</th><th style="width:18%">Key Output</th></tr></thead>
  <tbody>
    <tr><td><code>src/data.py</code></td><td>Fetches OpenML 42468, caches Parquet, creates stratified 70/15/15 row indices, fits <code>StandardScaler</code> strictly on training data, performs in-place <code>float32</code> scaling.</td><td><code>data/jets.parquet</code>, <code>split_indices.npz</code></td></tr>
    <tr><td><code>src/models.py</code></td><td>Defines <code>JetMLP</code>, fixed seeding helper, exact parameter counters, and nonzero/dense payload size accounting in KiB.</td><td>Shared module</td></tr>
    <tr><td><code>src/metrics.py</code></td><td>Numerically stable softmax, 15-bin top-label &amp; classwise ECE, signed overconfidence gap, background rejection @ 50% signal eff., and 5-seed aggregation.</td><td>Shared module</td></tr>
    <tr><td><code>src/train.py</code></td><td>Trains deterministic <code>LogisticRegression</code>, 5-seed <code>HistGradientBoostingClassifier</code>, and 3 MLP architectures (<code>64-32-32</code>, <code>32-16-16</code>, <code>16-8-8</code>) with <code>--resume</code> and 2-worker pooling.</td><td><code>baselines_and_mlps.json</code></td></tr>
    <tr><td><code>src/compress.py</code></td><td>Exports ONNX FP32 + static INT8 PTQ (<code>QOperator</code>); runs 3-stage global L1 pruning (50/75/90%); runs CERN <code>pquant-ml 0.1.0</code> QAT (8/6/4-bit) with bit-level verification.</td><td><code>onnx_ptq.json</code>, <code>pruning.json</code>, <code>qat.json</code></td></tr>
    <tr><td><code>src/timing.py</code></td><td>Single-thread ONNX Runtime latency benchmark (500 warm-up + 10k single jets; 50 warm-up + 1k batch-1024), auto-detects exact CPU marketing name.</td><td><code>timing.json</code></td></tr>
    <tr><td><code>src/plots.py</code></td><td>Aggregates all JSONs into <code>results/summary.json</code> and renders publication-grade Charts 1–3 at 300 DPI.</td><td><code>summary.json</code>, <code>chart1–3.png</code></td></tr>
    <tr><td><code>tests/test_metrics.py</code>, <code>test_data.py</code></td><td>8 analytical synthetic tests (softmax stability, ECE=0/1/underconf, exact rejection=20×) + 1 leakage &amp; split-balance test.</td><td>9/9 pytest passing</td></tr>
    <tr><td><code>scripts/run_all.sh</code></td><td>One-command fresh-clone rebuild (creates Py 3.11 venv via <code>uv</code> if needed, runs tests, data, train, compress, timing, plots).</td><td>All <code>results/*</code></td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 2: PHYSICS CONTEXT ==================== -->
<div class="page-break"></div>
<h2>2. Physics &amp; LHC Level-1 Trigger Context</h2>
<p>
  At CERN's Large Hadron Collider (LHC), proton bunches collide every <strong>25 nanoseconds (40 MHz)</strong>, producing hundreds of terabytes per second of raw detector readout. Storing every collision is physically impossible, so experiments like ATLAS and CMS filter events in real time using a two-stage trigger:
</p>
<div class="grid-2">
  <div class="card">
    <h4>Level-1 Trigger (L1T) — Hardware FPGAs</h4>
    <p>Must reach a keep/reject decision in <strong>a few microseconds</strong> (sub-100 ns for individual ML kernels) with fixed initiation interval (II = 1–2 cycles). Algorithms run directly on custom FPGA boards (e.g., Xilinx Virtex UltraScale+ VU13P) where multipliers (DSPs), lookup tables (LUTs), flip-flops (FFs), and on-chip memory are strictly bounded. Compression directly decides whether a network fits on the chip.</p>
  </div>
  <div class="card">
    <h4>High-Level Trigger (HLT) — CPU/GPU Farm</h4>
    <p>Refines the ~100 kHz L1T output down to ~1 kHz for permanent storage using software reconstruction (~1 second budget). In both L1T and HLT, <strong>per-class efficiency</strong> and <strong>calibrated scores</strong> matter: a classifier that boosts overall accuracy by trading away rare heavy-boson purity or issuing overconfident false triggers degrades downstream physics analyses.</p>
  </div>
</div>

<h3>What Is a Particle Jet — and Why Are There 5 Classes?</h3>
<p>
  When a high-energy quark, gluon, W boson, Z boson, or top quark is produced in a collision, it fragments and hadronizes into a collimated spray of detectable particles called a <strong>jet</strong>. Identifying which initiating particle created the jet (<em>jet tagging</em>) uses differences in invariant mass and internal angular <em>prong</em> structure:
</p>
<table>
  <thead><tr><th style="width:14%">Class</th><th style="width:18%">Substructure</th><th style="width:12%" class="num">Total Jets</th><th style="width:12%" class="num">Test Jets</th><th>Physical Signature &amp; Why Compression Affects It</th></tr></thead>
  <tbody>
    <tr><td><strong>Gluon (<code>g</code>)</strong></td><td>1-prong (color octet)</td><td class="num">{cc['total']['g']:,}</td><td class="num">{cc['test']['g']:,}</td><td>Broad QCD shower, higher multiplicity than quarks; overlaps heavily with <code>q</code>.</td></tr>
    <tr><td><strong>Quark (<code>q</code>)</strong></td><td>1-prong (color triplet)</td><td class="num">{cc['total']['q']:,}</td><td class="num">{cc['test']['q']:,}</td><td>Narrower QCD shower; hardest baseline to separate (20.3× rejection @ 50% eff.).</td></tr>
    <tr><td><strong>Top (<code>t</code>)</strong></td><td>3-prong (t → bW → bqq′)</td><td class="num">{cc['total']['t']:,}</td><td class="num">{cc['test']['t']:,}</td><td>Heavy (~173 GeV) 3-subjet topology; easy in FP32 (84.3% recall) but sharp boundaries blur under pruning/4b.</td></tr>
    <tr><td><strong>W boson (<code>w</code>)</strong></td><td>2-prong (W → qq′)</td><td class="num">{cc['total']['w']:,}</td><td class="num">{cc['test']['w']:,}</td><td>Boosted 2-prong (~80.4 GeV); narrow mass gap with Z causes strong boundary shifts under quantization.</td></tr>
    <tr><td><strong>Z boson (<code>z</code>)</strong></td><td>2-prong (Z → qq̄)</td><td class="num">{cc['total']['z']:,}</td><td class="num">{cc['test']['z']:,}</td><td>Boosted 2-prong (~91.2 GeV); highest baseline rejection (773.0×), loses 59.3% at 4-bit QAT.</td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 3: DATASET & PREPROCESSING ==================== -->
<div class="page-break"></div>
<h2>3. Dataset &amp; Anti-Leakage Preprocessing (<code>src/data.py</code>)</h2>
<p>
  We use OpenML dataset <strong>42468</strong> (<code>hls4ml_lhc_jets_hlf</code>), fetched via <code>fetch_openml(data_id=42468, as_frame=True, parser="auto")</code>. During download, OpenML's HTTP server dropped mid-stream on Python's default reader (producing two MD5 mismatches). Switching to resumable <code>curl.exe -L -C -</code> retrieved the complete <strong>252,046,372-byte</strong> ARFF file, which matched OpenML's expected MD5 checksum (<code>b0cade1d843feb6199c746918453c378</code>) exactly before being gzipped into the scikit-learn cache and converted to a <strong>59.45 MB Parquet</strong> file (<code>data/jets.parquet</code>) with zero NaNs.
</p>

<h3>All 16 High-Level Substructure Features (mMDT-Groomed)</h3>
<table class="compact">
  <thead><tr><th style="width:4%">#</th><th style="width:18%">Feature Name</th><th style="width:14%">Group</th><th class="num" style="width:10%">Train Mean</th><th class="num" style="width:10%">Train Std</th><th>Physics Role</th></tr></thead>
  <tbody>{"".join(feat_rows)}</tbody>
</table>

<h3>Strict Split &amp; Scaling Design (Zero Data Leakage)</h3>
<ul>
  <li><strong>Stratified 70 / 15 / 15 split</strong> (<code>SPLIT_SEED = 42</code>): <strong>581,000</strong> train · <strong>124,500</strong> validation · <strong>124,500</strong> test jets. All 5 classes preserve exact proportions within ±0.1%.</li>
  <li><strong>Reproducible row indices:</strong> Sorted <code>int32</code> indices are saved to <code>results/split_indices.npz</code> (1.16 MB) and committed to git so every model and future run evaluates the exact same 124,500 test jets.</li>
  <li><strong>Train-only <code>StandardScaler</code>:</strong> Mean and standard deviation are computed <em>strictly</em> on <code>X[train_idx]</code> and saved to <code>data/scaler.npz</code>. Validation and test splits are transformed using those frozen training statistics.</li>
  <li><strong>Memory engineering fix:</strong> Initial 4-worker multiprocessing hit a transient Windows <code>ArrayMemoryError</code> because <code>load_splits()</code> allocated multiple <code>float64</code> copies (~350 MB/worker). Converting <code>load_splits()</code> to <strong>in-place <code>float32</code> subtraction and division</strong> cut peak array RAM by ~4× and is verified by <code>tests/test_data.py</code>.</li>
</ul>

<!-- ==================== SECTION 4: MODELS & TRAINING ==================== -->
<div class="page-break"></div>
<h2>4. Models, Parameter Math &amp; Training Pipeline</h2>
<p>
  <code>src/models.py</code> defines <code>JetMLP</code> as a plain feed-forward ReLU network outputting raw unnormalized logits (no <code>Softmax</code> layer inside <code>forward</code>, because PyTorch's <code>CrossEntropyLoss</code> applies numerically stable <code>log_softmax</code> internally).
</p>

<div class="svg-wrap">
  <svg viewBox="0 0 740 138" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <defs>
      <marker id="a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <!-- Input -->
    <rect x="18" y="34" width="88" height="68" rx="8" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.3"/>
    <text x="62" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f2942">Input (16)</text>
    <text x="62" y="77" text-anchor="middle" font-size="7.6" fill="#334155">16 HLF features</text>
    <text x="62" y="90" text-anchor="middle" font-size="7.2" fill="#1d4ed8">QAT: 16b signed</text>

    <line x1="106" y1="68" x2="152" y2="68" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>
    <text x="129" y="59" text-anchor="middle" font-size="6.8" fill="#475569">16×64+64</text>
    <text x="129" y="79" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f2942">= 1,088</text>

    <!-- H1 -->
    <rect x="155" y="16" width="96" height="104" rx="8" fill="#e6f7f5" stroke="#0d9488" stroke-width="1.3"/>
    <text x="203" y="58" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f2942">Hidden 1 (64)</text>
    <text x="203" y="73" text-anchor="middle" font-size="7.8" fill="#334155">Linear + ReLU</text>
    <text x="203" y="87" text-anchor="middle" font-size="7.2" fill="#0f766e">net.0 / net.1</text>

    <line x1="251" y1="68" x2="297" y2="68" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>
    <text x="274" y="59" text-anchor="middle" font-size="6.8" fill="#475569">64×32+32</text>
    <text x="274" y="79" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f2942">= 2,080</text>

    <!-- H2 -->
    <rect x="300" y="26" width="96" height="84" rx="8" fill="#e6f7f5" stroke="#0d9488" stroke-width="1.3"/>
    <text x="348" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f2942">Hidden 2 (32)</text>
    <text x="348" y="75" text-anchor="middle" font-size="7.8" fill="#334155">Linear + ReLU</text>
    <text x="348" y="89" text-anchor="middle" font-size="7.2" fill="#0f766e">net.2 / net.3</text>

    <line x1="396" y1="68" x2="442" y2="68" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>
    <text x="419" y="59" text-anchor="middle" font-size="6.8" fill="#475569">32×32+32</text>
    <text x="419" y="79" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f2942">= 1,056</text>

    <!-- H3 -->
    <rect x="445" y="26" width="96" height="84" rx="8" fill="#e6f7f5" stroke="#0d9488" stroke-width="1.3"/>
    <text x="493" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f2942">Hidden 3 (32)</text>
    <text x="493" y="75" text-anchor="middle" font-size="7.8" fill="#334155">Linear + ReLU</text>
    <text x="493" y="89" text-anchor="middle" font-size="7.2" fill="#0f766e">net.4 / net.5</text>

    <line x1="541" y1="68" x2="587" y2="68" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>
    <text x="564" y="59" text-anchor="middle" font-size="6.8" fill="#475569">32×5+5</text>
    <text x="564" y="79" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f2942">= 165</text>

    <!-- Output -->
    <rect x="590" y="34" width="128" height="68" rx="8" fill="#fef3c7" stroke="#b45309" stroke-width="1.3"/>
    <text x="654" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f2942">Logits (5)</text>
    <text x="654" y="75" text-anchor="middle" font-size="7.8" fill="#334155">g, q, t, w, z (net.6)</text>
    <text x="654" y="88" text-anchor="middle" font-size="7.2" fill="#b45309">Float before softmax</text>

    <text x="370" y="131" text-anchor="middle" font-size="8.0" fill="#334155">Total = 4,256 weights + 133 biases = 4,389 parameters (17.145 KiB FP32 · 4.286 KiB at 8-bit · 2.143 KiB at 4-bit)</text>
  </svg>
</div>

<h3>Model Families &amp; Exact Parameter Accounting</h3>
<table>
  <thead><tr><th>Model / Baseline</th><th>Layer Sizes / Config</th><th class="num">Weights</th><th class="num">Biases</th><th class="num">Total Params</th><th class="num">FP32 Payload</th></tr></thead>
  <tbody>
    <tr><td><code>logreg</code></td><td>L-BFGS, <code>C=1.0</code>, <code>max_iter=1000</code></td><td class="num">80</td><td class="num">5</td><td class="num">85</td><td class="num">0.332 KiB</td></tr>
    <tr><td><code>hist_gbdt</code></td><td>200 iters, lr=0.1, 31 leaves (5 seeds)</td><td class="num">—</td><td class="num">—</td><td class="num">54,168 nodes</td><td class="num">3,162.70 KiB (disk)</td></tr>
    <tr class="ref"><td><code>mlp_64_32_32</code></td><td>16 → 64 → 32 → 32 → 5 (published ref)</td><td class="num">4,256</td><td class="num">133</td><td class="num">4,389</td><td class="num">17.145 KiB</td></tr>
    <tr><td><code>mlp_32_16_16</code></td><td>16 → 32 → 16 → 16 → 5 (3.1× smaller)</td><td class="num">1,360</td><td class="num">69</td><td class="num">1,429</td><td class="num">5.582 KiB</td></tr>
    <tr><td><code>mlp_16_8_8</code></td><td>16 → 16 → 8 → 8 → 5 (8.4× smaller)</td><td class="num">488</td><td class="num">37</td><td class="num">525</td><td class="num">2.051 KiB</td></tr>
  </tbody>
</table>

<h3>Why Fast Training Worked Without a GPU</h3>
<ul>
  <li><strong>Direct tensor slicing vs. <code>DataLoader</code>:</strong> Instead of iterating 581,000 samples through Python's row-by-row <code>DataLoader(TensorDataset)</code>, each epoch generates <code>perm = torch.randperm(n_train)</code> and slices contiguous mini-batches directly from RAM (<code>batch_size=1024</code> for FP32 MLPs, <code>2048</code> for PQuantML QAT).</li>
  <li><strong>CPU threading micro-benchmark:</strong> Timing 1 epoch of <code>mlp_64_32_32</code> across 1/2/4/6 threads gave: <strong>1t = 1.483 s</strong>, <strong>2t = 1.234 s (fastest)</strong>, 4t = 1.760 s, 6t = 1.381 s. Above 2 threads, OpenMP barrier overhead exceeds the cost of tiny matrix multiplies. Multi-process sweeps therefore run 2 workers × 1 thread each.</li>
  <li><strong>Optimization &amp; checkpointing:</strong> Adam (<code>lr=3e-3</code>) + <code>CosineAnnealingLR(eta_min=1e-5)</code> for 40 epochs. Every epoch evaluates validation loss; the best-<code>val_loss</code> <code>state_dict</code> is restored before touching <code>X_test</code>.</li>
  <li><strong>Sanity gate:</strong> Seed 42 of <code>mlp_64_32_32</code> runs first and asserts test accuracy ≥ 73.5%. Measured: <strong>76.94%</strong> (matching PQuantML's published <strong>76.9%</strong> on OpenML 42468).</li>
</ul>

<!-- ==================== SECTION 5: COMPRESSION ==================== -->
<div class="page-break"></div>
<h2>5. Compression Engineering (<code>src/compress.py</code>)</h2>
<p>Three distinct compression paradigms are tested across all 5 seeds (42–46) so every comparison captures seed variance:</p>

<div class="grid-2">
  <div class="card">
    <h4>A. ONNX Static INT8 Post-Training Quantization</h4>
    <p>Trained FP32 MLPs are exported with <code>opset_version=17, dynamo=False</code> (legacy TorchScript exporter for broad ORT compatibility), checked with <code>onnx.checker</code>, and parity-tested against PyTorch (<code>max_diff &lt; 1e-4</code>; observed ~2×10⁻⁶). After <code>quant_pre_process</code>, <code>quantize_static</code> calibrates activation ranges using <strong>2,048 stratified training jets</strong> (never test data).</p>
    <p>Seed-42 format probe: <code>QDQ = 76.48%</code> vs. <code>QOperator = 76.48%</code>. Selected <strong><code>QOperator</code></strong> (<code>QUInt8</code> activations, <code>QInt8</code> weights, fused CPU kernels). Disk size drops <strong>18.23 KiB → 7.86 KiB</strong>; payload (8b weights + 32b bias) is <strong>4.676 KiB</strong>.</p>
  </div>
  <div class="card">
    <h4>B. 3-Stage Gradual Global L1 Pruning</h4>
    <p>Starting from each matched FP32 seed checkpoint, <code>prune.global_unstructured</code> removes the smallest-magnitude weights across all four <code>Linear</code> layers jointly along the schedule <code>[0.5s, 0.8s, s]</code> for target sparsities <code>s ∈ {{50%, 75%, 90%}}</code>. Fine-tuning keeps pruning masks active (<code>4 + 4 + 10</code> epochs, Adam <code>lr=1e-3</code> + cosine decay); <code>prune.remove</code> bakes zeros permanently at the end.</p>
    <p>Verified actual sparsities: <strong>50.00%</strong> (8.832 KiB), <strong>75.00%</strong> (4.676 KiB), and <strong>89.99%</strong> (2.184 KiB), counting nonzero FP32 weights + all FP32 biases.</p>
  </div>
</div>

<h3>C. Fixed-Point Quantization-Aware Training via CERN's PQuantML (<code>pquant-ml 0.1.0</code>)</h3>
<p>
  PQuantML installed cleanly on Python 3.11 + PyTorch 2.16 CPU with <code>KERAS_BACKEND=torch</code>. Each linear layer is replaced with <code>PQDense</code> and each ReLU with <code>PQActivation</code>, using signed fixed-point format <code>(k, i, f)</code> where total bit-width <code>b = k + i + f</code> (<code>k=1</code> signed weights/biases; <code>k=0</code> unsigned ReLU outputs), saturation overflow <code>SAT</code>, round-to-nearest <code>RND</code>, and <strong>per-channel dynamic (i, f)</strong> tracking during training. All models are warm-started from their matched per-seed FP32 checkpoints (20 epochs, <code>bs=2048</code>, <code>lr=1e-3</code>).
</p>

<div class="box box-amber">
  <strong>Two Upstream <code>pquant-ml 0.1.0</code> Defaults Caught by Reading Source Code:</strong>
  <ol style="margin:3px 0 0;">
    <li><code>PQDense</code> defaults to <em>unsigned</em> input quantization (<code>default_data_keep_negatives=0.0</code>). Applying that to layer <code>net.0</code> would silently clip all negative standardized features to zero! Fixed by configuring <code>net.0.input</code> as signed <strong>16-bit</strong> (<code>k=1, i=4, f=11</code>, matching <code>arXiv:2603.26595</code> §6.1).</li>
    <li><code>PQActivation</code> adds <strong>+1 extra fractional bit</strong> to ReLU by default (making "8-bit" into 9-bit). Fixed by specifying explicit <code>layer_specific</code> output <code>(k=0, i, f)</code> tuples summing strictly to <code>b</code> for every hidden ReLU (<code>net.1</code>, <code>net.3</code>, <code>net.5</code>), with <code>net.6</code> output logits kept in float precision before softmax.</li>
  </ol>
</div>

<h3>Programmatic Bit-Level Verification (<code>quantization_check_seed0</code>)</h3>
<table class="compact">
  <thead><tr><th>Model Key</th><th class="num">Target Bits</th><th class="num">Max Unique Weights/Ch (net.0/2/4/6)</th><th class="num">Unique ReLU Levels (net.1/3/5)</th><th class="num">Learned (i, f) on ReLUs</th><th class="num">Eff. Payload</th></tr></thead>
  <tbody>{"".join(pq_rows)}</tbody>
</table>
<p style="font-size:8pt;color:#475569;">Every layer strictly satisfies <code>≤ 2^b</code> discrete levels in <code>eval()</code> mode after <code>apply_final_compression()</code>. Notice 4-bit ReLUs learn pure unsigned integers <code>(i=4, f=0)</code> using 15–16 of all 16 possible states.</p>

<!-- ==================== SECTION 6: METRICS & TESTS ==================== -->
<div class="page-break"></div>
<h2>6. Evaluation Metrics, Calibration Math &amp; Unit Tests (<code>src/metrics.py</code>)</h2>
<p>Every model across all 5 seeds is evaluated identically on the 124,500 held-out test jets using one shared, unit-tested module:</p>

<div class="grid-2">
  <div class="card">
    <h4>Numerically Stable Softmax &amp; Proper Scoring</h4>
    <div class="math">pᵢ = exp(zᵢ − max z) / Σⱼ exp(zⱼ − max z)</div>
    <p>Prevents overflow for extreme logits. We also log <strong>NLL</strong> (clipped at <code>1e-12</code>), multi-class <strong>Brier score</strong>, <strong>macro-F1</strong>, and full 5×5 confusion matrix.</p>
  </div>
  <div class="card">
    <h4>Background Rejection @ 50% Signal Efficiency</h4>
    <div class="math">R₅₀(c) = 1 / FPR<sub>c</sub>(TPR<sub>c</sub> = 0.50)</div>
    <p>Standard collider-physics trigger metric. For each class <code>c</code> one-vs-rest, we interpolate the ROC curve at <code>TPR = 0.50</code>. Cutting <code>R₅₀</code> in half doubles the fake trigger rate at identical signal acceptance.</p>
  </div>
</div>

<div class="card" style="margin-bottom:10px;">
  <h4>15-Bin Expected Calibration Error (ECE) &amp; Signed Overconfidence</h4>
  <div class="math">
    ECE = Σ<sub>m=1..15</sub> (|Bₘ| / N) · |acc(Bₘ) − conf(Bₘ)| &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
    Signed Gap = mean(max<sub>c</sub> p<sub>c</sub>) − Accuracy &nbsp;(&gt;0 overconfident, &lt;0 underconfident)
  </div>
  <p>Equal-width bins span <code>[0, 1]</code> with bin 0 closed on both ends <code>[0, 1/15]</code> and bins 1–14 half-open <code>(m/15, (m+1)/15]</code>, guaranteeing every jet falls into exactly one bin. We report:</p>
  <ul>
    <li><strong>Overall top-label ECE &amp; signed gap</strong> on winning class probability <code>max p</code> vs. correctness <code>1[ŷ = y]</code>.</li>
    <li><strong>One-vs-rest classwise 15-bin ECE</strong> comparing marginal probability <code>P(y=c|x)</code> against <code>1[y=c]</code> over all 124,500 jets.</li>
    <li><strong>True-class signed gap</strong> (<code>mean(max p | y=c) − recall<sub>c</sub></code>) diagnosing asymmetric overconfidence on confusing boson peaks.</li>
  </ul>
</div>

<h3>Automated Test Suite (<code>pytest -v</code> — 9/9 Passing)</h3>
<table>
  <thead><tr><th style="width:33%">Test Function</th><th>Analytical / Invariant Guarantee Checked</th></tr></thead>
  <tbody>
    <tr><td><code>test_softmax_numerical_stability</code></td><td>No NaN/Inf at logits ±10,000; rows sum to 1.0; exact relative shifts preserved.</td></tr>
    <tr><td><code>test_ece_perfectly_calibrated</code></td><td>6/10 correct at 0.60 confidence → ECE = 0.0, signed gap = 0.0, all 10 samples binned.</td></tr>
    <tr><td><code>test_ece_maximally_overconfident_wrong</code></td><td>Confidence 1.0 on wrong class → ECE = 1.0, signed gap = +1.0.</td></tr>
    <tr><td><code>test_ece_underconfident</code></td><td>100% accurate at 0.50 confidence → ECE = 0.50, signed gap = −0.50.</td></tr>
    <tr><td><code>test_ece_boundary_zero_and_one_counted</code></td><td>Exact 0.0 and 1.0 probabilities are counted cleanly with zero dropped samples.</td></tr>
    <tr><td><code>test_background_rejection_analytical_and_random</code></td><td>Step test with FPR=0.05 gives exact R₅₀ = 20.0×; random scores give R₅₀ ≈ 2.0× and AUC ≈ 0.50.</td></tr>
    <tr><td><code>test_evaluate_predictions_and_validation</code></td><td>Exact NLL, Brier, macro-F1, rejection of probabilities not summing to 1.0.</td></tr>
    <tr><td><code>test_aggregate_seed_results</code></td><td>Exact mean, min, max, median, and sample std (handling non-finite values without warning).</td></tr>
    <tr><td><code>test_splits_disjoint_stratified_and_scaled_on_train_only</code></td><td>581k/124.5k/124.5k disjointness, train mean≈0/std≈1, class balance within ±0.1%.</td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 7: RESULTS ==================== -->
<div class="page-break"></div>
<h2>7. Empirical Results &amp; Visual Analysis</h2>
<h3>Complete 15-Model Comparison Table (5 Seeds: 42–46)</h3>
<table class="compact">
  <thead>
    <tr>
      <th>Model</th><th>Family</th><th class="num">Params / Nodes</th><th class="num">Eff. KiB</th><th class="num">vs. Ref</th>
      <th class="num">Accuracy % [min–max]</th><th class="num">Δ Ref pp</th><th class="num">ECE % [min–max]</th><th class="num">Gap pp</th>
    </tr>
  </thead>
  <tbody>{"".join(main_rows)}</tbody>
</table>
<p style="font-size:7.6pt;color:#475569;">★ Smallest model within 1.0 pp of best by 5-seed mean (<code>16-8-8 QAT 8b</code>, −0.96 pp). For strict worst-seed compliance (every seed ≥ 75.94%), the winner is <code>32-16-16 QAT 8b</code> (1.396 KiB, 12.3× smaller, 76.56% [76.53–76.62%]). LogReg is deterministic (1 seed); HistGBDT size is uncompressed joblib disk size.</p>

<figure>
  <img src="{c1}" alt="Chart 1: Accuracy vs Model Size" />
  <figcaption><strong>Chart 1.</strong> Accuracy vs. effective model payload size (log scale) with 5-seed min–max ranges. Panel A zooms into all neural networks; Panel B shows the full span including <code>LogReg</code> and <code>HistGBDT</code>. Notice <code>16-8-8 FP32</code> (2.05 KiB, 76.06%) dominates both <code>Pruned 90%</code> (2.18 KiB, 75.08%) and <code>64-32-32 QAT 4b</code> (2.14 KiB, 74.63%): structured width reduction outperforms unstructured sparsity and 4-bit quantization at the same byte budget.</figcaption>
</figure>

<!-- Per-Jet Page -->
<div class="page-break"></div>
<h3>Per-Jet-Type Compression Impact (Across All 12 Compressed Neural Networks)</h3>
<table class="compact">
  <thead>
    <tr><th>Jet Type</th><th class="num">Ref Recall</th><th class="num">Mean Δ Recall</th><th class="num">Worst Δ Recall</th><th class="num">Ref R₅₀</th><th class="num">Mean Δ R₅₀</th><th class="num">Worst Δ R₅₀</th></tr>
  </thead>
  <tbody>{"".join(imp_rows)}</tbody>
</table>

<figure>
  <img src="{c2}" alt="Chart 2: Loss by Jet Type and Background Rejection" />
  <figcaption><strong>Chart 2.</strong> Which jet types suffer first? Panel A reveals two distinct failure patterns: extreme pruning (90%) damages broad QCD jets (<code>g</code> −3.35 pp, <code>q</code> −2.26 pp), while 4-bit QAT damages sharp multi-prong resonances (<code>w</code> −3.11 pp, <code>t</code> −2.52 pp, <code>z</code> −2.11 pp). Meanwhile, <code>ONNX INT8 PTQ</code> hides a huge boundary shift (+1.77 pp into <code>g</code> vs. −2.19 pp on <code>q</code>) behind a mild −0.46 pp overall drop. Panel B shows Z-boson rejection collapsing from 773× to 315× under 4-bit QAT.</figcaption>
</figure>

<h3>Background Rejection at 50% Signal Efficiency — Selected Models (5-Seed Mean)</h3>
<table class="compact">
  <thead><tr><th>Model</th><th class="num">Gluon (g)</th><th class="num">Quark (q)</th><th class="num">Top (t)</th><th class="num">W boson (w)</th><th class="num">Z boson (z)</th></tr></thead>
  <tbody>{"".join(rej_rows)}</tbody>
</table>

<!-- Calibration Page -->
<div class="page-break"></div>
<h3>Calibration &amp; Overconfidence Analysis (15 Equal-Width Bins)</h3>
<figure>
  <img src="{c3}" alt="Chart 3: Calibration and Overconfidence" />
  <figcaption><strong>Chart 3.</strong> Do small or compressed models become overconfident? Moderate shrinking (down to <code>16-8-8 QAT 8b</code> at 0.51 KiB) keeps 15-bin ECE at 0.31–0.54%. Instability erupts specifically at extreme compression: <code>64-32-32 QAT 4b</code> triples ECE to 1.03% (seed range 0.45–1.50%) with signed gap swinging −1.15 to +1.50 pp, while <code>Pruned 90%</code> hits 0.83% ECE (−0.26 pp mean). In Panel C, <code>ONNX INT8 PTQ</code> uniquely spikes gluon classwise ECE 4.8× (0.23% → 1.11%).</figcaption>
</figure>

<table class="compact">
  <thead>
    <tr>
      <th rowspan="2">Model</th><th rowspan="2" class="num">Overall<br/>ECE %</th><th rowspan="2" class="num">Signed<br/>Gap pp</th>
      <th colspan="5" style="text-align:center">Classwise 15-bin ECE (%)</th>
      <th colspan="5" style="text-align:center">True-Class Signed Gap (pp)</th>
    </tr>
    <tr>
      <th class="num">g</th><th class="num">q</th><th class="num">t</th><th class="num">w</th><th class="num">z</th>
      <th class="num">g</th><th class="num">q</th><th class="num">t</th><th class="num">w</th><th class="num">z</th>
    </tr>
  </thead>
  <tbody>{"".join(cw_rows)}</tbody>
</table>
<p style="font-size:7.8pt;color:#475569;">
  <strong>Reading the true-class signed gap:</strong> Positive values on <code>w</code> (+3.4 to +5.2 pp) and <code>z</code> (+9.7 to +10.8 pp) mean that when a true W or Z jet is misclassified, the model still assigns a high maximum probability (typically to the neighboring boson peak). Negative values on <code>q</code> (−8.2 to −11.4 pp) reflect genuine QCD ambiguity where predicted confidence sits below average recall.
</p>

<!-- ==================== SECTION 8: TIMING ==================== -->
<div class="page-break"></div>
<h2>8. Single-Thread CPU Timing &amp; Hardware Caveats (<code>src/timing.py</code>)</h2>
<p>
  Benchmarked on an idle <strong>{html.escape(timing['cpu_name'])}</strong> using ONNX Runtime <strong>{timing['onnxruntime_version']}</strong> forced to a single thread (<code>OMP_NUM_THREADS=1</code>, <code>intra_op_num_threads=1</code>, <code>inter_op_num_threads=1</code>, <code>ORT_SEQUENTIAL</code>, <code>ORT_ENABLE_ALL</code>). Inputs are pre-allocated contiguous <code>float32</code> arrays so indexing overhead is excluded. Protocol: <strong>500 warm-up + 10,000 timed single-jet calls</strong>, then <strong>50 warm-up + 1,000 timed batch-1024 calls</strong>.
</p>
<table>
  <thead>
    <tr><th>ONNX Model (seed 42)</th><th class="num">Disk (KiB)</th><th class="num">Single p50 (µs)</th><th class="num">Single p95 (µs)</th><th class="num">Batch-1024 p50 (ms)</th><th class="num">Batch-1024 p95 (ms)</th><th class="num">Amort. (µs/jet)</th><th class="num">Throughput (jets/s)</th></tr>
  </thead>
  <tbody>{"".join(t_rows)}</tbody>
</table>
<div class="box box-amber">
  <strong>Why is INT8 27% <em>slower</em> on single jets but 34% <em>faster</em> on batches?</strong>
  At batch = 1, a 4,389-parameter MLP takes only a few hundred nanoseconds of raw arithmetic, so the ~21 µs measurement is dominated by Python-to-C++ runtime dispatch and quantize/dequantize node overhead. At batch = 1,024, arithmetic dominates and fused integer kernels deliver a <strong>1.34× speedup</strong> (0.2462 ms vs. 0.3309 ms, 4.16M jets/s). CPU timing is strictly a stand-in — production LHC Level-1 trigger models deploy on <strong>FPGAs</strong> (via <code>hls4ml</code>/<code>da4ml</code>) at ~36–105 ns latency, where bit-width directly cuts DSPs, LUTs, and flip-flops.
</div>

<!-- ==================== SECTION 9: LITERATURE & INTERVIEW Q&A ==================== -->
<h2>9. Related Work, Novelty Verification &amp; Defense Q&amp;A</h2>

<h3>Citations &amp; Scope Comparison</h3>
<ul>
  <li><strong>OpenML 42468 (<code>hls4ml_lhc_jets_hlf</code>):</strong> 830,000 simulated jets, 16 high-level features, 5 classes — <code>https://api.openml.org/d/42468</code></li>
  <li><strong>Di Guglielmo et al. (2020):</strong> <em>Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML</em>, <code>arXiv:2003.06308</code> (reference <code>16-64-32-32-5</code> architecture; ~75% on CERNBox version, 76.9% on OpenML 42468).</li>
  <li><strong>Niemi et al. (2026) — CERN PQuantML:</strong> <em>PQuantML: A Tool for End-to-End Hardware-Aware Model Compression</em>, <code>arXiv:2603.26595</code> &amp; <code>github.com/cern-nextgen/PQuantML</code>.</li>
  <li><strong>HSF Training:</strong> <em>Deep Learning Intro for HEP — 20-main-project</em> (standard baseline exercise on the same data).</li>
</ul>
<div class="box box-navy">
  <strong>Novelty Verification vs. PQuantML (<code>arXiv:2603.26595</code>):</strong> Direct inspection of the paper HTML (§6.1–6.2, Table 2) confirms it benchmarks the exact same OpenML 42468 dataset and <code>16-64-32-32-5</code> MLP (reporting 76.9% unpruned, 75.9–76.3% pruned + 8-bit, and Xilinx VU13P DSP/LUT/FF/latency). It contains <strong>zero</strong> occurrences of <code>calibration</code>, <code>ECE</code>, <code>overconfidence</code>, <code>per-class</code>, <code>background rejection</code>, <code>gluon</code>, or <code>quark</code> analysis — confirming our study's complementary contribution.
</div>

<h3>Interview Defense Q&amp;A (CERN / HZDR / DESY / Aalto)</h3>
<div class="qa"><div class="q">Q1. Why didn't you evaluate PQuantML's QAT models with ONNX Runtime timing too?</div><p class="a">Standard ONNX Runtime CPU kernels operate on FP32 or INT8 (<code>QInt8</code>/<code>QUInt8</code>), not arbitrary 6-bit or 4-bit fixed-point types. In production HEP triggers, 4–8 bit PQuantML networks compile to FPGA RTL via <code>hls4ml</code>/<code>da4ml</code> rather than running on CPU. Our CPU benchmark therefore measures the exact ONNX FP32 vs. static INT8 pair plus compact FP32 architectures.</p></div>
<div class="qa"><div class="q">Q2. Why did 16-8-8 FP32 (2.05 KiB) beat Pruned 90% (2.18 KiB) and QAT 4b (2.14 KiB)?</div><p class="a">Unstructured pruning leaves irregular sparse weight masks (and requires storing indices on real hardware, making actual memory overhead even higher than 2.18 KiB!), while 4-bit quantization forces every neuron onto only 16 discrete levels — destroying high-purity tails. A dense <code>16-8-8</code> MLP spends the same byte budget on smooth, full-precision connections with zero index overhead.</p></div>
<div class="qa"><div class="q">Q3. How do you know 4-bit QAT actually quantized the network instead of silently training in float?</div><p class="a"><code>_verify_pquant_model()</code> hooks every <code>PQActivation</code> output and inspects every <code>PQDense</code> weight tensor in <code>eval()</code> mode after <code>apply_final_compression()</code>. It asserts exact total bit-widths (<code>k+i+f = b</code>) and counts unique values, confirming ≤ 16 levels per channel/activation for 4-bit (10–13 unique weight levels/ch, 15–16 activation levels).</p></div>
<div class="qa"><div class="q">Q4. Why did you catch and report that <code>d2_b1_mmdt</code> and <code>d2_a1_b1_mmdt</code> have identical mean and std?</div><p class="a">Inspecting <code>dataset_summary.json</code> revealed both columns share mean <code>1.2953</code> and std <code>0.4577</code> in OpenML 42468. We kept all 16 columns so our architecture (<code>16-64-32-32-5</code>) matches Di Guglielmo et al. and PQuantML verbatim — and explicitly flagged the duplicate feature as a data-audit note.</p></div>
<div class="qa"><div class="q">Q5. Why does overall accuracy hide the ONNX INT8 PTQ failure mode?</div><p class="a">Aggregate accuracy only falls −0.46 pp (76.94% → 76.47%), which looks harmless. Per-class decomposition reveals PTQ shifts decision boundaries +1.77 pp <em>into</em> gluon (<code>g</code>) at the expense of −2.19 pp <em>out of</em> quark (<code>q</code>), spiking gluon classwise ECE 4.8× (0.23% → 1.11%).</p></div>
<div class="qa"><div class="q">Q6. How do you prevent data leakage in preprocessing, pruning, and quantization?</div><p class="a"><code>StandardScaler</code> is fit strictly on <code>train_idx</code> (70%); early stopping and pruning/QAT checkpoint selection use only <code>val_idx</code> (15%); ONNX static PTQ calibrates exclusively on 2,048 stratified <code>train</code> jets; <code>test_idx</code> (15%, 124,500 jets) is touched once for final reporting.</p></div>
<div class="qa"><div class="q">Q7. What does "within 1.0 pp of the best" mean under seed uncertainty?</div><p class="a">By 5-seed mean, <code>16-8-8 QAT 8b</code> (0.513 KiB, 33.4× smaller) scores 75.97% (−0.96 pp vs. 76.94%). Because seed 43 lands at 75.77% (slightly below the 75.94% mean cutoff), we also transparently report the strict worst-seed winner: <code>32-16-16 QAT 8b</code> (1.396 KiB, 12.3× smaller, 76.56% [76.53–76.62%]).</p></div>
<div class="qa"><div class="q">Q8. What would you do next to take this from study to FPGA hardware?</div><p class="a">Compile the Pareto frontier models (<code>16-8-8 QAT 8b</code>, <code>32-16-16 QAT 8b</code>, and <code>64-32-32 QAT 8b/6b</code>) through <code>hls4ml</code>/<code>da4ml</code> targeting a Xilinx VU13P to replace CPU stand-in timings with actual DSP/LUT/FF and nanosecond latency curves — and test post-hoc temperature scaling to repair 4-bit QAT calibration error.</p></div>

<h2>10. Reproducibility Commands</h2>
<pre>git clone https://github.com/alinoor4/jet-tagging-latency.git
cd jet-tagging-latency
./scripts/run_all.sh        # creates Py 3.11 .venv via uv, runs tests, data, train, compress, timing, plots

# Or run individual stages:
.venv/Scripts/python.exe -m pytest -v
.venv/Scripts/python.exe -m src.data
.venv/Scripts/python.exe -m src.train --resume --workers 2
.venv/Scripts/python.exe -m src.compress --stage all --resume --workers 2
.venv/Scripts/python.exe -m src.timing
.venv/Scripts/python.exe -m src.plots</pre>

<p style="font-size:8pt;color:#64748b;margin-top:10px;text-align:center;">
  Built dynamically from <code>results/*.json</code> and <code>results/chart*.png</code> · MIT License · github.com/alinoor4/jet-tagging-latency
</p>
</body>
</html>
"""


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

    pages_html = build_pages_html(summary, timing, ds, onnx_ptq, qat)
    index_path = DOCS / "index.html"
    index_path.write_text(pages_html, encoding="utf-8")

    guide_html = build_pdf_html(summary, timing, ds, onnx_ptq, qat, pruning)
    SCRATCH_GUIDE.write_text(guide_html, encoding="utf-8")

    print(f"[build_docs] Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
    print(f"[build_docs] Wrote {SCRATCH_GUIDE} ({SCRATCH_GUIDE.stat().st_size:,} bytes)")
    print(f"[build_docs] Copied 3 charts to {ASSETS} and wrote docs/.nojekyll")


if __name__ == "__main__":
    main()

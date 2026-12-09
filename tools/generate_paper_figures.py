"""Generate Elsevier Information Systems SVG & PDF figures for HedgeCE.

Paper Title:
    "HedgeCE: Risk-Hedged Sparse Gating over Heterogeneous Experts for
     Drift-Resilient Cardinality Estimation"

Outputs vector ``.svg`` files under ``paper_assets/figures/`` and vector
``.pdf`` files under ``paper/figures/``:
- ``fig1_architecture``           Dual-spine -> shared risk-hedged gating core (double-col, SVG-first)
- ``fig2_oof_crossfit``           Offline GroupKFold & symmetric LOTO calibration (single-col, SVG-first)
- ``fig3_schema_rag``             Two-level Schema-RAG historical query memory (single-col, SVG-first)
- ``fig2b_routing_gate_veto``     Two-stage Q1/Q2 router + 1.5-entmax + DriftMonitor (vertical single-col, SVG-first)
- ``fig4_plugin_dumbbell``        12-config plug-in enhancement dumbbell plot (GM-Q & Δlog Q, double-col)
- ``fig5_drift_24tiers``          24-tier SQL drift vs PG / PRICE / MSCN / FactorJoin (log10 Q95, double-col)
- ``fig6_weights_and_sparsity``   Learned gate weights & two-level sparsity (vertical single-col)
- ``fig7_ablation_static_drift``  Static (Δlog Q) & 24-tier drift (Δlog Q95) ablations (double-col)
- ``fig8_latency_profile``        4-stage warm CPU timing & Lat. P50-P99 vs 1.0 ms SLO (double-col)
- ``fig9_perror_diagnostic``      PG16 P99 Plan-error & 5-method IMDB subplan bias audit (vertical single-col)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.config import RESULTS_ROOT
from universal.adace.adacev9.tools.generate_paper_tables import (
    MODEL_NAME,
    load_latency_profile,
)

PACKAGE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(PACKAGE_DIR, "paper_assets")
FIG_DIR = os.path.join(ASSETS_DIR, "figures")
PAPER_FIG_DIR = os.path.join(PACKAGE_DIR, "paper", "figures")
ICONS_PATH = os.path.join(ASSETS_DIR, "icons_iconfont.json")

DOUBLE_COL_W = 7.08
SINGLE_COL_W = 3.48

PALETTE = {
    "v9": "#1B365D",       # Deep Navy (HedgeCE / HedgeCE@X)
    "v9_nofb": "#5B8DB8",  # Slate Blue
    "eq": "#B7791F",       # Warm Ochre (Static Equal-3 / EqualLog)
    "eq_soft": "#D9A44E",  # Sand Ochre
    "T2": "#8FB3D9",       # Sky Blue (Expert T2)
    "L": "#6B8E3D",        # Olive (Expert L / PRICE)
    "N": "#9DBF7A",        # Sage (Expert N)
    "pg": "#9CA3AF",       # Neutral Gray (PostgreSQL)
    "mscn": "#7C6D8A",     # Muted Plum (MSCN)
    "fj": "#2A9D8F",       # Muted Teal (FactorJoin)
    "anc": "#C9CDD2",      # Light Slate (Spine)
    "warn": "#B84A39",     # Terracotta Red
    "blue_div": "#2E6495", # Diverging Better Blue
    "ink": "#1A1A1A",      # Primary ink
    "muted": "#4B5563",    # Secondary text
    "grid": "#E5E7EB",     # Hairline grid
}

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "v7_bwr",
    ["#275B8A", "#6899C4", "#F9FAFB", "#DB7C6C", "#B03B2C"],
    N=256,
)

RC_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.3,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.45,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": True,
}


def _load(rel: str) -> dict:
    with open(os.path.join(RESULTS_ROOT, rel), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _panel_tag(ax, label: str, x: float = 0.0, y: float = 1.04) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=8.4, fontweight="bold", va="bottom", ha="left", color=PALETTE["ink"],
    )


def _svg_icon(icons: dict, key: str, x: float, y: float, size: float, fill: str) -> str:
    ic = icons[key]
    vb = ic.get("viewBox", "0 0 1024 1024")
    paths = "".join(f'<path d="{p}" fill="{fill}"/>' for p in ic["paths"])
    return f'<svg x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" viewBox="{vb}">{paths}</svg>'


def _clipboard_icon(x: float, y: float, size: float = 34.0, col: str = "#1F2937") -> str:
    paths = (
        '<rect x="5" y="4" width="14" height="17" rx="2" fill="none" stroke="' + col + '" stroke-width="1.6"/>'
        '<path d="M9 4.5 V2.8 C9 2.3 9.4 2 9.9 2 H14.1 C14.6 2 15 2.3 15 2.8 V4.5 Z" '
        'fill="#FFFFFF" stroke="' + col + '" stroke-width="1.5"/>'
        '<path d="M8.5 9.2 H15.5 M8.5 12.2 H12.5" stroke="' + col + '" stroke-width="1.4" stroke-linecap="round"/>'
        '<path d="M9 17.5 V15.2 M12 17.5 V13.8 M15 17.5 V14.6" stroke="' + col + '" stroke-width="1.6" stroke-linecap="round"/>'
    )
    return f'<svg x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" viewBox="0 0 24 24">{paths}</svg>'


# ---------------------------------------------------------------------------
# Fig. 1: Dual-Spine Architecture Diagram (Double-Column, SVG-first)
# ---------------------------------------------------------------------------
def generate_fig1_architecture(evals: Dict[str, dict], plugin_rep: dict, drift_rep: dict) -> str:
    """Dual-spine -> unified risk-hedged sparse gating architecture diagram."""
    with open(ICONS_PATH, "r", encoding="utf-8") as fh:
        icons = json.load(fh)

    lat_p50 = [float(load_latency_profile(k)["p50_ms"]) for k in ("stats", "imdb", "ergastf1")]
    q1_vals = [100.0 * float(evals[k]["sparsity"]["q1_skip"]) for k in ("stats", "imdb", "ergastf1")]
    price_q95_w = drift_rep["summary"]["overall"]["self_fb_wins_q95"]["price"]
    pl_q95_w = plugin_rep["wins_q95_vs_X"]
    pl_gm_w = plugin_rep["wins_log_mae_vs_X"]

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="78mm" viewBox="0 0 1100 475">',
        "<defs>",
        "  <style>",
        '    .serif { font-family: "Times New Roman", "Liberation Serif", "DejaVu Serif", serif; fill: #111827; }',
        '    .sans { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }',
        "    .lane-a1 { font-size: 11.1px; font-weight: 700; fill: #16325C; }",
        "    .lane-a2 { font-size: 11.1px; font-weight: 700; fill: #784405; }",
        "    .lane-b { font-size: 11.5px; font-weight: 700; fill: #224A1B; }",
        "    .stage-hdr { font-size: 10.1px; font-weight: 700; fill: #111827; }",
        "    .hdr { font-size: 9.8px; font-weight: bold; fill: #111827; }",
        "    .sub { font-size: 8.9px; fill: #1F2937; }",
        "    .foot { font-size: 8.8px; fill: #1F2937; }",
        "    .ext-sans { font-size: 12.2px; font-weight: 700; fill: #111827; }",
        "    .ext-math { font-size: 12.2px; font-weight: bold; fill: #111827; }",
        "    .extsub { font-size: 9.8px; fill: #374151; }",
        "    .br { font-size: 8.6px; font-weight: bold; fill: #111827; }",
        "    .fb { font-size: 8.5px; font-style: italic; fill: #7C2D12; }",
        "  </style>",
        '  <marker id="arr-k" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto">',
        '    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1F2937"/>',
        "  </marker>",
        "</defs>",
        '<rect x="0" y="0" width="1100" height="475" fill="#FFFFFF"/>',
    ]

    def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str,
             sw: float = 1.0, rx: float = 6.0, dash: str = "") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'

    def txt(x: float, y: float, s: str, cls: str = "hdr", anc: str = "middle", fam: str = "serif") -> str:
        return f'<text x="{x}" y="{y}" class="{fam} {cls}" text-anchor="{anc}">{s}</text>'

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str = "#1F2937",
              sw: float = 1.25, dash: str = "") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}"{da} marker-end="url(#arr-k)"/>'

    def poly(pts: str, col: str = "#1F2937", sw: float = 1.25, dash: str = "", mk: str = "arr-k") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{mk})"' if mk else ""
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}{m}/>'

    # External inputs & output
    lines.append(_svg_icon(icons, "database", 34, 42, 48, "#1F2937"))
    lines.append(txt(58, 106, "Local", "ext-sans", "middle", "sans"))
    lines.append(txt(58, 121, "Catalog", "ext-sans", "middle", "sans"))
    lines.append(arrow(88, 88, 136, 88, "#1F2937", 1.3))

    lines.append(_svg_icon(icons, "sql_query", 33, 288, 50, "#1F2937"))
    lines.append(txt(58, 353, "SQL Query", "ext-sans", "middle", "sans"))
    lines.append(txt(58, 369, '&#x201C;q&#x201D;', "ext-sans", "middle", "sans"))
    lines.append(arrow(89, 326, 136, 326, "#1F2937", 1.3))

    lines.append(_clipboard_icon(1013, 286, 50, "#1F2937"))
    lines.append(txt(1038, 351, "Hedged", "ext-sans", "middle", "sans"))
    lines.append(
        '<text x="1038" y="368" class="serif ext-math" text-anchor="middle">'
        '&#x0177;<tspan dy="2.5" font-size="8.6">HedgeCE/@X</tspan></text>'
    )
    lines.append(txt(1038, 385, f"(Lat. P50 {min(lat_p50):.2f}&#x2013;{max(lat_p50):.2f} ms)", "extsub", "middle", "serif"))

    # (a1) Standalone Catalog Spine
    lines.append(rect(122, 10, 404, 162, "#EEF4FA", "#5B86B8", 1.35, 14.0))
    lines.append(txt(324, 29, f"(a1) Standalone Mode ({MODEL_NAME}): Endogenous Catalog Spine", "lane-a1", "middle", "sans"))

    lines.append(rect(136, 40, 178, 108, "#DAE6F2", "#6E94C2", 1.05, 9.0))
    lines.append(txt(225, 56, "Local Synopses", "stage-hdr", "middle", "sans"))
    lines.append(rect(146, 65, 158, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(txt(225, 84.5, "60k-Row Uniform Sample", "sub", "middle"))
    lines.append(rect(146, 105, 158, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(txt(225, 124.5, "64-Bin Hist &#x00B7; Top-64 MCV", "sub", "middle"))

    lines.append(arrow(314, 94, 332, 94, "#1F2937", 1.2))

    lines.append(rect(332, 40, 180, 108, "#DAE6F2", "#6E94C2", 1.05, 9.0))
    lines.append(txt(422, 56, "Endogenous Anchor", "stage-hdr", "middle", "sans"))
    lines.append(rect(342, 65, 160, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(txt(422, 84.5, "Sample &#x00D7; Fanout + Hub (0.25)", "sub", "middle"))
    lines.append(rect(342, 105, 160, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(
        '<text x="422" y="124.5" class="serif sub" text-anchor="middle">'
        '<tspan font-style="italic">a</tspan><tspan dy="2" font-size="7">cat</tspan><tspan dy="-2">(q) &amp; Band [lo, hi]</tspan></text>'
    )
    lines.append(txt(324, 162, f"Self-contained &#x00B7; Local synopses &#x00B7; {price_q95_w} Q95 drift wins vs. PRICE", "foot", "middle"))

    # Center OR circle
    lines.append('<circle cx="548" cy="91" r="14.5" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.15"/>')
    lines.append(txt(548, 94.8, "OR", "stage-hdr", "middle", "sans"))

    # (a2) Plug-In External Black-Box Spine
    lines.append(rect(570, 10, 404, 162, "#FCF5E5", "#B7791F", 1.35, 14.0))
    lines.append(txt(772, 29, f"(a2) Plug-In Mode ({MODEL_NAME}@X): External Black-Box Spine", "lane-a2", "middle", "sans"))

    lines.append(rect(584, 40, 178, 108, "#F5E8C8", "#C68E35", 1.05, 9.0))
    lines.append(txt(673, 56, "Frozen Base Estimator X", "stage-hdr", "middle", "sans"))
    lines.append(rect(594, 65, 158, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(txt(673, 84.5, "PG &#x00B7; PRICE &#x00B7; MSCN &#x00B7; FJ", "sub", "middle"))
    lines.append(rect(594, 105, 158, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(txt(673, 124.5, "Zero Base Retrain / Intrusion", "sub", "middle"))

    lines.append(arrow(762, 94, 780, 94, "#1F2937", 1.2))

    lines.append(rect(780, 40, 180, 108, "#F5E8C8", "#C68E35", 1.05, 9.0))
    lines.append(txt(870, 56, "External Anchor", "stage-hdr", "middle", "sans"))
    lines.append(rect(790, 65, 160, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(
        '<text x="870" y="84.5" class="serif sub" text-anchor="middle">'
        'Scalar log &#x0177;<tspan dy="2" font-size="7">X</tspan><tspan dy="-2">(q) Override</tspan></text>'
    )
    lines.append(rect(790, 105, 160, 32, "#FFFFFF", "#1F2937", 0.95, 5.5))
    lines.append(
        '<text x="870" y="124.5" class="serif sub" text-anchor="middle">'
        '<tspan font-style="italic">a</tspan><tspan dy="2" font-size="7">X</tspan><tspan dy="-2">(q) + Local Band [lo, hi]</tspan></text>'
    )
    lines.append(txt(772, 162, f"Drop-in uplift &#x00B7; {pl_q95_w} Q95 &amp; {pl_gm_w} GM-Q wins vs. X", "foot", "middle"))

    # Convergence Bus
    lines.append(poly("324,172 324,196 360,196", "#1F2937", 1.25, mk="arr-k"))
    lines.append(poly("772,172 772,196 736,196", "#1F2937", 1.25, mk="arr-k"))
    lines.append(rect(362, 183, 372, 26, "#FFFFFF", "#1F2937", 1.15, 12.0))
    lines.append(
        '<text x="548" y="199.5" text-anchor="middle">'
        '<tspan class="sans stage-hdr">Unified Spine Interface: </tspan>'
        '<tspan class="serif hdr"><tspan font-style="italic">a</tspan>(q) &#x2208; '
        '{<tspan font-style="italic">a</tspan><tspan dy="2" font-size="7">cat</tspan><tspan dy="-2">, '
        '</tspan><tspan font-style="italic">a</tspan><tspan dy="2" font-size="7">X</tspan><tspan dy="-2">}, Band [lo, hi]</tspan></tspan></text>'
    )
    lines.append(arrow(548, 209, 548, 226, "#1F2937", 1.3))

    # (b) Shared Gating Core
    lines.append(rect(122, 226, 852, 238, "#EDF4E8", "#6A8D52", 1.35, 14.0))
    lines.append(
        txt(548, 451, "(b) Shared Unified Risk-Hedged Sparse Gating Core (Identical Architecture Across Both Spines)",
            "lane-b", "middle", "sans")
    )

    lines.append(rect(136, 240, 204, 188, "#DCEAD3", "#7FA065", 1.05, 10.0))
    lines.append(txt(238, 258, "Stage I: 44-d Feats &amp; 3 Experts", "stage-hdr", "middle", "sans"))
    lines.append(rect(146, 268, 184, 56, "#FFFFFF", "#1F2937", 0.95, 6.0))
    lines.append(txt(238, 290, "44-d Schema &amp; Stat Feats", "hdr", "middle"))
    lines.append(txt(238, 309, "22 Topology + 22 Stat &#x2192; Z &#x2208; &#x211D;&#x2074;&#x2074;", "sub", "middle"))
    lines.append(rect(146, 336, 184, 56, "#FFFFFF", "#1F2937", 0.95, 6.0))
    lines.append(txt(238, 358, "3 Cross-Fitted Experts", "hdr", "middle"))
    lines.append(txt(238, 377, "L (Huber) &#x00B7; T2 (L2) &#x00B7; N (MLP)", "sub", "middle"))
    lines.append(txt(238, 413, "5-Fold Template GroupKFold OOF", "foot", "middle"))

    lines.append(arrow(340, 326, 356, 326, "#1F2937", 1.25))

    lines.append(rect(356, 240, 174, 188, "#DCEAD3", "#7FA065", 1.05, 10.0))
    lines.append(txt(443, 258, "Stage II: Schema-RAG &amp; Trigger", "stage-hdr", "middle", "sans"))
    lines.append(rect(366, 270, 154, 50, "#FFFFFF", "#1F2937", 0.95, 6.0))
    lines.append(txt(443, 290, "Two-Level Schema-RAG", "hdr", "middle"))
    lines.append(
        '<text x="443" y="308" class="serif sub" text-anchor="middle">'
        'Z-kNN &#x2192; <tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">mem</tspan><tspan dy="-2">, '
        '</tspan><tspan font-style="italic">d</tspan><tspan dy="2" font-size="7">knn</tspan><tspan dy="-2">, '
        '</tspan><tspan font-style="italic">&#x03C3;</tspan><tspan dy="2" font-size="7">r</tspan></text>'
    )
    lines.append(arrow(443, 320, 443, 336, "#1F2937", 1.2))
    lines.append('<polygon points="443,336 513,370 443,404 373,370" fill="#FBF0D1" stroke="#1F2937" stroke-width="1.05"/>')
    lines.append(txt(443, 366, "OOD or", "hdr", "middle"))
    lines.append(
        '<text x="443" y="380" class="serif hdr" text-anchor="middle">'
        '<tspan font-style="italic">s</tspan>(q) &gt; <tspan font-style="italic">&#x03C4;</tspan><tspan dy="2" font-size="7">dis</tspan><tspan dy="-2">?</tspan></text>'
    )

    lines.append(rect(570, 240, 390, 188, "#DCEAD3", "#7FA065", 1.05, 10.0))
    lines.append(txt(765, 258, "Stage III: 2-Stage Sparse Router &amp; Guard", "stage-hdr", "middle", "sans"))

    lines.append(poly("513,370 540,370 540,288 582,288", "#1F2937", 1.25, mk="arr-k"))
    lines.append(txt(552, 281, "ID, &#x2264;&#x03C4;", "br", "middle"))
    lines.append(rect(582, 268, 356, 42, "#FFFFFF", "#1F2937", 0.95, 9.5))
    lines.append(txt(760, 285, f"Q1 Fast Consensus Path ({min(q1_vals):.0f}&#x2013;{max(q1_vals):.0f}%): Skip Neural Gate", "hdr", "middle"))
    lines.append(txt(760, 301, "Convex [L, T2, N] (w_fast &#x2208; &#x0394;&#x00B2;) &#x2192; Veto / [lo, hi]", "sub", "middle"))

    lines.append(arrow(513, 370, 582, 370, "#1F2937", 1.25))
    lines.append(txt(550, 383, "OOD / &gt;&#x03C4;", "br", "middle"))
    lines.append(rect(582, 320, 356, 80, "#FBF0D1", "#374151", 1.05, 9.0))
    lines.append(txt(760, 335, "Q2 Conditional Sparse Gate &amp; Drift Guard", "stage-hdr", "middle", "sans"))
    for cx, cw, ct1, ct2 in (
        (592, 160, "Q2 Hedge Gate", "56-d &#x2192; SiLU MLP &#x2192; 1.5-entmax"),
        (770, 158, "DriftMonitor &amp; Guard", "evidence_veto(W) &#x00B7; [lo, hi]"),
    ):
        lines.append(rect(cx, 344, cw, 46, "#FFFFFF", "#1F2937", 0.95, 5.5))
        lines.append(txt(cx + cw / 2.0, 363, ct1, "hdr", "middle"))
        lines.append(txt(cx + cw / 2.0, 379, ct2, "sub", "middle"))
    lines.append(arrow(752, 367, 770, 367, "#1F2937", 1.15))

    lines.append(txt(760, 415, "Optional Online Feedback: log y &#x2212; a(q) &#x2192; DriftMonitor(W=256) &amp; evidence_veto()", "fb", "middle"))

    lines.append(poly("938,289 950,289 950,326", "#1F2937", 1.2, mk=""))
    lines.append(poly("938,360 950,360 950,326", "#1F2937", 1.2, mk=""))
    lines.append(arrow(950, 326, 1010, 326, "#1F2937", 1.3))

    lines.append("</svg>")
    out = os.path.join(FIG_DIR, "fig1_architecture.svg")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# Fig. 2 & Fig. 3: Split Single-Column SVG Diagrams (No Outer Box, Original Style)
# ---------------------------------------------------------------------------
def _svg_diagram_helpers(marker_id: str, width_mm: str, height_mm: str, vw: int, vh: int):
    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}" height="{height_mm}" viewBox="0 0 {vw} {vh}">',
        "<defs>",
        "  <style>",
        '    .serif { font-family: "Times New Roman", "Liberation Serif", "DejaVu Serif", serif; fill: #1F2937; }',
        "    .hdr { font-size: 12.2px; font-weight: bold; fill: #111827; }",
        "    .sub { font-size: 10.8px; fill: #374151; }",
        "    .miss { font-size: 8.6px; fill: #374151; }",
        "    .tag-g { font-size: 10.6px; font-weight: bold; fill: #166534; }",
        "    .tag-a { font-size: 10.6px; font-weight: bold; fill: #92400E; }",
        "    .tag-r { font-size: 10.8px; font-weight: bold; fill: #991B1B; }",
        "  </style>",
        f'  <marker id="{marker_id}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">',
        '    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1F2937"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{vw}" height="{vh}" fill="#FFFFFF"/>',
    ]

    def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "#1F2937",
             sw: float = 1.15, rx: float = 10.0, dash: str = "") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'

    def txt(x: float, y: float, s: str, cls: str = "hdr", anc: str = "middle", fam: str = "serif") -> str:
        return f'<text x="{x}" y="{y}" class="{fam} {cls}" text-anchor="{anc}">{s}</text>'

    def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1F2937" stroke-width="1.3" marker-end="url(#{marker_id})"/>'

    return lines, rect, txt, arrow


def generate_fig2_oof_crossfit() -> str:
    """Single-column vertical SVG-first diagram of offline leak-free OOF cross-fitting & calibration."""
    lines, rect, txt, arrow = _svg_diagram_helpers("arr2a", "88mm", "54.0mm", 512, 314)

    lines.append(rect(20, 10, 472, 44, "#E5E9EE"))
    lines.append(txt(256, 29, "Canonical SQL Deduplication", "hdr"))
    lines.append(txt(256, 46, "Filter pool D_pool → zero pool–test overlap", "sub"))
    lines.append(arrow(256, 54, 256, 72))

    lines.append(rect(20, 72, 472, 44, "#CFE2F3"))
    lines.append(txt(256, 91, "5-Fold Template GroupKFold", "hdr"))
    lines.append(txt(256, 108, "Group folds by canonical template key t(q)", "sub"))
    lines.append(arrow(256, 116, 256, 134))

    lines.append(rect(20, 134, 472, 44, "#FFFFFF"))
    lines.append(txt(256, 153, "Cross-Fit Experts", "hdr"))
    lines.append(txt(256, 170, "L, T2, N over [Z, a(q)]", "sub"))
    lines.append(arrow(256, 178, 256, 196))

    lines.append(rect(20, 196, 472, 44, "#FFFFFF"))
    lines.append(txt(256, 215, "Unbiased OOF Preds", "hdr"))
    lines.append(txt(256, 232, "Spread s(q), τ_dis, w_fast", "sub"))
    lines.append(arrow(256, 240, 256, 258))

    lines.append(rect(20, 258, 472, 46, "#F6E4BE", "#B7791F"))
    lines.append(txt(256, 278, "Symmetric LOTO Gate Calibration", "hdr"))
    lines.append(txt(256, 296, "Mask same-template memory → extract d_ood &amp; train Q2", "sub"))

    lines.append("</svg>")
    out = os.path.join(FIG_DIR, "fig2_oof_crossfit.svg")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return out


def generate_fig3_schema_rag() -> str:
    """Single-column SVG-first diagram of two-level Schema-RAG (original boxes/colors, no outer box)."""
    lines, rect, txt, arrow = _svg_diagram_helpers("arr3a", "88mm", "43.3mm", 512, 252)

    lines.append(rect(10, 10, 492, 40, "#D2E4B8"))
    lines.append(txt(256, 35, "Query Context: Standardized Z ∈ ℝ⁴⁴ · Join Key · Template", "hdr"))
    lines.append(arrow(85, 50, 85, 66))

    lines.append(rect(10, 66, 150, 52, "#FFFFFF"))
    lines.append(txt(85, 87, "1. Exact Subgraph", "hdr"))
    lines.append(txt(85, 106, "I_cov=1, ×1.0", "tag-g"))
    lines.append(arrow(160, 92, 181, 92))
    lines.append(txt(170.5, 83, "miss", "miss"))

    lines.append(rect(181, 66, 150, 52, "#F6E4BE", "#B7791F"))
    lines.append(txt(256, 87, "2. Coarse Tables", "hdr"))
    lines.append(txt(256, 106, "I_degr=1, ×0.7", "tag-a"))
    lines.append(arrow(331, 92, 352, 92))
    lines.append(txt(341.5, 83, "miss", "miss"))

    lines.append(rect(352, 66, 150, 52, "#FEE2E2", "#B84A39"))
    lines.append(txt(427, 87, "3. Global Pool", "hdr"))
    lines.append(txt(427, 106, "I_cov=0, ×e⁻¹", "tag-r"))

    for sx in (85, 256, 427):
        lines.append(f'<line x1="{sx}" y1="118" x2="{sx}" y2="125" stroke="#1F2937" stroke-width="1.25"/>')
    lines.append('<line x1="85" y1="125" x2="427" y2="125" stroke="#1F2937" stroke-width="1.25"/>')
    lines.append(arrow(256, 125, 256, 134))

    lines.append(rect(10, 134, 492, 46, "#FFFFFF"))
    lines.append(txt(256, 154, "Top-k Kernel Aggregation (k = 8)", "hdr"))
    lines.append(txt(256, 172, "Distance kernel × sliding recency decay", "sub"))
    lines.append(arrow(142, 180, 142, 196))

    lines.append(rect(10, 196, 264, 46, "#CFE2F3", "#1B365D"))
    lines.append(txt(142, 216, "Reliability Context → Q2 Gate", "hdr"))
    lines.append(txt(142, 234, "[r_mem, log(1+d_knn), log(1+σ_r), flags]", "sub"))

    lines.append('<line x1="274" y1="219" x2="290" y2="219" stroke="#B84A39" stroke-width="1.2" stroke-dasharray="3,2"/>')
    lines.append(rect(290, 196, 212, 46, "#FEF2F2", "#B84A39", 1.25, 10.0, dash="5,3"))
    lines.append(txt(396, 216, "Context Only", "tag-r"))
    lines.append(txt(396, 234, "Never in simplex [a, L, T2, N]", "sub"))

    lines.append("</svg>")
    out = os.path.join(FIG_DIR, "fig3_schema_rag.svg")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# Fig. 2b (Fig. 3 in paper): Vertical Single-Column Router + Entmax + DriftMonitor (SVG)
# ---------------------------------------------------------------------------
def generate_fig2b_routing_gate_veto(evals: Dict[str, dict]) -> str:
    """Concise vertical single-column SVG diagram (334x470 px = 88.4mm column width 1:1)."""
    q1_vals = [100.0 * float(evals[k]["sparsity"]["q1_skip"]) for k in ("stats", "imdb", "ergastf1")]
    q2_z = [100.0 * float(evals[k]["sparsity"]["ge1_zero_q2"]) for k in ("stats", "imdb", "ergastf1")]

    # Exact 1:1 physical column width: 88.4mm (~3.48 in) => 342x472 CSS px (fonts at print 7.5-8.5 pt)
    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="88.4mm" height="122.0mm" viewBox="0 0 342 472">',
        "<defs>",
        "  <style>",
        '    .serif { font-family: "Times New Roman", "Liberation Serif", "DejaVu Serif", serif; fill: #1F2937; }',
        '    .sans { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }',
        "    .lane-a1 { font-size: 10.5px; font-weight: 700; fill: #16325C; }",
        "    .lane-b { font-size: 10.5px; font-weight: 700; fill: #224A1B; }",
        "    .lane-c { font-size: 10.5px; font-weight: 700; fill: #784405; }",
        "    .hdr { font-size: 9.6px; font-weight: bold; fill: #111827; }",
        "    .sub { font-size: 8.6px; fill: #374151; }",
        "    .navy { font-size: 9.0px; font-weight: bold; fill: #1B365D; }",
        "    .green { font-size: 9.0px; font-weight: bold; fill: #166534; }",
        "    .amber { font-size: 9.0px; font-weight: bold; fill: #92400E; }",
        "  </style>",
        '  <marker id="arr2bv" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">',
        '    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1F2937"/>',
        "  </marker>",
        '  <marker id="arr2bg" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">',
        '    <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#166534"/>',
        "  </marker>",
        "</defs>",
        '<rect x="0" y="0" width="342" height="472" fill="#FFFFFF"/>',
    ]

    def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "#1F2937",
             sw: float = 1.0, rx: float = 7.0) -> str:
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

    def txt(x: float, y: float, s: str, cls: str = "hdr", anc: str = "middle", fam: str = "serif") -> str:
        return f'<text x="{x}" y="{y}" class="{fam} {cls}" text-anchor="{anc}">{s}</text>'

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str = "#1F2937", dash: str = "", mk: str = "arr2bv") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.15"{da} marker-end="url(#{mk})"/>'

    def poly(pts: str, col: str = "#1F2937", dash: str = "", mk: str = "arr2bv") -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.15"{da} marker-end="url(#{mk})"/>'

    # Panel (a): Two-Stage Sparse Router (y=6..146)
    lines.append(rect(6, 6, 304, 138, "#EEF4FA", "#5B86B8", 1.25, 10.0))
    lines.append(txt(158, 22, "(a) Two-Stage Sparse Router", "lane-a1", "middle", "sans"))

    # Decision diamond on left (matching Panel c style) + explicit No/Yes arrows to Q1/Q2 paths
    lines.append('<polygon points="80,34 148,79 80,124 12,79" fill="#FBF0D1" stroke="#1F2937" stroke-width="1.0"/>')
    lines.append(txt(80, 71, "OOD or Disagree?", "hdr"))
    lines.append(txt(80, 83, "d_eff &gt; 2&#x00B7;d_ood", "sub"))
    lines.append(txt(80, 94, "or s(q) &gt; &#x03C4;_dis", "sub"))
    lines.append(arrow(109, 53, 176, 53, col="#166534", mk="arr2bg"))
    lines.append(txt(146, 48, "No", "green"))
    lines.append(arrow(109, 105, 176, 105))
    lines.append(txt(146, 117, "Yes", "amber"))

    # Top-right Q1 Fast Consensus (clean bypass along right gutter), Bottom-right Q2 Path (straight down into Panel b)
    lines.append(rect(176, 32, 124, 42, "#FFFFFF", "#6A8D52"))
    lines.append(txt(238, 49, f"Q1 Fast ({min(q1_vals):.0f}&#x2013;{max(q1_vals):.0f}%)", "green"))
    lines.append(txt(238, 63, "w_fast^T [L, T2, N]", "sub"))

    lines.append(rect(176, 84, 124, 42, "#F6E4BE", "#B7791F"))
    lines.append(txt(238, 101, "Q2 Path &#x2192; Gate", "amber"))
    lines.append(txt(238, 115, "Invoke 56-d 1.5-Entmax", "sub"))

    # Panel (b): Q2 1.5-Entmax Gate (y=156..298)
    lines.append(rect(6, 156, 304, 142, "#EDF4E8", "#6A8D52", 1.25, 10.0))
    lines.append(txt(180, 173, "(b) Q2 Conditional 1.5-Entmax Gate", "lane-b", "middle", "sans"))

    lines.append(rect(18, 184, 132, 42, "#D2E4B8"))
    lines.append(txt(84, 202, "Context x_g &#x2208; &#x211D;&#x2075;&#x2076;", "hdr"))
    lines.append(txt(84, 216, "[Z, a, d_{L,T2,N}, RAG, s]", "sub"))

    lines.append(arrow(150, 205, 166, 205))

    lines.append(rect(166, 184, 132, 42, "#CFE2F3"))
    lines.append(txt(232, 202, "SiLU MLP", "hdr"))
    lines.append(txt(232, 216, "56 &#x2192; 64 &#x2192; 32 &#x2192; 4", "sub"))

    lines.append(arrow(232, 226, 232, 244))

    lines.append(rect(166, 244, 132, 44, "#FFFFFF", "#1B365D"))
    lines.append(txt(232, 261, "1.5-Entmax (z / T)", "hdr"))
    lines.append(txt(232, 276, f"&#x2265;1 zero on {min(q2_z):.0f}&#x2013;{max(q2_z):.0f}% Q2", "navy"))

    lines.append(arrow(166, 266, 150, 266))

    lines.append(rect(18, 244, 132, 44, "#F6E4BE", "#B7791F"))
    lines.append(txt(84, 261, "Log-Space Fusion", "hdr"))
    lines.append(txt(84, 276, "&#x03A3; w_e c_e (w &#x2208; &#x0394;&#x00B3;)", "sub"))

    # Panel (c): Online DriftMonitor & Clamp (y=310..466)
    lines.append(rect(6, 310, 304, 156, "#FCF5E5", "#B7791F", 1.25, 10.0))
    lines.append(txt(218, 326, "(c) Online DriftMonitor &amp; Clamp", "lane-c", "middle", "sans"))

    lines.append(rect(18, 336, 138, 46, "#FFFFFF"))
    lines.append(txt(87, 355, "evidence_veto(&#x03B4;)", "hdr"))
    lines.append(txt(87, 370, "L&#x2265;1: &#x00B1;(|r&#x0304;|+0.5) ; L0: &#x00B1;&#x03C4;_v", "sub"))

    lines.append(rect(176, 336, 124, 46, "#DAE6F2", "#1B365D"))
    lines.append(txt(238, 355, "Clamp [lo, hi]", "navy"))
    lines.append(txt(238, 370, "&#x2192; &#x0177;_HedgeCE", "hdr"))

    lines.append(rect(18, 408, 138, 46, "#FFFFFF"))
    lines.append(txt(87, 427, "Feedback (W = 256)", "hdr"))
    lines.append(txt(87, 441, "r_t = log y_t &#x2212; a(q_t)", "sub"))

    lines.append('<polygon points="238,404 300,431 238,458 176,431" fill="#FBF0D1" stroke="#1F2937" stroke-width="1.0"/>')
    lines.append(txt(238, 428, "Drift?", "hdr"))
    lines.append(txt(238, 441, "|r&#x0304;|&#x2265;.25, c&#x2265;.70", "sub"))

    # Draw ALL inter-panel & Panel-(c) flow arrows LAST so zero arrowheads are ever occluded
    lines.append(poly("238,126 238,149 48,149 48,184"))
    lines.append(arrow(84, 288, 84, 336))
    lines.append(txt(66, 305, "&#x0177;_log", "navy"))

    lines.append(poly("300,53 322,53 322,303 122,303 122,336", col="#166534", dash="4,2.5", mk="arr2bg"))
    lines.append('<text x="333" y="178" class="serif green" text-anchor="middle" transform="rotate(90 333 178)">Q1 skips MLP &#x2192;</text>')

    lines.append(arrow(156, 359, 176, 359))
    lines.append(arrow(156, 431, 176, 431))
    lines.append(poly("238,404 238,393 87,393 87,382", col="#B7791F", dash="3,2"))
    lines.append(txt(192, 390, "Regime (Yes: L&#x2265;1 / No: L0)", "amber"))

    lines.append("</svg>")
    out = os.path.join(FIG_DIR, "fig2b_routing_gate_veto.svg")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# Fig. 4: 12-Config Plug-In Enhancement Dumbbell Chart (GM-Q & Δlog Q)
# ---------------------------------------------------------------------------
def generate_fig4_plugin_dumbbell(plugin_rep: dict) -> str:
    plt.rcParams.update(RC_STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 2.55))

    datasets = [("stats", "STATS"), ("imdb", "IMDB"), ("ergastf1", "ERGAST-F1")]
    base_order = ["PG", "PRICE", "MSCN", "FactorJoin"]
    by_key = {(r["dataset"], r["base_display"]): r for r in plugin_rep["rows"]}

    for idx, (ax, (ds, title)) in enumerate(zip(axes, datasets)):
        y = np.arange(len(base_order))
        self_gm = float(by_key[(ds, "PG")]["self_ref"]["q_gmean"])
        ax.axvline(self_gm, color=PALETTE["v9_nofb"], linestyle="--", linewidth=0.95, zorder=2)

        all_vals = [self_gm]
        for yi, base in enumerate(base_order):
            r = by_key[(ds, base)]
            xv = float(r["base_X"]["q_gmean"])
            pv = float(r["plugin"]["q_gmean"])
            all_vals.extend([xv, pv])

            lo, hi = min(xv, pv), max(xv, pv)
            ax.plot([xv, pv], [yi, yi], color=PALETTE["v9_nofb"], linewidth=1.6, zorder=3)
            ax.scatter([xv], [yi], marker="s", s=32, facecolor=PALETTE["pg"], edgecolor="#374151", linewidth=0.6, zorder=4)
            ax.scatter([pv], [yi], marker="o", s=38, facecolor=PALETTE["v9"], edgecolor="#0D1E36", linewidth=0.7, zorder=5)

            delta_lm = float(r["sig_vs_X"]["log_mae"]["delta"])
            ph = float(r["sig_vs_X"]["log_mae"]["p_holm"])
            stars = "††" if (delta_lm < 0 and ph < 0.01) else ("†" if (delta_lm < 0 and ph < 0.05) else "")
            d_txt = f"{delta_lm:+.2f}{stars}"
            mid_x = 0.5 * (lo + hi)
            if abs(mid_x - self_gm) < 0.52:
                mid_x = max(mid_x, self_gm + 0.55) if hi >= self_gm - 0.1 else min(mid_x, self_gm - 0.55)
            ax.text(
                mid_x, yi + 0.24, d_txt, ha="center", va="bottom", fontsize=6.2,
                color=PALETTE["v9"] if delta_lm < 0 else PALETTE["muted"],
                fontweight="bold" if delta_lm < 0 else "normal",
            )

        xmin = min(all_vals)
        xmax = max(all_vals)
        span = max(xmax - xmin, 1.0)
        ax.set_xlim(max(1.0, xmin - 0.18 * span), xmax + 0.20 * span)
        ax.set_ylim(-0.55, 4.08)
        ax.set_yticks(y)
        ax.set_yticklabels(base_order if idx == 0 else [], fontsize=7.5)
        ax.text(
            self_gm + 0.04 * span, 3.68, f"Self {self_gm:.2f}", fontsize=6.2,
            color=PALETTE["v9_nofb"], fontweight="bold", va="bottom", ha="left",
        )
        ax.set_xlabel(r"Geometric Mean Q-error ($\mathrm{GM\text{-}Q}$)$\;\downarrow$", fontsize=8.0)
        ax.grid(axis="y", visible=False)
        _panel_tag(ax, f"({chr(97 + idx)}) {title}", x=0.0, y=1.04)

    handles = [
        Line2D([0], [0], marker="s", markersize=5.2, linestyle="none", markerfacecolor=PALETTE["pg"], markeredgecolor="#374151", label="Base Estimator X"),
        Line2D([0], [0], marker="o", markersize=5.8, linestyle="none", markerfacecolor=PALETTE["v9"], markeredgecolor="#0D1E36",
               label=f"{MODEL_NAME}@X ({plugin_rep['wins_log_mae_vs_X']} GM-Q, {plugin_rep['wins_q95_vs_X']} Q95 vs X)"),
        Line2D([0], [0], color=PALETTE["v9_nofb"], linestyle="--", linewidth=1.0, label=f"Standalone {MODEL_NAME}"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=3, columnspacing=1.2, handlelength=1.4, fontsize=6.8)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.78, bottom=0.17, wspace=0.12)
    out = os.path.join(FIG_DIR, "fig4_plugin_dumbbell.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig4_plugin_dumbbell.pdf"), format="pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Fig. 5: 24-Tier SQL Drift (log10 Q95 & Δlog10 Q95 Heatmap)
# ---------------------------------------------------------------------------
def _abbrev_tier(t: str) -> str:
    if t.startswith("table__"):
        return "T" + t.split("__", 1)[1].split("_")[1]
    if t.startswith("column__"):
        return "C" + t.split("__", 1)[1].split("_")[1]
    if t.startswith("value__"):
        parts = t.split("_")
        return f"V{parts[-2]}-{parts[-1]}"
    if "small" in t:
        return "L-sm"
    return "L-lg"


def generate_fig5_drift_24tiers(drift_rep: dict) -> str:
    plt.rcParams.update(RC_STYLE)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(DOUBLE_COL_W, 4.25), gridspec_kw={"height_ratios": [1.10, 1.15]}
    )

    agg = drift_rep["summary"]
    rows = drift_rep["rows"]
    fams = [("value", "Value [8]"), ("table", "Table [5]"), ("column", "Column [9]"),
            ("label", "Label [2]"), ("overall", "Overall [24]")]

    arms = [
        ("PostgreSQL", "pg", PALETTE["pg"], ""),
        ("PRICE", "price", PALETTE["L"], ""),
        ("MSCN", "mscn", PALETTE["mscn"], ""),
        ("FactorJoin", "factorjoin", PALETTE["fj"], ""),
        (f"{MODEL_NAME} (w/ FB)", "self_fb", PALETTE["v9"], ""),
    ]

    xg = np.arange(len(fams))
    bw = 0.165
    max_top = 0.0
    for idx, (lbl, mkey, col, hatch) in enumerate(arms):
        vals, meds = [], []
        for fkey, _ in fams:
            sub = rows if fkey == "overall" else [r for r in rows if r["family"] == fkey]
            vals.append(float(np.mean([math.log10(max(float(r[mkey]["q_p95"]), 1.0)) for r in sub])))
            meds.append(float(np.mean([math.log10(max(float(r[mkey]["q_p50"]), 1.0)) for r in sub])))
        pos = xg + (idx - 2.0) * bw
        is_ours = lbl.startswith(MODEL_NAME)
        ax1.bar(pos, vals, width=bw * 0.90, color=col, hatch=hatch,
                edgecolor="#0D1E36" if is_ours else "#374151",
                linewidth=0.85 if is_ours else 0.45, label=lbl, zorder=3)
        ax1.scatter(pos, meds, marker="D", s=9.5, facecolor="#FFFFFF", edgecolor="#1A1A1A",
                    linewidth=0.6, zorder=5)
        for p, v, m in zip(pos, vals, meds):
            top_y = max(v, m)
            max_top = max(max_top, top_y)
            ax1.text(p, top_y + 0.08, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=5.5, color=PALETTE["ink"], fontweight="bold" if is_ours else "normal")

    h_b, l_b = ax1.get_legend_handles_labels()
    h_b.append(Line2D([0], [0], marker="D", markersize=3.8, linestyle="none",
                      markerfacecolor="#FFFFFF", markeredgecolor="#1A1A1A", markeredgewidth=0.65,
                      label="Mean $\\log_{10} Q_{50}$"))
    l_b.append("Mean $\\log_{10} Q_{50}$")
    ax1.legend(handles=h_b, labels=l_b, loc="upper center", bbox_to_anchor=(0.50, 1.18),
               ncol=6, columnspacing=0.65, handlelength=1.05, fontsize=6.4)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([f[1] for f in fams], fontsize=7.8)
    ax1.set_ylim(0, max(5.2, max_top + 0.72))
    ax1.set_ylabel(r"Mean $\log_{10}(Q_{95})\;\downarrow$", fontsize=8.3)
    _panel_tag(ax1, f"(a) Drift Family Tail Error & Median (47,200 Queries; Standalone {MODEL_NAME})", x=0.0, y=1.18)

    # Panel (b): 4 x 24 Diverging Heatmap Strip (log10 Q95(ours) - log10 Q95(baseline))
    mat = np.zeros((4, len(rows)))
    for j, r in enumerate(rows):
        h = math.log10(max(float(r["self_fb"]["q_p95"]), 1.0))
        mat[0, j] = h - math.log10(max(float(r["pg"]["q_p95"]), 1.0))
        mat[1, j] = h - math.log10(max(float(r["price"]["q_p95"]), 1.0))
        mat[2, j] = h - math.log10(max(float(r["mscn"]["q_p95"]), 1.0))
        mat[3, j] = h - math.log10(max(float(r["factorjoin"]["q_p95"]), 1.0))

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=0.7)
    ax2.imshow(mat, cmap=DIVERGING_CMAP, norm=norm, aspect="auto")
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.55)
        s.set_color("#9CA3AF")

    for i in range(4):
        for j in range(len(rows)):
            val = mat[i, j]
            if val > 1e-6:
                tcol = "#FFFFFF" if val > 0.30 else "#7F1D1D"
                ax2.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0,
                                                 fill=False, edgecolor="#7F1D1D", linewidth=1.0, zorder=5))
                s_val = f"+{val:.1f}"
            else:
                tcol = "#FFFFFF" if val < -1.35 else PALETTE["ink"]
                s_val = f"{val:.1f}"
            ax2.text(j, i, s_val, ha="center", va="center", fontsize=5.2,
                     fontweight="bold" if val > 1e-6 else "normal", color=tcol)

    for sep, sname, cx in ((4.5, "Table [5]", 2.0), (13.5, "Column [9]", 9.0), (21.5, "Value [8]", 17.5)):
        ax2.axvline(sep, color="#FFFFFF", linewidth=1.8, zorder=4)
        ax2.text(cx, -0.62, sname, ha="center", va="bottom", fontsize=6.6, color=PALETTE["muted"], style="italic")
    ax2.text(22.5, -0.62, "Label", ha="center", va="bottom", fontsize=6.6, color=PALETTE["muted"], style="italic")

    w_ov = agg["overall"]["self_fb_wins_q95"]
    row_labels = [
        f"vs PostgreSQL [{w_ov['pg']}]",
        f"vs PRICE [{w_ov['price']}]",
        f"vs MSCN [{w_ov['mscn']}]",
        f"vs FactorJoin [{w_ov['factorjoin']}]",
    ]
    ax2.set_yticks(np.arange(4))
    ax2.set_yticklabels(row_labels, fontsize=6.9)
    ax2.get_yticklabels()[1].set_fontweight("bold")
    ax2.get_yticklabels()[1].set_color(PALETTE["v9"])
    ax2.set_xticks(np.arange(len(rows)))
    ax2.set_xticklabels([_abbrev_tier(r["tier"]) for r in rows], rotation=40, ha="right", fontsize=6.5)
    _panel_tag(ax2, rf"(b) 24-Tier Tail Margin $\Delta\log_{{10}} Q_{{95}}$ of {MODEL_NAME} (w/ FB) (Blue $\leq 0$ Wins; Red $> 0$ Worse)",
               x=0.0, y=1.15)

    cax = fig.add_axes([0.24, 0.04, 0.56, 0.026])
    sm = plt.cm.ScalarMappable(cmap=DIVERGING_CMAP, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-2.5, -1.5, -0.5, 0.0, 0.35, 0.7])
    cb.set_ticklabels(["-2.5", "-1.5", "-0.5", "0.0 (Tie)", "+0.35", "+0.70 (Base Wins)"])
    cb.ax.tick_params(labelsize=6.2, length=2.2)
    cb.outline.set_linewidth(0.5)

    fig.subplots_adjust(left=0.20, right=0.985, top=0.89, bottom=0.165, hspace=0.45)
    out = os.path.join(FIG_DIR, "fig5_drift_24tiers.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig5_drift_24tiers.pdf"), format="pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Fig. 6: Vertical Single-Column Weight Allocation & Two-Level Sparsity
# ---------------------------------------------------------------------------
def generate_fig6_weights_and_sparsity(evals: Dict[str, dict]) -> str:
    """Vertical stacked (a) top / (b) bottom single-column figure."""
    plt.rcParams.update(RC_STYLE)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COL_W, 3.12), gridspec_kw={"height_ratios": [1.0, 1.05]})

    db_runs = [("ergastf1", "ERGAST-F1"), ("imdb", "IMDB"), ("stats", "STATS")]
    y = np.arange(len(db_runs))

    # Panel (a): Learned weight allocation
    comps = [
        ("anchor", "Spine", PALETTE["anc"]),
        ("L", "Expert L", PALETTE["L"]),
        ("T2", "Expert T2", PALETTE["v9_nofb"]),
        ("N", "Expert N", PALETTE["N"]),
    ]
    left = np.zeros(len(db_runs))
    for ck, clbl, ccol in comps:
        widths = np.array([100.0 * float(evals[rk]["mean_weights"][ck]) for rk, _ in db_runs])
        ax1.barh(y, widths, left=left, height=0.52, color=ccol, edgecolor="#374151",
                 linewidth=0.5, label=clbl, zorder=3)
        for j, wv in enumerate(widths):
            if wv >= 8.0:
                ax1.text(left[j] + wv / 2.0, y[j], f"{wv:.0f}%",
                         ha="center", va="center", fontsize=6.4, fontweight="bold", color="#111827", zorder=5)
        left += widths

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in db_runs], fontsize=7.3)
    ax1.set_xlim(0, 102)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.0)
    ax1.set_xlabel("Learned Weight Allocation (%)", fontsize=7.5, labelpad=2.0)
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=4,
               columnspacing=0.55, handlelength=0.9, fontsize=6.2)
    _panel_tag(ax1, "(a) Learned Heterogeneous Weights", x=0.0, y=1.25)

    # Panel (b): Two-Level Sparsity (% Q2 >=1 exact zero & % Q1 fast skip)
    bh = 0.30
    cand_z = [100.0 * float(evals[rk]["sparsity"]["ge1_zero_q2"]) for rk, _ in db_runs]
    q1_skp = [100.0 * float(evals[rk]["sparsity"]["q1_skip"]) for rk, _ in db_runs]
    act_n = [float(evals[rk]["sparsity"]["active_q2"]) for rk, _ in db_runs]

    ax2.barh(y + bh / 2, cand_z, height=bh, color=PALETTE["v9"], edgecolor="#0D1E36",
             linewidth=0.55, label=r"Q2 $\geq 1$ zero (1.5-entmax)", zorder=3)
    ax2.barh(y - bh / 2, q1_skp, height=bh, color=PALETTE["eq"], edgecolor="#5B3C0F",
             linewidth=0.55, label="Q1 skip (consensus)", zorder=3)

    for j in range(len(db_runs)):
        ax2.text(cand_z[j] + 1.5, y[j] + bh / 2, f"{cand_z[j]:.1f}% ({act_n[j]:.2f}/4)",
                 va="center", ha="left", fontsize=6.0, color=PALETTE["v9"], fontweight="bold")
        ax2.text(q1_skp[j] + 1.5, y[j] - bh / 2, f"{q1_skp[j]:.1f}%",
                 va="center", ha="left", fontsize=6.0, color="#5B3C0F", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in db_runs], fontsize=7.3)
    ax2.set_xlim(0, 148)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.0)
    ax2.set_xlabel("Two-Level Sparsity Share (%)", fontsize=7.5, labelpad=2.0)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.22), ncol=2,
               columnspacing=0.60, handlelength=0.95, fontsize=6.1)
    _panel_tag(ax2, "(b) Two-Level Sparsity Metrics", x=0.0, y=1.23)

    fig.subplots_adjust(left=0.215, right=0.98, top=0.86, bottom=0.115, hspace=0.92)
    out = os.path.join(FIG_DIR, "fig6_weights_and_sparsity.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig6_weights_and_sparsity.pdf"), format="pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Fig. 7: Static (Δlog Q) & 24-Tier SQL Drift (+FB, Δlog Q95) Ablations
# ---------------------------------------------------------------------------
def generate_fig7_ablation_static_drift(
    ablations: Dict[str, dict],
    drift_st: dict,
    drift_pl: dict,
) -> str:
    """Side-by-side real static (Δlog Q) & 24-tier drift (+FB, Δlog Q95) ablations."""
    plt.rcParams.update(RC_STYLE)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_W, 2.85), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    order = [
        ("experts_equal", "Equal-3"),
        ("memory_zscore_off", "w/o RAG Z-Scoring"),
        ("no_memory", "w/o Schema-RAG"),
        ("softmax_gate", "w/ Dense Softmax (a=1)"),
        ("no_scheduler", "w/o Router & Veto"),
        ("t2_only", "Single Expert T2"),
        ("l_only", "Single Expert L"),
        ("n_only", "Single Expert N"),
        ("anchor_only", "Spine Only (Cat. / PG)"),
        ("memory_only", "RAG-as-Candidate Only"),
    ]
    ds_bars = [
        ("stats", "STATS", 0.25, PALETTE["v9"]),
        ("imdb", "IMDB", 0.0, PALETTE["eq"]),
        ("ergastf1", "ERGAST-F1", -0.25, PALETTE["L"]),
    ]

    y = np.arange(len(order))[::-1].astype(np.float64)
    ax1.axvline(0.0, color=PALETTE["ink"], linestyle="-", linewidth=0.85, zorder=4)

    all_deltas = []
    for ds_key, ds_lbl, y_off, col in ds_bars:
        sig = ablations[ds_key]["significance_vs_full"]
        deltas = [float(sig[k]["log_mae"]["delta"]) for k, _ in order]
        all_deltas.extend(deltas)
        ax1.barh(
            y + y_off, deltas, height=0.23, color=col,
            edgecolor="#1F2937", linewidth=0.4, label=ds_lbl, zorder=3,
        )
        for idx, (k, _) in enumerate(order):
            d = deltas[idx]
            ph = float(sig[k]["p_holm_log_mae"])
            if d > 0 and ph < 0.05:
                if d > 0.45:
                    ax1.text(d - 0.02, y[idx] + y_off, f"+{d:.2f}‡",
                             va="center", ha="right", fontsize=5.2, color="#FFFFFF", fontweight="bold", zorder=5)
                else:
                    ax1.text(d + 0.015, y[idx] + y_off, f"+{d:.2f}‡",
                             va="center", ha="left", fontsize=5.2, color="#7F1D1D", fontweight="bold")

    min_d, max_d = min(all_deltas), max(all_deltas)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax1.set_xlim(min(-0.14, min_d - 0.08), max(1.15, max_d + 0.16))
    ax1.set_xlabel(r"Static $\Delta\log Q$ vs Full ($\ddagger$ $p_{\mathrm{Holm}}{<}0.05$) $\downarrow$", fontsize=7.9)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.12), ncol=3,
               columnspacing=0.8, handlelength=1.1, fontsize=6.7)
    _panel_tag(ax1, "(a) 3-Dataset Static Ablation", x=0.0, y=1.12)

    drift_order = [
        ("experts_equal", "Equal-3"),
        ("memory_zscore_off", "w/o RAG Z-Scoring"),
        ("no_memory", "w/o Schema-RAG"),
        ("softmax_gate", "w/ Dense Softmax (a=1)"),
        ("no_veto", "w/o Online Veto"),
        ("t2_only", "Single Expert T2"),
        ("l_only", "Single Expert L"),
        ("n_only", "Single Expert N"),
        ("anchor_only", "Spine Only (Cat. / PG)"),
        ("memory_only", "RAG-as-Candidate Only"),
    ]
    y_dr = np.arange(len(drift_order))[::-1].astype(np.float64)
    ax2.axvline(0.0, color=PALETTE["ink"], linestyle="-", linewidth=0.85, zorder=4)

    def _mean_log_q95(v_dict: dict) -> float:
        return float(np.mean([math.log(max(float(t["q_p95"]), 1.0)) for t in v_dict["tiers"]]))

    st_fb = drift_st["modes"]["with_fb"]
    pl_fb = drift_pl["modes"]["with_fb"]
    st_full_lq95 = _mean_log_q95(st_fb["variants"]["full"])
    pl_full_lq95 = _mean_log_q95(pl_fb["variants"]["full"])
    st_deltas = [_mean_log_q95(st_fb["variants"][k]) - st_full_lq95 for k, _ in drift_order]
    pl_deltas = [_mean_log_q95(pl_fb["variants"][k]) - pl_full_lq95 for k, _ in drift_order]

    bh = 0.34
    ax2.barh(y_dr + bh / 2, st_deltas, height=bh, color=PALETTE["v9_nofb"], edgecolor="#1F2937",
             linewidth=0.45, label=f"Standalone {MODEL_NAME} (w/ FB)", zorder=3)
    ax2.barh(y_dr - bh / 2, pl_deltas, height=bh, color=PALETTE["eq_soft"], edgecolor="#1F2937",
             linewidth=0.45, label=f"Planner {MODEL_NAME}@PG (w/ FB)", zorder=3)

    for idx, (k, _) in enumerate(drift_order):
        ds_val = st_deltas[idx]
        dp_val = pl_deltas[idx]
        w_pg_pl = int(pl_fb["variants"][k]["families"]["overall"]["wins_q95_vs_pg"])
        w_anc_st = int(st_fb["variants"][k]["families"]["overall"]["wins_q95_vs_pg"])
        if abs(ds_val) > 0.16:
            ha_s = "right" if ds_val > 0.90 else ("left" if ds_val >= 0 else "right")
            x_s = (ds_val - 0.04 if ds_val > 0.90 else (ds_val + 0.04 if ds_val >= 0 else ds_val - 0.04))
            c_s = "#FFFFFF" if ds_val > 0.90 else PALETTE["v9"]
            extra_st = f" ({w_anc_st}/24 PG)" if k == "no_veto" else ""
            ax2.text(x_s, y_dr[idx] + bh / 2, f"{ds_val:+.2f}{extra_st}", va="center", ha=ha_s,
                     fontsize=5.2, color=c_s, fontweight="bold")
        if k in ("no_veto", "t2_only", "l_only", "n_only", "anchor_only", "memory_only", "experts_equal"):
            ha_p = "right" if dp_val > 1.25 else ("left" if dp_val >= 0 else "right")
            x_p = (dp_val - 0.04 if dp_val > 1.25 else (dp_val + 0.04 if dp_val >= 0 else dp_val - 0.04))
            c_p = "#FFFFFF" if dp_val > 1.25 else ("#7F1D1D" if w_pg_pl < 22 else PALETTE["muted"])
            lbl_p = f"{dp_val:+.2f} ({w_pg_pl}/24)" if w_pg_pl < 22 else f"{dp_val:+.2f}"
            ax2.text(x_p, y_dr[idx] - bh / 2, lbl_p, va="center", ha=ha_p,
                     fontsize=5.1, color=c_p, fontweight="bold" if w_pg_pl < 22 else "normal")

    ax2.set_yticks(y_dr)
    ax2.set_yticklabels(["" for _ in drift_order])
    ax2.set_xlim(min(-1.18, min(st_deltas + pl_deltas) - 0.65), max(2.55, max(st_deltas + pl_deltas) + 0.25))
    ax2.set_xlabel(r"24-Tier Drift $\Delta\log Q_{95}$ vs Full (w/ FB) $\downarrow$", fontsize=7.9)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.12), ncol=2,
               columnspacing=0.65, handlelength=1.0, fontsize=6.4)
    _panel_tag(ax2, "(b) 24-Tier Drift Ablation (w/ FB; 47,200 SQLs)", x=0.0, y=1.12)

    fig.subplots_adjust(left=0.205, right=0.985, top=0.82, bottom=0.14, wspace=0.07)
    out = os.path.join(FIG_DIR, "fig7_ablation_static_drift.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig7_ablation_static_drift.pdf"), format="pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Fig. 8: Warm Single-Query CPU Stage Breakdown & Lat. P50-P99 Quantiles
# ---------------------------------------------------------------------------
def generate_fig8_latency_profile(evals: Dict[str, dict]) -> str:
    """Double-column warm CPU latency stage breakdown + P50-P99 quantiles."""
    plt.rcParams.update(RC_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.22), gridspec_kw={"width_ratios": [1.0, 1.12]})

    ordered_p = [load_latency_profile(k) for k in ("stats", "imdb", "ergastf1")]
    y2 = np.arange(len(ordered_p))[::-1]
    parts = [
        ("Anchor+Feats", lambda p: p["feat_total_us"] / 1000.0, PALETTE["T2"]),
        ("3 Experts", lambda p: (p["L_us"] + p["T2_us"] + p["N_us"]) / 1000.0, PALETTE["L"]),
        ("Schema-RAG", lambda p: p["memory_us"] / 1000.0, PALETTE["eq"]),
        ("Gate+Disp.", lambda p: max(float(p.get("mean_ms", p["predict_one_ms"])) - (p["feat_total_us"] + p["L_us"] + p["T2_us"] + p["N_us"] + p["memory_us"]) / 1000.0, 0.0), PALETTE["v9"]),
    ]

    left = np.zeros(len(ordered_p))
    for lbl, fn, col in parts:
        w = np.array([fn(p) for p in ordered_p])
        ax1.barh(y2, w, left=left, height=0.46, color=col, edgecolor="#374151", linewidth=0.45, label=lbl, zorder=3)
        for idx, wi in enumerate(w):
            if wi >= 0.08:
                tcol = "#FFFFFF" if col == PALETTE["v9"] else PALETTE["ink"]
                ax1.text(left[idx] + wi / 2.0, y2[idx], f"{wi:.2f}", va="center", ha="center",
                         fontsize=6.1, color=tcol, fontweight="bold", zorder=5)
        left += w

    for idx, p in enumerate(ordered_p):
        mean_ms = float(p.get("mean_ms", p["predict_one_ms"]))
        ax1.text(left[idx] + 0.02, y2[idx], f"Mean {mean_ms:.3f} ms", va="center", ha="left",
                 fontsize=6.8, color=PALETTE["ink"], fontweight="bold")

    ax1.set_yticks(y2)
    ax1.set_yticklabels([p["dataset"] for p in ordered_p], fontsize=7.8)
    ax1.set_xlim(0.0, 1.08)
    ax1.set_ylim(-0.55, 2.65)
    ax1.set_xlabel("Mean Stage CPU Latency (ms)", fontsize=8.0)
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.46, 1.18), ncol=4, columnspacing=0.55,
               handlelength=0.9, fontsize=6.4)
    _panel_tag(ax1, "(a) Four-Stage CPU Time Breakdown", x=0.0, y=1.19)

    for idx, (k, p) in enumerate(zip(("stats", "imdb", "ergastf1"), ordered_p)):
        mean_ms = float(p.get("mean_ms", p["predict_one_ms"]))
        p50 = float(p.get("p50_ms", mean_ms))
        p90 = float(p.get("p90_ms", mean_ms))
        p95 = float(p.get("p95_ms", mean_ms))
        p99 = float(p.get("p99_ms", mean_ms))
        ax2.plot([p50, p99], [y2[idx], y2[idx]], color=PALETTE["v9"], linewidth=2.2, zorder=3)
        ax2.scatter([p50], [y2[idx]], marker="o", s=34, facecolor="#FFFFFF", edgecolor=PALETTE["v9"],
                    linewidth=1.4, label="Lat. P50" if idx == 0 else None, zorder=5)
        ax2.scatter([p90], [y2[idx]], marker="|", s=55, color=PALETTE["eq"], linewidth=1.6,
                    label="Lat. P90" if idx == 0 else None, zorder=5)
        ax2.scatter([p95], [y2[idx]], marker="s", s=18, facecolor=PALETTE["L"], edgecolor="#111827",
                    linewidth=0.6, label="Lat. P95" if idx == 0 else None, zorder=5)
        ax2.scatter([p99], [y2[idx]], marker="D", s=26, facecolor=PALETTE["warn"], edgecolor="#111827",
                    linewidth=0.7, label="Lat. P99" if idx == 0 else None, zorder=5)
        ax2.text(
            p50 - 0.022, y2[idx],
            f"{p50:.2f}",
            va="center", ha="right", fontsize=6.4, color=PALETTE["v9"], fontweight="bold",
        )
        ax2.text(
            p99 + 0.020, y2[idx],
            f"{p99:.2f}",
            va="center", ha="left", fontsize=6.4, color=PALETTE["ink"], fontweight="bold",
        )

    ax2.axvline(1.00, color=PALETTE["warn"], linestyle="--", linewidth=1.1, zorder=2)
    ax2.text(1.015, 2.42, "1.0 ms ref.", fontsize=6.6, color=PALETTE["warn"], fontweight="bold", ha="left")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(["" for _ in ordered_p])
    ax2.set_xlim(0.38, 1.44)
    ax2.set_ylim(-0.55, 2.65)
    ax2.set_xlabel("End-to-End predict_one Latency (ms)", fontsize=8.0)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=4, columnspacing=0.65,
               handlelength=1.1, fontsize=6.4)
    _panel_tag(ax2, "(b) Latency Quantiles (Lat. P50–P99)", x=0.0, y=1.19)

    fig.subplots_adjust(left=0.11, right=0.985, top=0.76, bottom=0.22, wspace=0.09)
    out = os.path.join(FIG_DIR, "fig8_latency_profile.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig8_latency_profile.pdf"), format="pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Fig. 9: Vertical Single-Column PostgreSQL Tail Plan-Error & IMDB Subplan Audit
# ---------------------------------------------------------------------------
def generate_fig9_perror_diagnostic(
    perror_reps: Dict[str, dict],
    imdb_sp: dict,
    imdb_sc: dict,
) -> str:
    """Vertical stacked (a) top / (b) bottom single-column P-error diagnostic with 100% live annotations."""
    plt.rcParams.update(RC_STYLE)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COL_W, 5.10), gridspec_kw={"height_ratios": [1.0, 1.02]})

    # Panel (a): Grouped P99 P-error bars across 4 workloads
    workloads = [("stats", "STATS"), ("ergastf1", "ERGAST-F1"), ("imdb", "IMDB"), ("joblight", "JOB-Light")]
    methods = [
        ("PG16", "PostgreSQL", PALETTE["pg"]),
        ("PRICE", "PRICE", PALETTE["L"]),
        ("MSCN", "MSCN", PALETTE["mscn"]),
        ("FactorJoin", "FactorJoin", PALETTE["fj"]),
        ("HedgeCE", f"{MODEL_NAME}", PALETTE["v9_nofb"]),
        ("HedgeCE@PG", f"{MODEL_NAME}@PG", PALETTE["v9"]),
    ]

    x = np.arange(len(workloads))
    bw = 0.132
    offsets = (np.arange(len(methods)) - 2.5) * bw
    for j, (mk, mlbl, col) in enumerate(methods):
        vals = [float(perror_reps[dk]["methods_valid"][mk]["p99"]) for dk, _ in workloads]
        bars = ax1.bar(x + offsets[j], vals, width=bw, color=col, edgecolor="#1F2937",
                       linewidth=0.45, label=mlbl, zorder=3)
        for rect, val in zip(bars, vals):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0, val + 0.18,
                f"{val:.1f}" if val >= 9.95 else f"{val:.2f}",
                ha="center", va="bottom", fontsize=4.8, rotation=90,
                color=PALETTE["v9"] if mk.startswith("HedgeCE") else PALETTE["ink"],
                fontweight="bold" if mk.startswith("HedgeCE") else "normal",
            )

    # Dynamic live annotations for relative P99 drops vs PostgreSQL
    def _drop_lbl(ds_key: str, mkey: str) -> str:
        pg_v = float(perror_reps[ds_key]["methods_valid"]["PG16"]["p99"])
        m_v = float(perror_reps[ds_key]["methods_valid"][mkey]["p99"])
        pct = 100.0 * (m_v - pg_v) / pg_v
        ph = float(perror_reps[ds_key]["common_6"]["sig_vs_pg16"][mkey]["p_holm_log_mean"])
        stars = "**" if ph < 0.01 else ("*" if ph < 0.05 else "")
        return f"{pct:+.0f}% vs.\nPostgreSQL{stars}"

    erg_y = float(perror_reps["ergastf1"]["methods_valid"]["HedgeCE@PG"]["p99"])
    job_y = float(perror_reps["joblight"]["methods_valid"]["HedgeCE@PG"]["p99"])
    ax1.annotate(
        _drop_lbl("ergastf1", "HedgeCE@PG"), xy=(1 + offsets[5], erg_y + 1.55), xytext=(1.15, 8.4),
        fontsize=5.5, fontweight="bold", color=PALETTE["v9"], ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["v9"], lw=0.75),
    )
    ax1.annotate(
        _drop_lbl("joblight", "HedgeCE@PG"), xy=(3 + offsets[5], job_y + 1.55), xytext=(2.75, 8.4),
        fontsize=5.5, fontweight="bold", color=PALETTE["v9"], ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["v9"], lw=0.75),
    )

    ax1.axhline(1.0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in workloads], fontsize=7.2)
    ax1.set_ylim(0.0, 12.8)
    ax1.set_xlabel("Multi-Table PostgreSQL 16.6 Workloads", fontsize=7.6)
    ax1.set_ylabel(r"Tail $\mathrm{P\text{-}error}$ ($P_{99}$) $\downarrow$", fontsize=7.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, columnspacing=0.65,
               handlelength=0.9, fontsize=5.6)
    _panel_tag(ax1, "(a) Tail Plan-Error vs. PostgreSQL", x=0.0, y=1.24)

    # Panel (b): Live IMDB Subplan Signed Log-Error KDE
    grid = np.linspace(-5.5, 4.0, 260)
    sql_cache = imdb_sc["sql_cache"]
    preds_by_sql = imdb_sp["preds_by_sql"]
    preds_mscn_by_key = imdb_sp.get("preds_mscn_by_key", {})
    n_sub = len(sql_cache)
    ax2.axvline(0.0, color="#111827", linestyle="-", linewidth=0.9, zorder=2)

    sub_stats: Dict[str, Dict[str, float]] = {}
    kde_arms = [
        ("PG16", "PostgreSQL", PALETTE["pg"], "--"),
        ("PRICE", "PRICE", PALETTE["L"], "-."),
        ("MSCN", "MSCN", PALETTE["mscn"], (0, (1.4, 1.1))),
        ("FactorJoin", "FactorJoin", PALETTE["fj"], (0, (4, 1.2, 1.2, 1.2))),
        ("HedgeCE", MODEL_NAME, PALETTE["v9"], "-"),
    ]

    def _get_sub_pred(sql: str, mk: str):
        if mk == "MSCN":
            v = preds_mscn_by_key.get(sql)
            if v is not None:
                return v
        return preds_by_sql[sql].get(mk)

    for mk, mtitle, col, ls in kde_arms:
        if not all(_get_sub_pred(sql, mk) is not None for sql in sql_cache):
            continue
        errs = np.array([
            math.log(max(float(_get_sub_pred(sql, mk)), 1.0)) - math.log(max(float(info["true"]), 1.0))
            for sql, info in sql_cache.items()
        ])
        qs = np.exp(np.abs(errs))
        gm_q = float(math.exp(float(np.mean(np.abs(errs)))))
        q50 = float(np.median(qs))
        q90 = float(np.quantile(qs, 0.90))
        m_bias = float(np.mean(errs))
        sub_stats[mk] = {"gm_q": gm_q, "q50": q50, "q90": q90, "bias": m_bias}

        std = float(np.std(errs, ddof=1))
        iqr = float(np.quantile(errs, 0.75) - np.quantile(errs, 0.25))
        sigma = min(std, iqr / 1.34) if iqr > 0 else std
        bw_kde = max(0.9 * sigma * (len(errs) ** (-0.2)), 0.18)
        diffs = (grid[:, None] - errs[None, :]) / bw_kde
        dens = np.mean(np.exp(-0.5 * diffs * diffs) / (math.sqrt(2.0 * math.pi) * bw_kde), axis=1)

        lbl = f"{mtitle} ({m_bias:+.2f}; GM-Q {gm_q:.2f})"
        ax2.plot(grid, dens, color=col, linestyle=ls, linewidth=1.65 if mk == "HedgeCE" else 1.25,
                 label=lbl, zorder=4 if mk == "HedgeCE" else 3)
        if mk in ("HedgeCE", "PRICE"):
            ax2.fill_between(grid, 0.0, dens, color=col, alpha=0.13 if mk == "HedgeCE" else 0.09, zorder=2)
        ax2.axvline(m_bias, color=col, linestyle=":", linewidth=0.95, zorder=2)

    p_tie = float(perror_reps["imdb"]["common_6"]["sig_vs_price"]["HedgeCE"]["p_boot_log_mean"])
    hc, pr = sub_stats["HedgeCE"], sub_stats["PRICE"]
    fj_line = f" | FJ {sub_stats['FactorJoin']['gm_q']:.2f}" if "FactorJoin" in sub_stats else ""
    ax2.text(
        0.025, 0.94,
        (
            f"Subplan Q-error (n={n_sub}):\n"
            f"HedgeCE Q50 {hc['q50']:.2f} / Q90 {hc['q90']:.2f}\n"
            f"vs PRICE Q50 {pr['q50']:.2f} / Q90 {pr['q90']:.2f}\n"
            f"(log P-error tie: p={p_tie:.3f}{fj_line})"
        ),
        transform=ax2.transAxes, fontsize=5.1, va="top", ha="left", color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.7),
    )

    ax2.set_xlim(-5.2, 3.6)
    ax2.set_ylim(0.0, 0.72)
    ax2.set_xlabel(r"IMDB Subplan Signed Log Error $\log(\hat{c}/c^\star)$", fontsize=7.6)
    ax2.set_ylabel(f"Subplan Density (n = {n_sub})", fontsize=7.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, columnspacing=0.85,
               handlelength=1.1, handletextpad=0.35, fontsize=4.8)
    _panel_tag(ax2, "(b) Subplan Error vs Plan Ordering (IMDB)", x=0.0, y=1.31)

    fig.subplots_adjust(left=0.15, right=0.975, top=0.88, bottom=0.09, hspace=0.76)
    out = os.path.join(FIG_DIR, "fig9_perror_diagnostic.svg")
    fig.savefig(out, format="svg")
    fig.savefig(os.path.join(PAPER_FIG_DIR, "fig9_perror_diagnostic.pdf"), format="pdf")
    plt.close(fig)
    return out


def _export_svg_pdf_with_browser(svg_path: str, pdf_path: str, vw: int, vh: int) -> None:
    """Export an XML SVG diagram to a tightly cropped vector PDF via Chromium/Edge."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    with open(svg_path, "r", encoding="utf-8") as fh:
        svg_text = fh.read()
    html = (
        f"<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {vw}px {vh}px; margin: 0; }}"
        f"html, body {{ margin: 0; padding: 0; width: {vw}px; height: {vh}px; overflow: hidden; background: #fff; }}"
        f"svg {{ display: block; width: {vw}px; height: {vh}px; }}"
        f"</style></head><body>{svg_text}</body></html>"
    )
    try:
        from playwright.sync_api import sync_playwright

        for ch in ("msedge", "chrome"):
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(channel=ch)
                    page = browser.new_page(viewport={"width": vw, "height": vh})
                    page.set_content(html, wait_until="load")
                    page.pdf(
                        path=pdf_path,
                        width=f"{vw}px",
                        height=f"{vh}px",
                        margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
                        print_background=True,
                        page_ranges="1",
                    )
                    browser.close()
                return
            except Exception:
                continue
    except ImportError:
        pass

    browser_bins = [
        shutil.which("chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "figure.html"
        html_path.write_text(html, encoding="utf-8")
        out_abs = os.path.abspath(pdf_path)
        for bbin in browser_bins:
            if not bbin or not os.path.exists(bbin):
                continue
            udir = os.path.join(tmpdir, "profile")
            cmd = [
                bbin,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                f"--user-data-dir={udir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_abs}",
                html_path.as_uri(),
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if res.returncode == 0 and os.path.exists(out_abs) and os.path.getsize(out_abs) > 1024:
                    return
            except Exception:
                continue
    raise RuntimeError(f"Could not export vector PDF via browser for {svg_path}")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(PAPER_FIG_DIR, exist_ok=True)
    for old_svg in glob.glob(os.path.join(FIG_DIR, "*.svg")):
        os.remove(old_svg)
    for old_name in ("fig0_motivated_example.pdf", "fig2_gate_architecture.pdf", "fig2a_oof_rag_architecture.pdf", "fig3_main_heatmap.pdf", "fig7_ablation_and_latency.pdf"):
        stale = os.path.join(PAPER_FIG_DIR, old_name)
        if os.path.exists(stale):
            os.remove(stale)

    evals = {k: _load(os.path.join(k, "evaluate_report.json")) for k in ("stats", "imdb", "ergastf1")}
    plugin_rep = _load(os.path.join("plugin", "plugin_report.json"))
    drift_rep = _load(os.path.join("drift_baselines", "drift_baselines_report.json"))
    ablations = {k: _load(os.path.join(k, "ablation.json")) for k in ("stats", "imdb", "ergastf1")}
    drift_st = _load(os.path.join("stats", "drift_ablation_standalone.json"))
    drift_pl = _load(os.path.join("stats", "drift_ablation_planner.json"))
    perror_reps = {k: _load(os.path.join("perror", k, "perror_report.json")) for k in ("stats", "ergastf1", "imdb", "joblight")}
    imdb_sp = _load(os.path.join("perror", "imdb", "subplan_preds.json"))
    imdb_sc = _load(os.path.join("perror", "imdb", "subplans_cache.json"))

    svg_specs = [
        (generate_fig1_architecture(evals, plugin_rep, drift_rep), "fig1_architecture.pdf", 1100, 475),
        (generate_fig2_oof_crossfit(), "fig2_oof_crossfit.pdf", 512, 314),
        (generate_fig3_schema_rag(), "fig3_schema_rag.pdf", 512, 252),
        (generate_fig2b_routing_gate_veto(evals), "fig2b_routing_gate_veto.pdf", 342, 472),
    ]
    for svg_p, pdf_name, vw, vh in svg_specs:
        _export_svg_pdf_with_browser(svg_p, os.path.join(PAPER_FIG_DIR, pdf_name), vw, vh)

    chart_paths = [
        generate_fig4_plugin_dumbbell(plugin_rep),
        generate_fig5_drift_24tiers(drift_rep),
        generate_fig6_weights_and_sparsity(evals),
        generate_fig7_ablation_static_drift(ablations, drift_st, drift_pl),
        generate_fig8_latency_profile(evals),
        generate_fig9_perror_diagnostic(perror_reps, imdb_sp, imdb_sc),
    ]
    for p in [s[0] for s in svg_specs] + chart_paths:
        print("wrote", p)


if __name__ == "__main__":
    main()

"""Generate Elsevier Information Systems LaTeX tables & Markdown summary for HedgeCE.

Paper Title:
    "HedgeCE: Risk-Hedged Sparse Gating over Heterogeneous Experts for
     Drift-Resilient Cardinality Estimation"

Outputs under ``paper_assets/tables/``:
- ``PAPER_TABLES.md``
- ``tab1_main_benchmarks.tex``        (Standalone HedgeCE across STATS/IMDB/ERGAST-F1 vs PG/PRICE/MSCN/FactorJoin)
- ``tab2_plugin_mounting.tex``        (12 plug-in configs: 4 bases x 3 datasets, Q50/GM-Q/Q95/Q99 + Holm sig.)
- ``tab3_drift_24tiers.tex``          (24-tier SQL drift: standalone vs PG/PRICE/MSCN/FactorJoin)
- ``tab4_boundary_and_ablation.tex``  (Operational boundary: Equal-3 vs standalone HedgeCE)
- ``tab5_deployment_and_seeds.tex``   (Footprint, single-query CPU latency, and 3-seed stability)
- ``tab6_perror_e2e.tex``             (End-to-end PostgreSQL 16.6 Plan-error P75-P99 + Mean + Max incl. FactorJoin)
- ``tabS1_supp_pg_drift.tex``         (HedgeCE@PG static Q50-Q99 & 24-tier drift zero-regression audit)
- ``tabS2_supp_plugin_quantiles.tex`` (Full Q50-Q99 + Max + GM-Q quantiles across all 12 plug-in configs)
- ``tabS3_supp_drift_quantiles.tex``  (Full Q50-Q99 + GM-Q quantiles across 24-tier SQL drift families incl. FactorJoin)
- ``tabS4_supp_ablation_3datasets.tex`` (Complete 3-dataset ablation Q50-Q99 + GM-Q + Holm p-values)
- ``tabS5_supp_drift_ablation.tex``    (Complete 24-tier WDB SQL drift ablations, standalone & PG)

Usage::

    python -m universal.adace.adacev9.tools.generate_paper_tables
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.config import RESULTS_ROOT
from universal.adace.adacev9.evaluate_metrics import holm

MODEL_NAME = "HedgeCE"
PACKAGE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TABLES_DIR = os.path.join(PACKAGE_DIR, "paper_assets", "tables")

def _table_spacing(colsep: str = "4.5pt") -> List[str]:
    return [
        f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
        "\\renewcommand{\\arraystretch}{1.12}",
    ]


TABLE_SPACING_LINES = _table_spacing("4.5pt")


def load_latency_profile(ds: str) -> Dict[str, float]:
    """Load live ``results/<ds>/latency_profile.json`` strictly (fail fast if missing)."""
    p = os.path.join(RESULTS_ROOT, ds, "latency_profile.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing live latency profile: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_json(rel_path: str) -> dict:
    p = os.path.join(RESULTS_ROOT, rel_path)
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _artifact_mb(run_name: str) -> float:
    files = glob.glob(os.path.join(RESULTS_ROOT, run_name, "model", "*"))
    return sum(os.path.getsize(f) for f in files if os.path.isfile(f)) / 1e6


def _fmt_q(v: float) -> str:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite Q-error value: {v}")
    if v >= 1_000_000_000:
        return f"{v / 1e9:.2f}B"
    if v >= 100_000_000:
        return f"{v / 1e6:.1f}M"
    if v >= 1_000_000:
        return f"{v / 1e6:.2f}M"
    if v >= 1_000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _fmt_gm(v: float) -> str:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite GM-Q value: {v}")
    if v >= 100:
        return _fmt_q(v)
    if v >= 10:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _fmt_p(p: float, latex: bool = True) -> str:
    if p < 0.0005:
        return "{<}0.001" if latex else "<0.001"
    return f"{p:.3f}"


def _fmt_p_rel(p: float, latex: bool = True) -> str:
    if p < 0.0005:
        return "{<}0.001" if latex else "<0.001"
    return f"{{=}}{p:.3f}" if latex else f"={p:.3f}"


def _tex_signed(v: float, prec: int = 3) -> str:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite signed delta: {v}")
    if abs(v) < 0.5 * (10 ** (-prec)):
        return f"{0.0:.{prec}f}"
    if v < 0:
        return f"$-${abs(v):.{prec}f}"
    return f"$+${v:.{prec}f}"


def _sig_mark(p_holm: float | None, delta: float | None) -> str:
    if p_holm is None or delta is None:
        return ""
    if delta < 0 and p_holm < 0.01:
        return "$^{\\dagger\\dagger}$"
    if delta < 0 and p_holm < 0.05:
        return "$^{\\dagger}$"
    if delta > 0 and p_holm < 0.01:
        return "$^{\\star\\star}$"
    return ""


def _bold_best(val_str: str, is_best: bool, latex: bool = True) -> str:
    if not is_best:
        return val_str
    return f"\\textbf{{{val_str}}}" if latex else f"**{val_str}**"


def _best_flags(
    vals: Sequence[float],
    fmt_fn: Callable[[float], str],
    maximize: bool = False,
) -> List[bool]:
    """Return True for every entry matching the best raw or formatted display value."""
    best = max(vals) if maximize else min(vals)
    best_str = fmt_fn(best)
    return [(abs(v - best) < 1e-9) or (fmt_fn(v) == best_str) for v in vals]


def build_table1(eval_reports: Dict[str, dict]) -> Tuple[str, str]:
    """Table 1 (single-column): Standalone HedgeCE vs external baselines across STATS, IMDB, ERGAST-F1."""
    runs = [
        ("stats", "STATS ($N{=}2{,}749$)", "STATS (n=2,749)"),
        ("imdb", "IMDB ($N{=}766$)", "IMDB (n=766)"),
        ("ergastf1", "ERGAST-F1 ($N{=}1{,}422$)", "ERGAST-F1 (n=1,422)"),
    ]
    systems = [
        ("PG", "PostgreSQL", "PostgreSQL"),
        ("PRICE", "PRICE", "PRICE"),
        ("MSCN", "MSCN", "MSCN"),
        ("FactorJoin", "FactorJoin", "FactorJoin"),
        ("AdaCE-v9", MODEL_NAME, MODEL_NAME),
    ]
    ext_keys = ("PG", "PRICE", "MSCN", "FactorJoin")

    tex = [
        f"% Table 1: Standalone main benchmark performance for {MODEL_NAME}",
        "\\begin{table}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Standalone cardinality estimation performance across STATS, IMDB, and ERGAST-F1 "
            f"(\\textbf{{bold}}: best per column; $^{{\\dagger\\dagger}}$: $p_{{\\text{{Holm}}}}<0.01$ vs.\\ \\texttt{{{MODEL_NAME}}}).}}"
        ),
        "\\label{tab:main_benchmarks}",
        *_table_spacing("1.8pt"),
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Method & $Q_{50}$ $\\downarrow$ & $Q_{90}$ $\\downarrow$ & $Q_{95}$ $\\downarrow$ & $Q_{99}$ $\\downarrow$ & Max $\\downarrow$ & Mean $\\downarrow$ & $\\mathrm{GM\\text{-}Q}$ $\\downarrow$ \\\\",
        "\\midrule",
    ]
    md = [
        f"## Table 1: Standalone Benchmark Results ({MODEL_NAME})",
        "",
        "| Dataset | Method | Q50 | Q90 | Q95 | Q99 | Max | Mean | GM-Q | Holm p(log Q) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r_idx, (rkey, tex_title, md_title) in enumerate(runs):
        ev = eval_reports[rkey]
        sig = ev.get("significance", {})
        # 4-way Holm correction strictly across the 4 external baselines displayed in Table 1
        p_raw_map = {k: float(sig[k]["log_mae"]["p_boot"]) for k in ext_keys if k in sig}
        p_adj_vals = holm([p_raw_map[k] for k in p_raw_map])
        p_holm_map = dict(zip(p_raw_map.keys(), p_adj_vals))

        row_dicts: List[Tuple[str, str, str, dict, float | None, float | None]] = []
        for skey, tex_name, md_name in systems:
            d = ev[skey]
            s_entry = sig.get(skey)
            p_val = p_holm_map.get(skey)
            d_val = s_entry.get("log_mae", {}).get("delta") if s_entry else None
            row_dicts.append((skey, tex_name, md_name, d, p_val, d_val))

        f_p50 = _best_flags([x[3]["q_p50"] for x in row_dicts], _fmt_q)
        f_p90 = _best_flags([x[3]["q_p90"] for x in row_dicts], _fmt_q)
        f_p95 = _best_flags([x[3]["q_p95"] for x in row_dicts], _fmt_q)
        f_p99 = _best_flags([x[3]["q_p99"] for x in row_dicts], _fmt_q)
        f_max = _best_flags([x[3]["q_max"] for x in row_dicts], _fmt_q)
        f_mean = _best_flags([x[3]["q_mean"] for x in row_dicts], _fmt_q)
        f_gm = _best_flags([x[3]["q_gmean"] for x in row_dicts], _fmt_gm)

        if r_idx > 0:
            tex.append("\\midrule")
        tex.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{tex_title}}}}} \\\\")

        for row_i, (skey, tex_name, md_name, d, p_val, d_val) in enumerate(row_dicts):
            is_ours = skey == "AdaCE-v9"
            mark = _sig_mark(p_val, d_val) if not is_ours else ""
            p50_s = _bold_best(_fmt_q(d["q_p50"]), f_p50[row_i], True)
            p90_s = _bold_best(_fmt_q(d["q_p90"]), f_p90[row_i], True)
            p95_s = _bold_best(_fmt_q(d["q_p95"]), f_p95[row_i], True)
            p99_s = _bold_best(_fmt_q(d["q_p99"]), f_p99[row_i], True)
            max_s = _bold_best(_fmt_q(d["q_max"]), f_max[row_i], True)
            mean_s = _bold_best(_fmt_q(d["q_mean"]), f_mean[row_i], True)
            gm_raw = _fmt_gm(d["q_gmean"])
            gm_s = _bold_best(gm_raw, f_gm[row_i], True) + mark
            m_tex = f"\\textbf{{{tex_name}}}" if is_ours else tex_name
            tex.append(
                f"{m_tex} & {p50_s} & {p90_s} & {p95_s} & {p99_s} & {max_s} & {mean_s} & {gm_s} \\\\"
            )

            p_md = f"{p_val:.3f}" if p_val is not None else "—"
            p50_md = _bold_best(_fmt_q(d["q_p50"]), f_p50[row_i], False)
            p90_md = _bold_best(_fmt_q(d["q_p90"]), f_p90[row_i], False)
            p95_md = _bold_best(_fmt_q(d["q_p95"]), f_p95[row_i], False)
            p99_md = _bold_best(_fmt_q(d["q_p99"]), f_p99[row_i], False)
            max_md = _bold_best(_fmt_q(d["q_max"]), f_max[row_i], False)
            mean_md = _bold_best(_fmt_q(d["q_mean"]), f_mean[row_i], False)
            gm_md = _bold_best(gm_raw, f_gm[row_i], False)
            m_md = f"**{md_name}**" if is_ours else md_name
            md.append(
                f"| {md_title} | {m_md} | {p50_md} | {p90_md} | {p95_md} | {p99_md} | {max_md} | {mean_md} | {gm_md} | {p_md} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(md), "\n".join(tex)


def build_table2_plugin(plugin_rep: dict) -> Tuple[str, str]:
    """Table 2: plug-in mounting atop {PG, PRICE, MSCN, FactorJoin} x 3 datasets (no EqualLog)."""
    rows = plugin_rep["rows"]
    ds_titles = {"stats": "STATS", "imdb": "IMDB", "ergastf1": "ERGAST-F1"}
    n_cfg = len(rows)
    bases = sorted({r["base_display"] for r in rows})
    n_bases = len(bases)
    gm_wins_x = plugin_rep["wins_log_mae_vs_X"]
    q95_wins_x = plugin_rep["wins_q95_vs_X"]
    q99_wins_x = plugin_rep.get(
        "wins_q99_vs_X",
        f"{sum(1 for r in rows if float(r['plugin']['q_p99']) < float(r['base_X']['q_p99']) - 1e-9)}/{n_cfg}",
    )
    med_wins_x = sum(1 for r in rows if float(r["plugin"]["q_median"]) < float(r["base_X"]["q_median"]) - 1e-9)

    best_dlm_x_by_ds: Dict[str, float] = {}
    for ds in ds_titles:
        sub = [r for r in rows if r["dataset"] == ds]
        best_dlm_x_by_ds[ds] = min(float(r["sig_vs_X"]["log_mae"]["delta"]) for r in sub)

    tex = [
        f"% Table 2: Plug-in mounting atop external estimators for {MODEL_NAME}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Plug-in enhancement (\\texttt{{{MODEL_NAME}@X}}) across {n_cfg} configurations "
            f"(\\textbf{{bold}}: lower value per metric pair or largest $\\Delta\\log Q$ reduction per dataset; "
            f"$^{{\\dagger\\dagger}}$: $p_{{\\text{{Holm}}}}<0.01$ vs.\\ $X$).}}"
        ),
        "\\label{tab:plugin_mounting}",
        *_table_spacing("5.2pt"),
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        (
            " & & \\multicolumn{2}{c}{$Q_{50}$ $\\downarrow$} & "
            "\\multicolumn{2}{c}{$\\mathrm{GM\\text{-}Q}$ $\\downarrow$} & "
            "\\multicolumn{2}{c}{$Q_{95}$ $\\downarrow$} & "
            "\\multicolumn{2}{c}{$Q_{99}$ $\\downarrow$} & \\\\"
        ),
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
        "Dataset & Base $X$ & $X$ & @$X$ & $X$ & @$X$ & $X$ & @$X$ & $X$ & @$X$ & $\\Delta\\log Q$ vs.\\ $X$ \\\\",
        "\\midrule",
    ]
    md = [
        f"## Table 2: Plug-In Mounting Across {n_cfg} Configurations ({MODEL_NAME}@X)",
        "",
        f"- GM-Q (`log_mae`) Wins vs Base `X` = **{gm_wins_x}** (Q95 **{q95_wins_x}**, Q99 **{q99_wins_x}**, Q50 **{med_wins_x}/{n_cfg}**).",
        "",
        f"| Dataset | Base X | X Q50 | @X Q50 | X GM-Q | @X GM-Q | X Q95 | @X Q95 | X Q99 | @X Q99 | d(log Q) vs X |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    last_ds = None
    for r in rows:
        ds = r["dataset"]
        if last_ds is not None and ds != last_ds:
            tex.append("\\midrule")
        ds_lbl = ds_titles[ds] if ds != last_ds else ""
        last_ds = ds

        bx, pl = r["base_X"], r["plugin"]
        sx = r["sig_vs_X"]["log_mae"]

        f50 = _best_flags([bx["q_p50"], pl["q_p50"]], _fmt_q)
        fgm = _best_flags([bx["q_gmean"], pl["q_gmean"]], _fmt_gm)
        f95 = _best_flags([bx["q_p95"], pl["q_p95"]], _fmt_q)
        f99 = _best_flags([bx["q_p99"], pl["q_p99"]], _fmt_q)

        dx_val = float(sx["delta"])
        dx_best = abs(dx_val - best_dlm_x_by_ds[ds]) < 1e-9
        dx_tex = _bold_best(_tex_signed(dx_val), dx_best, True) + _sig_mark(float(sx["p_holm"]), dx_val)

        c50 = [_bold_best(_fmt_q(d["q_p50"]), f, True) for d, f in zip((bx, pl), f50)]
        cgm = [_bold_best(_fmt_gm(d["q_gmean"]), f, True) for d, f in zip((bx, pl), fgm)]
        c95 = [_bold_best(_fmt_q(d["q_p95"]), f, True) for d, f in zip((bx, pl), f95)]
        c99 = [_bold_best(_fmt_q(d["q_p99"]), f, True) for d, f in zip((bx, pl), f99)]
        tex.append(
            f"{ds_lbl} & {r['base_display']} & {' & '.join(c50)} & {' & '.join(cgm)} & {' & '.join(c95)} & {' & '.join(c99)} & {dx_tex} \\\\"
        )

        m50 = [_bold_best(_fmt_q(d["q_p50"]), f, False) for d, f in zip((bx, pl), f50)]
        mgm = [_bold_best(_fmt_gm(d["q_gmean"]), f, False) for d, f in zip((bx, pl), fgm)]
        m95 = [_bold_best(_fmt_q(d["q_p95"]), f, False) for d, f in zip((bx, pl), f95)]
        m99 = [_bold_best(_fmt_q(d["q_p99"]), f, False) for d, f in zip((bx, pl), f99)]
        dx_md = _bold_best(f"{dx_val:+.3f}", dx_best, False) + f" ({sx['p_holm']:.3f})"
        md.append(
            f"| {ds_titles[ds]} | {r['base_display']} | {' | '.join(m50)} | {' | '.join(mgm)} | {' | '.join(m95)} | {' | '.join(m99)} | {dx_md} |"
        )

    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_table3_drift(drift_rep: dict) -> Tuple[str, str]:
    """24-tier WDB SQL drift (standalone HedgeCE vs PG/PRICE/MSCN/Equal-3)."""
    agg = drift_rep["summary"]
    fams = [
        ("value", "Value Shift (8 tiers, 15,213)"),
        ("table", "Table Count (5 tiers, 9,997)"),
        ("column", "Predicate Count (9 tiers, 17,991)"),
        ("label", "Label Shift (2 tiers, 3,999)"),
        ("overall", "All 24 Tiers (47,200)"),
    ]

    tex = [
        f"% 24-tier SQL drift summary for standalone {MODEL_NAME}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Zero-retrain 24-tier WDB SQL drift evaluation (47,200 queries) comparing standalone "
            f"\\texttt{{{MODEL_NAME}}} against PostgreSQL, PRICE, MSCN, and \\texttt{{Equal-3}} (unweighted three-expert ablation). "
            f"Cells report mean tier $\\mathrm{{GM\\text{{-}}Q}}$ / $Q_{{95}}$ (with \\textbf{{bold}} marking column-block minima on both $\\mathrm{{GM\\text{{-}}Q}}$ and $Q_{{95}}$), "
            f"and wins on $\\mathrm{{GM\\text{{-}}Q}}$ / $Q_{{95}}$.}}"
        ),
        "\\label{tab:drift_24tiers}",
        *_table_spacing("4.5pt"),
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrc}",
        "\\toprule",
        f"Drift Family (Tiers, SQLs) & PostgreSQL & PRICE & MSCN & Equal-3 & {MODEL_NAME} (w/o FB) & {MODEL_NAME} (w/ FB) & Wins (w/ FB) vs {{PG/PRICE/MSCN/Eq-3}} \\\\",
        "\\midrule",
    ]
    md = [
        f"## 24-Tier SQL Drift by Family (47,200 Statements, Standalone {MODEL_NAME})",
        "",
        "| Drift Family | PostgreSQL (GM-Q/Q95) | PRICE | MSCN | Equal-3 | HedgeCE (w/o FB) | HedgeCE (w/ FB) | Q95 Wins (w/ FB) vs PG/PRICE/MSCN/Eq-3 |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    keys = ("pg", "price", "mscn", "experts_equal_self", "self_nofb", "self_fb")
    for fkey, flabel in fams:
        if fkey == "overall":
            tex.append("\\midrule")
        g = agg["overall"] if fkey == "overall" else agg["by_family"][fkey]
        gms = [float(g[k]["mean_gmean"]) for k in keys]
        q95s = [float(g[k]["mean_p95"]) for k in keys]
        f_gm = _best_flags(gms, _fmt_gm)
        f_q95 = _best_flags(q95s, _fmt_q)

        cells_tex, cells_md = [], []
        for idx, k in enumerate(keys):
            gm_t = _bold_best(_fmt_gm(gms[idx]), f_gm[idx], True)
            q95_t = _bold_best(_fmt_q(q95s[idx]), f_q95[idx], True)
            cells_tex.append(f"{gm_t} / {q95_t}")
            gm_m = _bold_best(_fmt_gm(gms[idx]), f_gm[idx], False)
            q95_m = _bold_best(_fmt_q(q95s[idx]), f_q95[idx], False)
            cells_md.append(f"{gm_m} / {q95_m}")

        wq95 = g["self_fb_wins_q95"]
        win_s = f"{wq95['pg']} / {wq95['price']} / {wq95['mscn']} / {wq95['experts_equal_self']}"
        tex.append(f"{flabel} & " + " & ".join(cells_tex) + f" & {win_s} \\\\")
        md.append(f"| {flabel} | " + " | ".join(cells_md) + f" | {win_s} |")

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_table4_boundary_ablation(eq_comp: dict, _ablations: Dict[str, dict]) -> Tuple[str, str]:
    """Table 3 (single-column): Operational boundary comparing Equal-3 vs standalone HedgeCE."""
    static_rows = [
        ("stats", "STATS"),
        ("imdb", "IMDB"),
        ("ergastf1", "ERGAST-F1"),
    ]
    ov = eq_comp["drift_24tiers"]["stats"]["summary"]["overall"]
    n_tiers_dr = int(ov["n_tiers"])

    tex = [
        f"% Operational boundary between Equal-3 and standalone {MODEL_NAME}",
        "\\begin{table}[b]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Comparison between unweighted \\texttt{{Equal-3}} (\\texttt{{Eq-3}}) "
            f"and standalone \\texttt{{{MODEL_NAME}}} across static benchmarks and 24-tier SQL drift "
            f"(\\textbf{{bold}}: better per pair).}}"
        ),
        "\\label{tab:boundary_ablation}",
        *_table_spacing("2.0pt"),
        "\\begin{tabular}{lrrrrrrc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{$Q_{50}$ $\\downarrow$} & \\multicolumn{2}{c}{$\\mathrm{GM\\text{-}Q}$ $\\downarrow$} & \\multicolumn{2}{c}{$Q_{95}$ $\\downarrow$} & \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        f"Workload & Eq-3 & Ours & Eq-3 & Ours & Eq-3 & Ours & $p_{{\\text{{boot}}}}$ / Drift Wins \\\\",
        "\\midrule",
    ]
    md = [
        f"## Table 3: Operational Boundary ({MODEL_NAME} vs Equal-3)",
        "",
        "| Workload | Eq-3 Q50 | Ours Q50 | Eq-3 GM-Q | Ours GM-Q | Eq-3 Q95 | Ours Q95 | p_boot(log Q) / Drift Q95 Wins |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    def _pair_row(label: str, eq50: float, v950: float, eqgm: float, v9gm: float, eq95: float, v995: float, out_tex: str, out_md: str) -> None:
        f50 = _best_flags([eq50, v950], _fmt_q)
        fgm = _best_flags([eqgm, v9gm], _fmt_gm)
        f95 = _best_flags([eq95, v995], _fmt_q)
        tex.append(
            f"{label} & {_bold_best(_fmt_q(eq50), f50[0], True)} & {_bold_best(_fmt_q(v950), f50[1], True)} & "
            f"{_bold_best(_fmt_gm(eqgm), fgm[0], True)} & {_bold_best(_fmt_gm(v9gm), fgm[1], True)} & "
            f"{_bold_best(_fmt_q(eq95), f95[0], True)} & {_bold_best(_fmt_q(v995), f95[1], True)} & {out_tex} \\\\"
        )
        md.append(
            f"| {label} | {_bold_best(_fmt_q(eq50), f50[0], False)} | {_bold_best(_fmt_q(v950), f50[1], False)} | "
            f"{_bold_best(_fmt_gm(eqgm), fgm[0], False)} | {_bold_best(_fmt_gm(v9gm), fgm[1], False)} | "
            f"{_bold_best(_fmt_q(eq95), f95[0], False)} | {_bold_best(_fmt_q(v995), f95[1], False)} | {out_md} |"
        )

    for rkey, label in static_rows:
        s = eq_comp["static"][rkey]
        eq = s["experts_equal"]
        v9 = s["AdaCE-v9"]
        p_lm = float(s["v9_minus_experts_equal"]["log_mae"]["p_boot"])
        _pair_row(
            label,
            float(eq["q_p50"]), float(v9["q_p50"]),
            float(eq["q_gmean"]), float(v9["q_gmean"]),
            float(eq["q_p95"]), float(v9["q_p95"]),
            f"$p{_fmt_p_rel(p_lm, True)}$",
            f"p{_fmt_p_rel(p_lm, False)}",
        )

    tex.append("\\midrule")
    _pair_row(
        "Drift (w/o FB)",
        float(ov["experts_equal_mean_p50"]), float(ov["v9_nofb_mean_p50"]),
        float(ov["experts_equal_mean_gmean"]), float(ov["v9_nofb_mean_gmean"]),
        float(ov["experts_equal_mean_p95"]), float(ov["v9_nofb_mean_p95"]),
        f"{ov['v9_nofb_wins_q95_vs_pg']} PG (Eq: {ov['eq_wins_q95_vs_pg']})",
        f"{ov['v9_nofb_wins_q95_vs_pg']} PG (Eq: {ov['eq_wins_q95_vs_pg']})",
    )
    _pair_row(
        "Drift (w/ FB)",
        float(ov["experts_equal_mean_p50"]), float(ov["v9_fb_mean_p50"]),
        float(ov["experts_equal_mean_gmean"]), float(ov["v9_fb_mean_gmean"]),
        float(ov["experts_equal_mean_p95"]), float(ov["v9_fb_mean_p95"]),
        f"{ov['v9_fb_wins_q95_vs_eq']}/{n_tiers_dr} Eq; {ov['v9_fb_wins_log_mae_vs_anc']} Sp.",
        f"{ov['v9_fb_wins_q95_vs_eq']}/{n_tiers_dr} Eq; {ov['v9_fb_wins_log_mae_vs_anc']} Sp.",
    )

    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(md), "\n".join(tex)


def build_table5_deployment_seeds(seeds: Dict[str, dict], _eval_reports: Dict[str, dict]) -> Tuple[str, str]:
    """Table 4: Deployment footprint, CPU latency, and three-seed stability."""
    ds_list = (("stats", "STATS"), ("imdb", "IMDB"), ("ergastf1", "ERGAST-F1"))
    records = []
    for ds, lbl in ds_list:
        mb = _artifact_mb(ds)
        lp = load_latency_profile(ds)
        rows = seeds[ds]["rows"]
        meds = [r["system"]["q_p50"] for r in rows]
        p90s = [r["system"]["q_p90"] for r in rows]
        p95s = [r["system"]["q_p95"] for r in rows]
        gms = [r["system"]["q_gmean"] for r in rows]
        l_gm = [r["l_only"]["q_gmean"] for r in rows]
        t2_gm = [r["t2_only"]["q_gmean"] for r in rows]
        wins_l = sum(1 for r in rows if float(r["delta_log_mae"]) < 0)
        records.append({
            "lbl": lbl,
            "mb": mb,
            "lat50": float(lp["p50_ms"]),
            "lat99": float(lp["p99_ms"]),
            "q50_m": float(np.mean(meds)), "q50_s": float(np.std(meds)),
            "q90_m": float(np.mean(p90s)), "q90_s": float(np.std(p90s)),
            "q95_m": float(np.mean(p95s)), "q95_s": float(np.std(p95s)),
            "gm_m": float(np.mean(gms)), "gm_s": float(np.std(gms)),
            "lgm_m": float(np.mean(l_gm)),
            "tgm_m": float(np.mean(t2_gm)),
            "wins_l": wins_l,
        })

    f_mb = _best_flags([r["mb"] for r in records], lambda v: f"{v:.2f}")
    f_l50 = _best_flags([r["lat50"] for r in records], lambda v: f"{v:.3f}")
    f_l99 = _best_flags([r["lat99"] for r in records], lambda v: f"{v:.3f}")
    f_q50 = _best_flags([r["q50_m"] for r in records], lambda v: f"{v:.2f}")
    f_q90 = _best_flags([r["q90_m"] for r in records], lambda v: f"{v:.2f}")
    f_q95 = _best_flags([r["q95_m"] for r in records], _fmt_q)
    f_gm_col = _best_flags([r["gm_m"] for r in records], _fmt_gm)
    f_lgm = _best_flags([r["lgm_m"] for r in records], _fmt_gm)
    f_tgm = _best_flags([r["tgm_m"] for r in records], _fmt_gm)

    tex = [
        f"% Deployment footprint, CPU latency, and multi-seed stability for {MODEL_NAME}",
        "\\begin{table*}[b]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Deployment footprint, warm single-query CPU latency (ms), and three-seed stability "
            f"(Mean $\\pm$ Std across seeds $\\{{42,43,44\\}}$; \\textbf{{bold}}: best per column).}}"
        ),
        "\\label{tab:deployment_seeds}",
        *_table_spacing("5.0pt"),
        "\\begin{tabular}{lrrrrrrrrrc}",
        "\\toprule",
        "Dataset & Size (MB) $\\downarrow$ & Lat.\\ $P_{50}$ $\\downarrow$ & Lat.\\ $P_{99}$ $\\downarrow$ & $Q_{50}$ $\\downarrow$ & $Q_{90}$ $\\downarrow$ & $Q_{95}$ $\\downarrow$ & $\\mathrm{GM\\text{-}Q}$ $\\downarrow$ & Single $L$ $\\downarrow$ & Single $T_2$ $\\downarrow$ & Wins vs.\\ $L$ \\\\",
        "\\midrule",
    ]
    md = [
        f"## Table 4: Footprint, Latency & Three-Seed Stability ({MODEL_NAME})",
        "",
        "| Dataset | Size (MB) | Lat. P50 (ms) | Lat. P99 (ms) | Q50 | Q90 | Q95 | GM-Q | Single L GM-Q | Single T2 GM-Q | Wins vs L |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for i, r in enumerate(records):
        mb_t = _bold_best(f"{r['mb']:.2f}", f_mb[i], True)
        l50_t = _bold_best(f"{r['lat50']:.3f}", f_l50[i], True)
        l99_t = _bold_best(f"{r['lat99']:.3f}", f_l99[i], True)
        q50_t = _bold_best(f"{r['q50_m']:.2f}", f_q50[i], True) + f"$\\pm${r['q50_s']:.2f}"
        q90_t = _bold_best(f"{r['q90_m']:.2f}", f_q90[i], True) + f"$\\pm${r['q90_s']:.2f}"
        q95_t = _bold_best(_fmt_q(r["q95_m"]), f_q95[i], True) + f"$\\pm${r['q95_s']:.1f}"
        gm_t = _bold_best(_fmt_gm(r["gm_m"]), f_gm_col[i], True) + f"$\\pm${r['gm_s']:.3f}"
        lgm_t = _bold_best(_fmt_gm(r["lgm_m"]), f_lgm[i], True)
        tgm_t = _bold_best(_fmt_gm(r["tgm_m"]), f_tgm[i], True)
        wins_t = "\\textbf{3/3}" if r["wins_l"] == 3 else f"{r['wins_l']}/3"

        tex.append(
            f"{r['lbl']} & {mb_t} & {l50_t} & {l99_t} & {q50_t} & {q90_t} & {q95_t} & "
            f"{gm_t} & {lgm_t} & {tgm_t} & {wins_t} \\\\"
        )
        mb_md = _bold_best(f"{r['mb']:.2f}", f_mb[i], False)
        l50_md = _bold_best(f"{r['lat50']:.3f}", f_l50[i], False)
        l99_md = _bold_best(f"{r['lat99']:.3f}", f_l99[i], False)
        md.append(
            f"| {r['lbl']} | {mb_md} | {l50_md} | {l99_md} | "
            f"{r['q50_m']:.2f}±{r['q50_s']:.2f} | {r['q90_m']:.2f}±{r['q90_s']:.2f} | {_fmt_q(r['q95_m'])}±{r['q95_s']:.1f} | "
            f"{_bold_best(_fmt_gm(r['gm_m']), f_gm_col[i], False)}±{r['gm_s']:.3f} | "
            f"{_fmt_gm(r['lgm_m'])} | {_fmt_gm(r['tgm_m'])} | {r['wins_l']}/3 |"
        )

    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_table6_perror(perror_reps: Dict[str, dict]) -> Tuple[str, str]:
    """Table 5 (single-column): End-to-end PostgreSQL 16.6 Plan-error across 4 workloads."""
    runs = [
        ("stats", "STATS ($\\ge 3$ tbl)", "STATS"),
        ("ergastf1", "ERGAST-F1 ($\\ge 3$ tbl)", "ERGAST-F1"),
        ("imdb", "IMDB ($\\ge 3$ tbl)", "IMDB"),
        ("joblight", "JOB-Light ($\\subset$ IMDB)", "JOB-Light (subset of IMDB)"),
    ]
    methods = [
        ("PG16", "PostgreSQL", "PostgreSQL"),
        ("PRICE", "PRICE", "PRICE"),
        ("MSCN", "MSCN", "MSCN"),
        ("FactorJoin", "FactorJoin", "FactorJoin"),
        ("HedgeCE", MODEL_NAME, MODEL_NAME),
        ("HedgeCE@PG", f"{MODEL_NAME}@PG", f"{MODEL_NAME}@PG"),
    ]
    distinct_valid = sum(int(perror_reps[k]["n_true_valid"]) for k in ("stats", "ergastf1", "imdb"))
    jl_valid = int(perror_reps["joblight"]["n_true_valid"])

    _ds_keys = ("stats", "ergastf1", "imdb", "joblight")
    min_cov = min(100.0 * float(perror_reps[k]["methods_valid"][m]["coverage"]) for k in _ds_keys for m, _, _ in methods)
    min_rep = min(100.0 * float(perror_reps[k]["methods_valid"][m]["replay_rate"]) for k in _ds_keys for m, _, _ in methods)
    n_anom = sum(int(perror_reps[k]["n_anomalies"]) for k in _ds_keys)
    common6 = ", ".join(f"{k} {int(perror_reps[k]['common_6']['n_common']):,}" for k in _ds_keys)
    fj_imdb_p50 = float(perror_reps["imdb"]["methods_valid"]["FactorJoin"]["p50"])
    fj_jl_p50 = float(perror_reps["joblight"]["methods_valid"]["FactorJoin"]["p50"])

    tex = [
        f"% Table 5: End-to-end PostgreSQL 16.6 Plan-error (P-error) evaluation for {MODEL_NAME}",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{End-to-end PostgreSQL~16.6 Plan-error ($\\mathrm{{P\\text{{-}}error}}$) across multi-table workloads "
            f"(\\textbf{{bold}}: lowest per column; $^{{\\star\\star}}/^{{\\star}}$: $p_{{\\text{{Holm}}}}<0.01/0.05$ vs.\\ PostgreSQL).}}"
        ),
        "\\label{tab:perror_e2e}",
        *_table_spacing("3.0pt"),
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & $P_{75}$ $\\downarrow$ & $P_{90}$ $\\downarrow$ & $P_{95}$ $\\downarrow$ & $P_{99}$ $\\downarrow$ & Mean $\\downarrow$ & Max $\\downarrow$ \\\\",
        "\\midrule",
    ]
    md = [
        f"## Table 5: End-to-End PostgreSQL 16.6 Plan-Error (P-error, P75–P99 + Mean + Max)",
        "",
        f"> Serial PostgreSQL 16.6 + `pg_hint_plan 1.6.3` (`max_parallel_workers_per_gather=0`, `geqo=off`, `work_mem=64MB`); `{distinct_valid:,}` distinct multi-table queries + `{jl_valid}`-query JOB-Light subset; `{min_cov:.1f}%` min coverage / `{min_rep:.1f}%` min replay and `{n_anom}` anomalies across all six methods (common-6: {common6}). Median `P50 = 1.00` for PG/PRICE/MSCN/HedgeCE/HedgeCE@PG across all datasets; FactorJoin `P50 = 1.00` on STATS/ERGAST-F1, `{fj_imdb_p50:.2f}` on IMDB, `{fj_jl_p50:.2f}` on JOB-Light. `*`/`**` = 5-way Holm $p<0.05$ / $p<0.01$ improvement over PostgreSQL in log-mean P-error.",
        "",
        "| Dataset | Method | P75 | P90 | P95 | P99 | Mean | Max |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r_idx, (rkey, tex_lbl, md_lbl) in enumerate(runs):
        rep = perror_reps[rkey]
        n_val = int(rep["n_true_valid"])
        mv = rep["methods_valid"]
        c6_sig = rep.get("common_6", {}).get("sig_vs_pg16", {})

        f75 = _best_flags([mv[m]["p75"] for m, _, _ in methods], _fmt_q)
        f90 = _best_flags([mv[m]["p90"] for m, _, _ in methods], _fmt_q)
        f95 = _best_flags([mv[m]["p95"] for m, _, _ in methods], _fmt_q)
        f99 = _best_flags([mv[m]["p99"] for m, _, _ in methods], _fmt_q)
        fmean = _best_flags([mv[m]["mean"] for m, _, _ in methods], lambda v: f"{v:.3f}")
        fmax = _best_flags([mv[m]["max"] for m, _, _ in methods], _fmt_q)

        if r_idx > 0:
            tex.append("\\midrule")
        tex.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{tex_lbl} ($N{{=}}{n_val:,}$) }}}} \\\\")
        for j, (mkey, m_tex, m_md) in enumerate(methods):
            d = mv[mkey]
            is_ours = mkey in ("HedgeCE", "HedgeCE@PG")

            sig_mark = ""
            if mkey in c6_sig and float(c6_sig[mkey]["delta_log_mean"]) < 0:
                ph_pg = float(c6_sig[mkey]["p_holm_log_mean"])
                if ph_pg < 0.01:
                    sig_mark = "$^{\\star\\star}$"
                elif ph_pg < 0.05:
                    sig_mark = "$^{\\star}$"

            p75_s = _bold_best(_fmt_q(d["p75"]), f75[j], True)
            p90_s = _bold_best(_fmt_q(d["p90"]), f90[j], True)
            p95_s = _bold_best(_fmt_q(d["p95"]), f95[j], True)
            p99_s = _bold_best(_fmt_q(d["p99"]), f99[j], True)
            mean_s = _bold_best(f"{d['mean']:.3f}", fmean[j], True) + sig_mark
            max_s = _bold_best(_fmt_q(d["max"]), fmax[j], True)

            m_lbl_tex = f"\\textbf{{{m_tex}}}" if is_ours else m_tex
            tex.append(
                f"{m_lbl_tex} & {p75_s} & {p90_s} & {p95_s} & {p99_s} & {mean_s} & {max_s} \\\\"
            )

            md_sig = "**" if sig_mark == "$^{\\star\\star}$" else ("*" if sig_mark == "$^{\\star}$" else "")
            m_lbl_md = f"**{m_md}**" if is_ours else m_md
            mean_md = _bold_best(f"{d['mean']:.3f}", fmean[j], False)
            md.append(
                f"| {md_lbl} (n={n_val:,}) | {m_lbl_md} | "
                f"{_bold_best(_fmt_q(d['p75']), f75[j], False)} | "
                f"{_bold_best(_fmt_q(d['p90']), f90[j], False)} | "
                f"{_bold_best(_fmt_q(d['p95']), f95[j], False)} | "
                f"{_bold_best(_fmt_q(d['p99']), f99[j], False)} | "
                f"{mean_md}{md_sig} | "
                f"{_bold_best(_fmt_q(d['max']), fmax[j], False)} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(md), "\n".join(tex)


def build_tableS1_supp(
    eval_reports: Dict[str, dict],
    eq_comp: dict,
    plugin_rep: dict,
    planner_train: dict,
) -> Tuple[str, str]:
    """Supplementary Table S1: HedgeCE@PG static STATS (Q50-Q99 + GM-Q) & 24-tier drift audit."""
    sp = eval_reports["stats_planner"]
    sig_pg = sp["significance"]["PG"]
    pg_plug = next(r for r in plugin_rep["rows"] if r["dataset"] == "stats" and r["base"] == "pg")
    n_plan_pool = int(planner_train["n_pool"])
    n_plug_pool = int(pg_plug["matched_rows"])

    s_pg = eq_comp["drift_24tiers"]["stats_planner"]["summary"]
    ov_pg = s_pg["overall"]
    n_tiers = int(ov_pg["n_tiers"])
    eq_worse_cnt = len(ov_pg["eq_worse_pg"])
    fb_wins_lm = ov_pg["v9_fb_wins_log_mae_vs_pg"]
    fb_wins_q99 = ov_pg["v9_fb_wins_q99_vs_pg"]

    fams = [
        ("value", "Value Shift (8 tiers, 15,213)"),
        ("table", "Table Count (5 tiers, 9,997)"),
        ("column", "Predicate Count (9 tiers, 17,991)"),
        ("label", "Label Shift (2 tiers, 3,999)"),
        ("overall", "All 24 Tiers (47,200)"),
    ]

    part_a_rows = [
        ("PostgreSQL", "PostgreSQL", sp["PG"], "---", "---"),
        (
            f"{MODEL_NAME}@PG ({n_plug_pool:,} matched)",
            f"{MODEL_NAME}@PG ({n_plug_pool:,} matched)",
            pg_plug["plugin"],
            f"$p_{{\\text{{Holm}}}}{_fmt_p_rel(float(pg_plug['sig_vs_X']['log_mae']['p_holm']), True)}$",
            f"p_holm{_fmt_p_rel(float(pg_plug['sig_vs_X']['log_mae']['p_holm']), False)}",
        ),
        (
            f"\\textbf{{{MODEL_NAME}@PG (main dedup, {n_plan_pool:,})}}",
            f"**{MODEL_NAME}@PG (main dedup, {n_plan_pool:,})**",
            sp["AdaCE-v9"],
            f"$p_{{\\text{{Holm}}}}{_fmt_p_rel(float(sig_pg['p_holm_log_mae']), True)}$",
            f"p_holm{_fmt_p_rel(float(sig_pg['p_holm_log_mae']), False)}",
        ),
    ]
    a_dicts = [x[2] for x in part_a_rows]
    fa50 = _best_flags([d["q_p50"] for d in a_dicts], _fmt_q)
    fa75 = _best_flags([d["q_p75"] for d in a_dicts], _fmt_q)
    fa90 = _best_flags([d["q_p90"] for d in a_dicts], _fmt_q)
    fa95 = _best_flags([d["q_p95"] for d in a_dicts], _fmt_q)
    fa99 = _best_flags([d["q_p99"] for d in a_dicts], _fmt_q)
    famean = _best_flags([d["q_mean"] for d in a_dicts], _fmt_q)
    fagm = _best_flags([d["q_gmean"] for d in a_dicts], _fmt_gm)

    tex = [
        f"% Supplementary Table S1: PG-anchored {MODEL_NAME}@PG static & 24-tier drift safety audit",
        "\\begin{table*}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Audit of \\texttt{{{MODEL_NAME}@PG}} on STATS: (Part~A) static accuracy ($N{{=}}2{{,}}749$) across "
            f"$Q_{{50}}$--$Q_{{99}}$ and $\\mathrm{{GM\\text{{-}}Q}}$ against PostgreSQL; (Part~B) 24-tier SQL drift (47,200 queries), "
            f"where online feedback achieves \\textbf{{{fb_wins_lm}}} $\\mathrm{{GM\\text{{-}}Q}}$ and \\textbf{{{fb_wins_q99}}} $Q_{{99}}$ wins vs.\\ PostgreSQL "
            f"whereas unguarded \\texttt{{Equal-3 (PG)}} degrades on {eq_worse_cnt}/{n_tiers} tiers. \\textbf{{Bold}} marks column minima per block.}}"
        ),
        "\\label{tab:supp_pg_drift}",
        *TABLE_SPACING_LINES,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrc}",
        "\\toprule",
        "\\multicolumn{9}{l}{\\textit{Part A: Static STATS Comparison ($N{=}2{,}749$, Full $Q_{50}$--$Q_{99}$ and $\\mathrm{GM\\text{-}Q}$)}} \\\\",
        f"Method & $Q_{{50}}$ & $Q_{{75}}$ & $Q_{{90}}$ & $Q_{{95}}$ & $Q_{{99}}$ & Mean & $\\mathrm{{GM\\text{{-}}Q}}$ & Holm $p$ ($\\log Q$) vs.\\ PG \\\\",
        "\\midrule",
    ]
    md = [
        f"## Supplementary Table S1: PG-Anchored {MODEL_NAME}@PG Static & 24-Tier Drift Audit",
        "",
        "### Part A: Static STATS Comparison (n=2,749)",
        "",
        "| Method | Q50 | Q75 | Q90 | Q95 | Q99 | Mean | GM-Q | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for idx, (lbl_tex, lbl_md, d, note_tex, note_md) in enumerate(part_a_rows):
        tex.append(
            f"{lbl_tex} & {_bold_best(_fmt_q(d['q_p50']), fa50[idx], True)} & {_bold_best(_fmt_q(d['q_p75']), fa75[idx], True)} & "
            f"{_bold_best(_fmt_q(d['q_p90']), fa90[idx], True)} & {_bold_best(_fmt_q(d['q_p95']), fa95[idx], True)} & "
            f"{_bold_best(_fmt_q(d['q_p99']), fa99[idx], True)} & {_bold_best(_fmt_q(d['q_mean']), famean[idx], True)} & "
            f"{_bold_best(_fmt_gm(d['q_gmean']), fagm[idx], True)} & {note_tex} \\\\"
        )
        md.append(
            f"| {lbl_md} | {_bold_best(_fmt_q(d['q_p50']), fa50[idx], False)} | {_fmt_q(d['q_p75'])} | {_fmt_q(d['q_p90'])} | "
            f"{_fmt_q(d['q_p95'])} | {_fmt_q(d['q_p99'])} | {_fmt_q(d['q_mean'])} | "
            f"{_bold_best(_fmt_gm(d['q_gmean']), fagm[idx], False)} | {note_md} |"
        )

    tex += [
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Part B: Full 24-Tier WDB SQL Drift (47,200 Statements, $\\mathrm{GM\\text{-}Q}$ with Mean $Q_{50}$ in Parentheses, plus w/ FB $Q_{95}$ / $Q_{99}$)}} \\\\",
        f"Drift Family (Tiers, SQLs) & PostgreSQL & Equal-3 (PG) & {MODEL_NAME}@PG (w/o FB) & {MODEL_NAME}@PG (w/ FB) & w/ FB $Q_{{95}}$ & w/ FB $Q_{{99}}$ & Equal-3 Wins ($\\mathrm{{GM\\text{{-}}Q}}$) & w/ FB Wins ($\\mathrm{{GM\\text{{-}}Q}}$ / $Q_{{95}}$) \\\\",
        "\\midrule",
    ]
    md += [
        "",
        f"### Part B: 24-Tier SQL Drift ({fb_wins_lm} GM-Q wins vs PG)",
        "",
        f"| Drift Family | PostgreSQL | Equal-3 (PG) | {MODEL_NAME}@PG (w/o FB) | {MODEL_NAME}@PG (w/ FB) | w/ FB Q95 | w/ FB Q99 | Equal-3 Wins | w/ FB Wins (GM-Q / Q95) |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]

    for fkey, flabel in fams:
        if fkey == "overall":
            tex.append("\\midrule")
        gp = s_pg["overall"] if fkey == "overall" else s_pg["by_family"][fkey]
        vals = [
            float(gp["pg_mean_gmean"]),
            float(gp["experts_equal_mean_gmean"]),
            float(gp["v9_nofb_mean_gmean"]),
            float(gp["v9_fb_mean_gmean"]),
        ]
        fg = _best_flags(vals, _fmt_gm)
        c_pg = _bold_best(_fmt_gm(vals[0]), fg[0], True) + f" ({_fmt_q(gp['pg_mean_median'])})"
        c_eq = _bold_best(_fmt_gm(vals[1]), fg[1], True) + f" ({_fmt_q(gp['experts_equal_mean_median'])})"
        c_nf = _bold_best(_fmt_gm(vals[2]), fg[2], True) + f" ({_fmt_q(gp['v9_nofb_mean_median'])})"
        c_fb = _bold_best(_fmt_gm(vals[3]), fg[3], True) + f" ({_fmt_q(gp['v9_fb_mean_median'])})"
        p95_fb = _fmt_q(gp["v9_fb_mean_p95"])
        p99_fb = _fmt_q(gp["v9_fb_mean_p99"])
        w_eq = gp["eq_wins_log_mae_vs_pg"]
        w_fb = f"{gp['v9_fb_wins_log_mae_vs_pg']} / {gp['v9_fb_wins_q95_vs_pg']}"
        tex.append(f"{flabel} & {c_pg} & {c_eq} & {c_nf} & {c_fb} & {p95_fb} & {p99_fb} & {w_eq} & \\textbf{{{w_fb}}} \\\\")

        m_pg = _bold_best(_fmt_gm(vals[0]), fg[0], False) + f" ({_fmt_q(gp['pg_mean_median'])})"
        m_eq = _bold_best(_fmt_gm(vals[1]), fg[1], False) + f" ({_fmt_q(gp['experts_equal_mean_median'])})"
        m_nf = _bold_best(_fmt_gm(vals[2]), fg[2], False) + f" ({_fmt_q(gp['v9_nofb_mean_median'])})"
        m_fb = _bold_best(_fmt_gm(vals[3]), fg[3], False) + f" ({_fmt_q(gp['v9_fb_mean_median'])})"
        md.append(f"| {flabel} | {m_pg} | {m_eq} | {m_nf} | {m_fb} | {p95_fb} | {p99_fb} | {w_eq} | **{w_fb}** |")

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_tableS2_supp_plugin_quantiles(plugin_rep: dict) -> Tuple[str, str]:
    """Supplementary Table S2: Full Q50-Q99 + Max + GM-Q quantiles for all plug-in configurations."""
    ds_titles = {"stats": "STATS", "imdb": "IMDB", "ergastf1": "ERGAST-F1"}
    n_cfg = len(plugin_rep["rows"])
    n_bases = len({r["base_display"] for r in plugin_rep["rows"]})
    tex = [
        f"% Supplementary Table S2: Full Q50-Q99 + Max quantiles across {n_cfg} plug-in configs",
        "\\begin{table*}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Complete Q-error quantile ladder ($Q_{{50}}$--$Q_{{99}}$, Max) and $\\mathrm{{GM\\text{{-}}Q}}$ "
            f"for the {n_cfg} plug-in configurations. Best value in every column per $(dataset, X)$ block is in \\textbf{{bold}}.}}"
        ),
        "\\label{tab:supp_plugin_quantiles}",
        *TABLE_SPACING_LINES,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllrrrrrrr}",
        "\\toprule",
        "Dataset & Base $X$ & Variant & $Q_{50}$ $\\downarrow$ & $Q_{75}$ $\\downarrow$ & $Q_{90}$ $\\downarrow$ & $Q_{95}$ $\\downarrow$ & $Q_{99}$ $\\downarrow$ & Max $\\downarrow$ & $\\mathrm{GM\\text{-}Q}$ $\\downarrow$ \\\\",
        "\\midrule",
    ]
    md = [
        f"## Supplementary Table S2: Plug-In Full Q50–Q99 + Max Quantiles ({n_cfg} Configurations)",
        "",
        "| Dataset | Base X | Variant | Q50 | Q75 | Q90 | Q95 | Q99 | Max | GM-Q |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for idx, r in enumerate(plugin_rep["rows"]):
        if idx > 0 and idx % n_bases == 0:
            tex.append("\\midrule")
        elif idx > 0:
            tex.append("\\cmidrule(lr){2-10}")
        ds_lbl = ds_titles[r["dataset"]]
        bx, pl = r["base_X"], r["plugin"]
        grp = (bx, pl)
        f50 = _best_flags([d["q_p50"] for d in grp], _fmt_q)
        f75 = _best_flags([d["q_p75"] for d in grp], _fmt_q)
        f90 = _best_flags([d["q_p90"] for d in grp], _fmt_q)
        f95 = _best_flags([d["q_p95"] for d in grp], _fmt_q)
        f99 = _best_flags([d["q_p99"] for d in grp], _fmt_q)
        fmax = _best_flags([d["q_max"] for d in grp], _fmt_q)
        fgm = _best_flags([d["q_gmean"] for d in grp], _fmt_gm)

        for j, (v_tex, v_md, d) in enumerate((
            (f"Base {r['base_display']}", f"Base {r['base_display']}", bx),
            (f"\\textbf{{{MODEL_NAME}@{r['base_display']}}}", f"**{MODEL_NAME}@{r['base_display']}**", pl),
        )):
            d_col = ds_lbl if j == 0 else ""
            b_col = r["base_display"] if j == 0 else ""
            tex.append(
                f"{d_col} & {b_col} & {v_tex} & "
                f"{_bold_best(_fmt_q(d['q_p50']), f50[j], True)} & {_bold_best(_fmt_q(d['q_p75']), f75[j], True)} & "
                f"{_bold_best(_fmt_q(d['q_p90']), f90[j], True)} & {_bold_best(_fmt_q(d['q_p95']), f95[j], True)} & "
                f"{_bold_best(_fmt_q(d['q_p99']), f99[j], True)} & {_bold_best(_fmt_q(d['q_max']), fmax[j], True)} & "
                f"{_bold_best(_fmt_gm(d['q_gmean']), fgm[j], True)} \\\\"
            )
            md.append(
                f"| {ds_lbl} | {r['base_display']} | {v_md} | {_fmt_q(d['q_p50'])} | {_fmt_q(d['q_p75'])} | {_fmt_q(d['q_p90'])} | "
                f"{_fmt_q(d['q_p95'])} | {_fmt_q(d['q_p99'])} | {_fmt_q(d['q_max'])} | {_fmt_gm(d['q_gmean'])} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_tableS3_supp_drift_quantiles(drift_rep: dict) -> Tuple[str, str]:
    """Supplementary Table S3: Full Q50-Q99 + GM-Q quantiles across all 4 WDB drift families & Overall 24 tiers."""
    agg = drift_rep["summary"]
    fams = [
        ("value", "Value Shift (8 tiers)"),
        ("table", "Table Count (5 tiers)"),
        ("column", "Predicate Count (9 tiers)"),
        ("label", "Label Shift (2 tiers)"),
        ("overall", "All 24 Tiers (47,200 SQLs)"),
    ]
    arms = [
        ("pg", "PostgreSQL", "PostgreSQL"),
        ("price", "PRICE", "PRICE"),
        ("mscn", "MSCN", "MSCN"),
        ("factorjoin", "FactorJoin", "FactorJoin"),
        ("self_nofb", f"{MODEL_NAME} (w/o FB)", f"{MODEL_NAME} (w/o FB)"),
        ("self_fb", f"\\textbf{{{MODEL_NAME} (w/ FB)}}", f"**{MODEL_NAME} (w/ FB)**"),
    ]

    tex = [
        f"% Supplementary Table S3: Full Q50-Q99 tier-averaged quantiles across 24-tier SQL drift",
        "\\begin{table*}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{Tier-averaged Q-error quantiles ($Q_{50}$--$Q_{99}$) and $\\mathrm{GM\\text{-}Q}$ "
            "across the four WDB shift families and all 24 tiers (47,200 queries). Best value in every column per block is in \\textbf{bold}.}"
        ),
        "\\label{tab:supp_drift_quantiles}",
        *TABLE_SPACING_LINES,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Drift Family & Method & $Q_{50}$ $\\downarrow$ & $Q_{75}$ $\\downarrow$ & $Q_{90}$ $\\downarrow$ & $Q_{95}$ $\\downarrow$ & $Q_{99}$ $\\downarrow$ & $\\mathrm{GM\\text{-}Q}$ $\\downarrow$ \\\\",
        "\\midrule",
    ]
    md = [
        "## Supplementary Table S3: 24-Tier SQL Drift Full Q50–Q99 Quantiles by Family",
        "",
        "| Drift Family | Method | Q50 | Q75 | Q90 | Q95 | Q99 | GM-Q |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for f_idx, (fkey, flabel) in enumerate(fams):
        if f_idx > 0:
            tex.append("\\midrule")
        g = agg["overall"] if fkey == "overall" else agg["by_family"][fkey]
        f50 = _best_flags([g[ak]["mean_p50"] for ak, _, _ in arms], _fmt_q)
        f75 = _best_flags([g[ak]["mean_p75"] for ak, _, _ in arms], _fmt_q)
        f90 = _best_flags([g[ak]["mean_p90"] for ak, _, _ in arms], _fmt_q)
        f95 = _best_flags([g[ak]["mean_p95"] for ak, _, _ in arms], _fmt_q)
        f99 = _best_flags([g[ak]["mean_p99"] for ak, _, _ in arms], _fmt_q)
        fgm = _best_flags([g[ak]["mean_gmean"] for ak, _, _ in arms], _fmt_gm)

        for j, (ak, tex_m, md_m) in enumerate(arms):
            d = g[ak]
            f_col = flabel if j == 0 else ""
            tex.append(
                f"{f_col} & {tex_m} & "
                f"{_bold_best(_fmt_q(d['mean_p50']), f50[j], True)} & {_bold_best(_fmt_q(d['mean_p75']), f75[j], True)} & "
                f"{_bold_best(_fmt_q(d['mean_p90']), f90[j], True)} & {_bold_best(_fmt_q(d['mean_p95']), f95[j], True)} & "
                f"{_bold_best(_fmt_q(d['mean_p99']), f99[j], True)} & {_bold_best(_fmt_gm(d['mean_gmean']), fgm[j], True)} \\\\"
            )
            md.append(
                f"| {flabel} | {md_m} | {_fmt_q(d['mean_p50'])} | {_fmt_q(d['mean_p75'])} | {_fmt_q(d['mean_p90'])} | "
                f"{_fmt_q(d['mean_p95'])} | {_fmt_q(d['mean_p99'])} | {_fmt_gm(d['mean_gmean'])} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_tableS4_supp_ablation_3datasets(ablations: Dict[str, dict]) -> Tuple[str, str]:
    """Supplementary Table S4: Full per-dataset Q50-Q99 + Max + GM-Q + Holm p ablation across STATS/IMDB/ERGAST-F1."""
    order = [
        ("full", f"{MODEL_NAME} (Full)"),
        ("experts_equal", "Equal-3"),
        ("softmax_gate", "w/ Dense Softmax (a=1)"),
        ("no_memory", "w/o Schema-RAG"),
        ("memory_zscore_off", "w/o RAG Z-Scoring"),
        ("no_scheduler", "w/o Router \\& Veto"),
        ("t2_only", "Single Expert T2"),
        ("l_only", "Single Expert L"),
        ("n_only", "Single Expert N"),
        ("anchor_only", "Catalog Spine Only"),
        ("memory_only", "RAG-as-Candidate Only"),
    ]
    ds_list = [("stats", "STATS"), ("imdb", "IMDB"), ("ergastf1", "ERGAST-F1")]

    tex = [
        "% Supplementary Table S4: Full 3-dataset component ablation quantiles and Holm p-values",
        "\\begin{table*}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Complete per-dataset component ablation quantiles ($Q_{{50}}$--$Q_{{99}}$, Max), "
            f"$\\mathrm{{GM\\text{{-}}Q}}$, and Holm-corrected 2,000-draw paired cluster-bootstrap significance on $\\log Q$ "
            f"vs.\\ full \\texttt{{{MODEL_NAME}}} across STATS, IMDB, and ERGAST-F1. Best value in every quantile/$\\mathrm{{GM\\text{{-}}Q}}$ column per dataset is in \\textbf{{bold}}.}}"
        ),
        "\\label{tab:supp_ablation_3datasets}",
        *TABLE_SPACING_LINES,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrrrr}",
        "\\toprule",
        "Dataset & Variant & $Q_{50}$ & $Q_{75}$ & $Q_{90}$ & $Q_{95}$ & $Q_{99}$ & Max & $\\mathrm{GM\\text{-}Q}$ & $\\Delta\\log Q$ & $p_{\\text{boot}}$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    md = [
        "## Supplementary Table S4: Full 3-Dataset Ablation Quantiles & Significance",
        "",
        "| Dataset | Variant | Q50 | Q75 | Q90 | Q95 | Q99 | Max | GM-Q | d(log Q) vs Full | p_boot | p_Holm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for d_idx, (ds, ds_lbl) in enumerate(ds_list):
        if d_idx > 0:
            tex.append("\\midrule")
        v = ablations[ds]["variants"]
        sig = ablations[ds]["significance_vs_full"]
        ds_dicts = [v[vk] for vk, _ in order]
        f50 = _best_flags([d["q_p50"] for d in ds_dicts], _fmt_q)
        f75 = _best_flags([d["q_p75"] for d in ds_dicts], _fmt_q)
        f90 = _best_flags([d["q_p90"] for d in ds_dicts], _fmt_q)
        f95 = _best_flags([d["q_p95"] for d in ds_dicts], _fmt_q)
        f99 = _best_flags([d["q_p99"] for d in ds_dicts], _fmt_q)
        fmax = _best_flags([d["q_max"] for d in ds_dicts], _fmt_q)
        fgm = _best_flags([d["q_gmean"] for d in ds_dicts], _fmt_gm)

        for j, (vk, v_lbl) in enumerate(order):
            d = v[vk]
            d_col = ds_lbl if j == 0 else ""
            if vk == "full":
                dc_t, pb_t, ph_t = "---", "---", "---"
                dc_m, pb_m, ph_m = "—", "—", "—"
                v_tex = f"\\textbf{{{v_lbl}}}"
            else:
                s = sig[vk]
                lm_info = s["log_mae"]
                dc_t = _tex_signed(float(lm_info["delta"]))
                pb_t = _fmt_p(float(lm_info["p_boot"]), True)
                ph_t = _fmt_p(float(s["p_holm_log_mae"]), True)
                dc_m = f"{float(lm_info['delta']):+.3f}"
                pb_m = _fmt_p(float(lm_info["p_boot"]), False)
                ph_m = _fmt_p(float(s["p_holm_log_mae"]), False)
                v_tex = v_lbl.replace("_", "\\_")
            tex.append(
                f"{d_col} & {v_tex} & "
                f"{_bold_best(_fmt_q(d['q_p50']), f50[j], True)} & {_bold_best(_fmt_q(d['q_p75']), f75[j], True)} & "
                f"{_bold_best(_fmt_q(d['q_p90']), f90[j], True)} & {_bold_best(_fmt_q(d['q_p95']), f95[j], True)} & "
                f"{_bold_best(_fmt_q(d['q_p99']), f99[j], True)} & {_bold_best(_fmt_q(d['q_max']), fmax[j], True)} & "
                f"{_bold_best(_fmt_gm(d['q_gmean']), fgm[j], True)} & {dc_t} & {pb_t} & {ph_t} \\\\"
            )
            v_lbl_md = v_lbl.replace("\\&", "&")
            md.append(
                f"| {ds_lbl} | {v_lbl_md} | {_fmt_q(d['q_p50'])} | {_fmt_q(d['q_p75'])} | {_fmt_q(d['q_p90'])} | "
                f"{_fmt_q(d['q_p95'])} | {_fmt_q(d['q_p99'])} | {_fmt_q(d['q_max'])} | {_fmt_gm(d['q_gmean'])} | "
                f"{dc_m} | {pb_m} | {ph_m} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def build_tableS5_supp_drift_ablation(drift_st: dict, drift_pl: dict) -> Tuple[str, str]:
    """Supplementary Table S5: Complete 24-tier WDB SQL drift ablation (standalone & PG, w/o FB & w/ FB)."""
    order = [
        ("full", f"{MODEL_NAME} (Full)"),
        ("softmax_gate", "w/ Dense Softmax (a=1)"),
        ("no_memory", "w/o Schema-RAG"),
        ("memory_zscore_off", "w/o RAG Z-Scoring"),
        ("no_scheduler", "w/o Router \\& Veto"),
        ("no_q1_keep_veto", "w/o Q1 (Keep Veto)"),
        ("no_veto", "w/o Online Veto"),
        ("no_band_clamp", "w/o [lo, hi] Out-Clamp"),
        ("experts_equal", "Equal-3"),
        ("l_only", "Single Expert L"),
        ("t2_only", "Single Expert T2"),
        ("n_only", "Single Expert N"),
        ("anchor_only", "Spine Only"),
        ("memory_only", "RAG-as-Candidate Only"),
    ]
    blocks = [
        ("stats", f"Standalone {MODEL_NAME}", f"Standalone {MODEL_NAME}", drift_st),
        ("stats_planner", f"Plug-In {MODEL_NAME}@PG", f"Plug-In {MODEL_NAME}@PG", drift_pl),
    ]

    tex = [
        "% Supplementary Table S5: Full 24-tier SQL drift ablation across standalone & PG modes",
        "\\begin{table*}[!htb]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Complete 24-tier WDB SQL drift ablation (47,200 queries) for standalone \\texttt{{{MODEL_NAME}}} "
            f"and plug-in \\texttt{{{MODEL_NAME}@PG}} under zero-feedback (\\texttt{{w/o FB}}) and online-feedback (\\texttt{{w/ FB}}) modes. "
            f"Cells show mean tier $\\mathrm{{GM\\text{{-}}Q}}$ ($\\Delta\\log Q$ vs.\\ Full), mean $Q_{{50}}$, mean $Q_{{95}}$, "
            f"PG wins on $Q_{{95}}$, and tier W/T/L vs.\\ Full on $Q_{{95}}$ in \\texttt{{w/ FB}}. \\textbf{{Bold}} marks the best value per metric column in each mode block.}}"
        ),
        "\\label{tab:supp_drift_ablation}",
        *TABLE_SPACING_LINES,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        "Mode & Variant & w/o FB GM-Q ($\\Delta$) & w/o FB $Q_{50}$ & w/o FB $Q_{95}$ & w/o FB PG ($Q_{95}$) & w/ FB GM-Q ($\\Delta$) & w/ FB $Q_{50}$ & w/ FB $Q_{95}$ & w/ FB PG ($Q_{95}$) & w/ FB Full W/T/L \\\\",
        "\\midrule",
    ]
    md = [
        f"## Supplementary Table S5: Complete 24-Tier SQL Drift Ablation ({MODEL_NAME} & {MODEL_NAME}@PG)",
        "",
        "| Mode | Variant | w/o FB GM-Q (d_log) | w/o FB Q50 | w/o FB Q95 | w/o FB PG (Q95) | w/ FB GM-Q (d_log) | w/ FB Q50 | w/ FB Q95 | w/ FB PG (Q95) | w/ FB Full W/T/L (Q95) |",
        "|---|---|---:|---:|---:|:---:|---:|---:|---:|:---:|:---:|",
    ]

    for b_idx, (_, b_tex, b_md, rep) in enumerate(blocks):
        if b_idx > 0:
            tex.append("\\midrule")
        nf_m = rep["modes"]["no_fb"]
        fb_m = rep["modes"]["with_fb"]
        nf_full = nf_m["variants"]["full"]["families"]["overall"]
        fb_full = fb_m["variants"]["full"]["families"]["overall"]
        fb_full_tiers = {t["tier"]: float(t["q_p95"]) for t in fb_m["variants"]["full"]["tiers"]}

        nf_ovs = [nf_m["variants"][vk]["families"]["overall"] for vk, _ in order]
        fb_ovs = [fb_m["variants"][vk]["families"]["overall"] for vk, _ in order]
        fnf_gm = _best_flags([x["mean_gmean"] for x in nf_ovs], _fmt_gm)
        fnf_50 = _best_flags([x["mean_p50"] for x in nf_ovs], _fmt_q)
        fnf_95 = _best_flags([x["mean_p95"] for x in nf_ovs], _fmt_q)
        ffb_gm = _best_flags([x["mean_gmean"] for x in fb_ovs], _fmt_gm)
        ffb_50 = _best_flags([x["mean_p50"] for x in fb_ovs], _fmt_q)
        ffb_95 = _best_flags([x["mean_p95"] for x in fb_ovs], _fmt_q)

        for j, (vk, v_lbl) in enumerate(order):
            nf_ov = nf_ovs[j]
            fb_ov = fb_ovs[j]
            m_col = b_tex if j == 0 else ""

            nf_gm_s = _bold_best(_fmt_gm(nf_ov["mean_gmean"]), fnf_gm[j], True)
            fb_gm_s = _bold_best(_fmt_gm(fb_ov["mean_gmean"]), ffb_gm[j], True)
            nf_gm_m = _bold_best(_fmt_gm(nf_ov["mean_gmean"]), fnf_gm[j], False)
            fb_gm_m = _bold_best(_fmt_gm(fb_ov["mean_gmean"]), ffb_gm[j], False)

            if vk == "full":
                nf_cell_t, fb_cell_t = nf_gm_s, fb_gm_s
                nf_cell_m, fb_cell_m = nf_gm_m, fb_gm_m
                wtl_s, wtl_m = "---", "—"
                v_tex = f"\\textbf{{{v_lbl}}}"
            else:
                nf_d = float(nf_ov["mean_log_mae"]) - float(nf_full["mean_log_mae"])
                fb_d = float(fb_ov["mean_log_mae"]) - float(fb_full["mean_log_mae"])
                nf_cell_t = f"{nf_gm_s} ({_tex_signed(nf_d)})"
                fb_cell_t = f"{fb_gm_s} ({_tex_signed(fb_d)})"
                nf_cell_m = f"{nf_gm_m} ({nf_d:+.3f})"
                fb_cell_m = f"{fb_gm_m} ({fb_d:+.3f})"
                vk_tiers = {t["tier"]: float(t["q_p95"]) for t in fb_m["variants"][vk]["tiers"]}
                wb = sum(1 for tn, fv in fb_full_tiers.items() if fv < vk_tiers[tn] - 1e-6)
                wl = sum(1 for tn, fv in fb_full_tiers.items() if vk_tiers[tn] < fv - 1e-6)
                wt = len(fb_full_tiers) - wb - wl
                wtl_s = f"{wb}/{wt}/{wl}"
                wtl_m = wtl_s
                v_tex = v_lbl.replace("_", "\\_")

            tex.append(
                f"{m_col} & {v_tex} & {nf_cell_t} & {_bold_best(_fmt_q(nf_ov['mean_p50']), fnf_50[j], True)} & "
                f"{_bold_best(_fmt_q(nf_ov['mean_p95']), fnf_95[j], True)} & {nf_ov['wins_q95_vs_pg']}/24 & "
                f"{fb_cell_t} & {_bold_best(_fmt_q(fb_ov['mean_p50']), ffb_50[j], True)} & "
                f"{_bold_best(_fmt_q(fb_ov['mean_p95']), ffb_95[j], True)} & {fb_ov['wins_q95_vs_pg']}/24 & {wtl_s} \\\\"
            )
            v_lbl_md = v_lbl.replace("\\&", "&")
            md.append(
                f"| {b_md} | {v_lbl_md} | {nf_cell_m} | {_fmt_q(nf_ov['mean_p50'])} | "
                f"{_fmt_q(nf_ov['mean_p95'])} | {nf_ov['wins_q95_vs_pg']}/24 | {fb_cell_m} | "
                f"{_fmt_q(fb_ov['mean_p50'])} | {_fmt_q(fb_ov['mean_p95'])} | {fb_ov['wins_q95_vs_pg']}/24 | {wtl_m} |"
            )

    tex += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(md), "\n".join(tex)


def main() -> None:
    os.makedirs(TABLES_DIR, exist_ok=True)
    for old_tex in glob.glob(os.path.join(TABLES_DIR, "*.tex")):
        os.remove(old_tex)

    eval_reports = {
        k: _load_json(os.path.join(k, "evaluate_report.json"))
        for k in ("stats", "stats_planner", "imdb", "ergastf1")
    }
    planner_train = _load_json(os.path.join("stats_planner", "train_report.json"))
    plugin_rep = _load_json(os.path.join("plugin", "plugin_report.json"))
    drift_rep = _load_json(os.path.join("drift_baselines", "drift_baselines_report.json"))
    eq_comp = _load_json("experts_equal_comparison.json")
    ablations = {
        k: _load_json(os.path.join(k, "ablation.json"))
        for k in ("stats", "imdb", "ergastf1")
    }
    seeds = {k: _load_json(os.path.join(k, "seed_study.json")) for k in ("stats", "imdb", "ergastf1")}
    drift_st = _load_json(os.path.join("stats", "drift_ablation_standalone.json"))
    drift_pl = _load_json(os.path.join("stats", "drift_ablation_planner.json"))
    perror_reps = {
        k: _load_json(os.path.join("perror", k, "perror_report.json"))
        for k in ("stats", "ergastf1", "imdb", "joblight")
    }

    builders = [
        ("tab1_main_benchmarks.tex", build_table1(eval_reports)),
        ("tab2_plugin_mounting.tex", build_table2_plugin(plugin_rep)),
        ("tab4_boundary_and_ablation.tex", build_table4_boundary_ablation(eq_comp, ablations)),
        ("tab5_deployment_and_seeds.tex", build_table5_deployment_seeds(seeds, eval_reports)),
        ("tab6_perror_e2e.tex", build_table6_perror(perror_reps)),
        ("tabS1_supp_pg_drift.tex", build_tableS1_supp(eval_reports, eq_comp, plugin_rep, planner_train)),
        ("tabS2_supp_plugin_quantiles.tex", build_tableS2_supp_plugin_quantiles(plugin_rep)),
        ("tabS3_supp_drift_quantiles.tex", build_tableS3_supp_drift_quantiles(drift_rep)),
        ("tabS4_supp_ablation_3datasets.tex", build_tableS4_supp_ablation_3datasets(ablations)),
        ("tabS5_supp_drift_ablation.tex", build_tableS5_supp_drift_ablation(drift_st, drift_pl)),
    ]

    md_sections = [
        f"# {MODEL_NAME} Paper Tables (Elsevier *Information Systems*)",
        "",
        f"> Paper Title: *{MODEL_NAME}: Risk-Hedged Sparse Gating over Heterogeneous Experts for Drift-Resilient Cardinality Estimation*.",
        "> Auto-generated by `universal/adace/adacev9/tools/generate_paper_tables.py`.",
        "",
    ]
    for fname, (md_text, tex_text) in builders:
        if "nan" in tex_text.lower().split() or "NaN" in tex_text:
            raise ValueError(f"NaN found in {fname}")
        p_tex = os.path.join(TABLES_DIR, fname)
        with open(p_tex, "w", encoding="utf-8") as fh:
            fh.write(tex_text + "\n")
        md_sections.append(md_text)
        md_sections.append("")

    md_path = os.path.join(TABLES_DIR, "PAPER_TABLES.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_sections))
    print(f"wrote {len(builders)} LaTeX tables + {md_path}")


if __name__ == "__main__":
    main()

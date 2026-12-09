"""Collate per-dataset reports into one markdown block (README / paper table).

    python -m universal.adace.adacev9.tools.summarize --out results/SUMMARY.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.config import RESULTS_ROOT

ORDER = ["v8-anchor", "v9-anchor", "PG", "PG+EqualArith", "PG+EqualLog",
         "PRICE", "PRICE+EqualArith", "PRICE+EqualLog", "FactorJoin", "MSCN",
         "L_only", "T2_only", "N_only", "AdaCE-v9"]


def _fmt(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS_ROOT)
    ap.add_argument("--runs", default="stats,stats_planner,imdb,ergastf1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lines: List[str] = []
    lines.append("| run | system | median | mean | p90 | CVaR(log) | acc@1.5 |")
    lines.append("|---|---|---|---|---|---|---|")
    for run in [r for r in args.runs.split(",") if r]:
        p = os.path.join(args.results, run, "evaluate_report.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        for key in ORDER:
            if key not in d or not isinstance(d[key], dict):
                continue
            s = d[key]
            lines.append(f"| {run} | {key} | {_fmt(s['q_median'])} | {_fmt(s['q_mean'])} | "
                         f"{_fmt(s['q_p90'])} | {s['cvar_log']:.2f} | {s['acc50']:.3f} |")
        q = d.get("quadrants", {})
        extra = d.get("v8-anchor", {}).get("fallback_pred_share")
        lines.append(f"| {run} | _routing_ | Q1 {q.get('1', 0):.0%} | Q2 {q.get('2', 0):.0%} | "
                     f"Q3 {q.get('3', 0):.0%} | mem-cov {d.get('memory_coverage', 0):.0%} | "
                     f"v8-fallback {extra if extra is None else f'{extra:.1%}'} |")

    drift = os.path.join(args.results, "stats", "drift_report.json")
    if os.path.exists(drift):
        dd = json.load(open(drift, encoding="utf-8"))
        lines.append("")
        lines.append(f"drift 24 tiers: v9 not-worse {dd['v9_ties_or_wins']}; "
                     f"mean dCVaR(v9-base) {dd['mean_delta_cvar_v9']:+.2f}; "
                     f"mean median {dd['mean_median_v9']:.0f} vs base {dd['mean_median_base']:.0f}")

    abl = os.path.join(args.results, "stats", "ablation.json")
    if os.path.exists(abl):
        ab = json.load(open(abl, encoding="utf-8"))["variants"]
        lines.append("")
        lines.append("| ablation | median | CVaR(log) |")
        lines.append("|---|---|---|")
        for k, v in ab.items():
            lines.append(f"| {k} | {_fmt(v['q_median'])} | {v['cvar_log']:.3f} |")

    text = "\n".join(lines)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"[saved] {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()

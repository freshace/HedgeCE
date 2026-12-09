"""Compare unguarded static ``experts_equal`` vs full ``AdaCE-v9`` without retraining.

Evaluates both on:
1. All four main test workloads (``stats``, ``stats_planner``, ``imdb``, ``ergastf1``)
   with 2,000-draw paired template-cluster bootstrap significance.
2. Full 24-tier WDB SQL drift (``--limit 0``, 47,213 queries) for both ``stats`` and
   ``stats_planner``, comparing:
   - ``experts_equal`` (static equal average of L/T2/N + physical [lo, hi] clamp)
   - ``experts_equal_feedback`` (static equal average + online DriftMonitor veto)
   against verbatim saved ``AdaCE-v9`` (no-feedback and ``--feedback``) & PG.

Usage::

    python -m universal.adace.adacev9.tools.compare_experts_equal
"""
from __future__ import annotations

import json
import math
import os
import sys
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import load_workload
from universal.adace.adacev9.drift_sql import TIERS, load_tier_rows, load_tier_sql
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, cvar_log, qerror, seed_of, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.scheduler import DriftMonitor
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql

RUNS: Tuple[Tuple[str, str], ...] = (
    ("stats", "stats"),
    ("stats", "stats_planner"),
    ("imdb", "imdb"),
    ("ergastf1", "ergastf1"),
)

DRIFT_RUNS: Tuple[Tuple[str, str, str, str], ...] = (
    ("stats", "stats", "drift_sql_report.json", "drift_sql_report_feedback.json"),
    ("stats", "stats_planner", "drift_sql_report_stats_planner.json", "drift_sql_report_feedback_stats_planner.json"),
)


def _family_of(tier: str) -> str:
    return tier.split("__", 1)[0]


def _load_system(dataset: str, run_name: str, results_root: str) -> Tuple[Catalog, V9Config, AdaCEv9]:
    run_dir = os.path.join(results_root, run_name)
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config(dataset=dataset)
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    return cat, cfg, sysm


def _load_tier_specs(tier: str) -> Optional[Tuple[List, np.ndarray, np.ndarray]]:
    rows = load_tier_rows(tier)
    stmts = load_tier_sql(tier)
    specs, truth, base_log = [], [], []
    for r in rows:
        idx = int(r["i"])
        if not (0 <= idx < len(stmts)):
            continue
        spec = parse_sql(stmts[idx])
        if not spec.tables or r.get("truth") is None or r.get("base_log") is None:
            continue
        specs.append(spec)
        truth.append(float(r["truth"]))
        base_log.append(float(r["base_log"]))
    if not specs:
        return None
    truth_arr = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
    base_arr = np.maximum(np.asarray(base_log, dtype=np.float64), 0.0)
    return specs, truth_arr, base_arr


def eval_static_runs(results_root: str = RESULTS_ROOT, n_boot: int = 2000) -> Dict[str, dict]:
    """Compare ``experts_equal`` vs ``AdaCE-v9`` on all four main test workloads."""
    out: Dict[str, dict] = {}
    for dataset, run_name in RUNS:
        cat, cfg, sysm = _load_system(dataset, run_name, results_root)
        test = load_workload(dataset, "test")
        truth = np.maximum(test.truth, 1.0)
        groups = np.array([zlib.crc32(s.template_key().encode()) & 0x7FFFFFFF for s in test.specs])
        override = (
            np.log(np.maximum(np.asarray(test.ref_est, dtype=np.float64), 1.0))
            if getattr(cfg, "anchor_source", "endogenous") == "planner"
            else None
        )
        pack = featurize(test.specs, cat, sysm.anchor, anchor_log_override=override)
        state = sysm.prepare(pack, need_memory=False)
        eq_log = (state["l_log"] + state["t2_log"] + state["n_log"]) / 3.0
        eq_y = np.exp(AdaCEv9._clamp(eq_log, pack.lo, pack.hi))
        full_pred = sysm.predict_pack(pack)
        full_y = full_pred.y

        eval_path = os.path.join(results_root, run_name, "evaluate_report.json")
        eval_report = json.load(open(eval_path, encoding="utf-8"))
        saved_cvar = float(eval_report["AdaCE-v9"]["cvar_log"])
        recomputed = summarize(full_y, truth)
        if abs(recomputed["cvar_log"] - saved_cvar) > 1e-4:
            raise RuntimeError(
                f"{run_name}: recomputed AdaCE-v9 CVaR {recomputed['cvar_log']:.6f} != saved {saved_cvar:.6f}"
            )

        sig_cvar = cluster_bootstrap_delta(
            full_y, eq_y, truth, groups, n_boot=n_boot, seed=seed_of(dataset, "v9-vs", "experts_equal"), stat="cvar_log"
        )
        sig_med = cluster_bootstrap_delta(
            full_y,
            eq_y,
            truth,
            groups,
            n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-median", "experts_equal"),
            stat="median",
        )
        sig_lmae = cluster_bootstrap_delta(
            full_y,
            eq_y,
            truth,
            groups,
            n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-lmae", "experts_equal"),
            stat="log_mae",
        )
        sig_q95 = cluster_bootstrap_delta(
            full_y,
            eq_y,
            truth,
            groups,
            n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-q95", "experts_equal"),
            stat="q95",
        )
        sig_cvar["median"] = sig_med
        sig_cvar["log_mae"] = sig_lmae
        sig_cvar["q95"] = sig_q95
        eq_sum = summarize(eq_y, truth)
        out[run_name] = {
            "dataset": dataset,
            "n_test": int(len(truth)),
            "AdaCE-v9": eval_report["AdaCE-v9"],
            "experts_equal": eq_sum,
            "v9_minus_experts_equal": sig_cvar,
        }
        print(
            f"[static] {run_name:14s}  eq {eq_sum['q_median']:.2f}/{eq_sum['cvar_log']:.3f}/{eq_sum['acc50']:.3f}  "
            f"v9 {recomputed['q_median']:.2f}/{recomputed['cvar_log']:.3f}/{recomputed['acc50']:.3f}  "
            f"dCVaR(v9-eq) {sig_cvar['delta']:+.3f} [{sig_cvar['ci_lo']:+.3f},{sig_cvar['ci_hi']:+.3f}] "
            f"p={sig_cvar['p_boot']:.4f}",
            flush=True,
        )
    return out


def _aggregate_drift(rows: List[dict]) -> dict:
    families = ("value", "table", "column", "label")
    by_family: Dict[str, dict] = {}
    for fam in families:
        sub = [r for r in rows if r["family"] == fam]
        by_family[fam] = _summarize_group(sub)
    return {"overall": _summarize_group(rows), "by_family": by_family}


def _summarize_group(rows: List[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    keys_sys = ("pg", "anchor", "experts_equal", "experts_equal_fb", "v9_nofb", "v9_fb")
    out: Dict[str, object] = {"n_tiers": n, "n_queries": int(sum(r["n"] for r in rows))}
    for k in keys_sys:
        out[f"{k}_mean_cvar"] = float(np.mean([r[k]["cvar_log"] for r in rows]))
        out[f"{k}_mean_log_mae"] = float(np.mean([r[k]["log_mae"] for r in rows]))
        out[f"{k}_mean_gmean"] = float(np.mean([r[k].get("q_gmean", math.exp(r[k]["log_mae"])) for r in rows]))
        out[f"{k}_mean_median"] = float(np.mean([r[k]["q_median"] for r in rows]))
        out[f"{k}_mean_acc50"] = float(np.mean([r[k]["acc50"] for r in rows]))
        for pk in ("p50", "p75", "p90", "p95", "p99"):
            qk = f"q_{pk}"
            if all(qk in r[k] for r in rows):
                out[f"{k}_mean_{pk}"] = float(np.mean([r[k][qk] for r in rows]))

    for label, cand_key in (
        ("eq", "experts_equal"),
        ("eq_fb", "experts_equal_fb"),
        ("v9_nofb", "v9_nofb"),
        ("v9_fb", "v9_fb"),
    ):
        d_pg = [r[cand_key]["cvar_log"] - r["pg"]["cvar_log"] for r in rows]
        d_anc = [r[cand_key]["cvar_log"] - r["anchor"]["cvar_log"] for r in rows]
        worse_pg = [r["tier"] for r, d in zip(rows, d_pg) if d > 1e-6]
        worse_anc = [r["tier"] for r, d in zip(rows, d_anc) if d > 1e-6]
        out[f"{label}_wins_vs_pg"] = f"{n - len(worse_pg)}/{n}"
        out[f"{label}_worse_pg"] = worse_pg
        out[f"{label}_mean_dCVaR_vs_pg"] = float(np.mean(d_pg))
        out[f"{label}_wins_vs_anc"] = f"{n - len(worse_anc)}/{n}"
        out[f"{label}_worse_anc"] = worse_anc
        out[f"{label}_mean_dCVaR_vs_anc"] = float(np.mean(d_anc))
        # Q-error log_mae & Q95 win counts
        d_pg_lm = [r[cand_key]["log_mae"] - r["pg"]["log_mae"] for r in rows]
        d_anc_lm = [r[cand_key]["log_mae"] - r["anchor"]["log_mae"] for r in rows]
        d_pg_95 = [r[cand_key]["q_p95"] - r["pg"]["q_p95"] for r in rows]
        d_pg_99 = [r[cand_key]["q_p99"] - r["pg"]["q_p99"] for r in rows]
        out[f"{label}_wins_log_mae_vs_pg"] = f"{sum(1 for d in d_pg_lm if d <= 1e-6)}/{n}"
        out[f"{label}_wins_log_mae_vs_anc"] = f"{sum(1 for d in d_anc_lm if d <= 1e-6)}/{n}"
        out[f"{label}_wins_q95_vs_pg"] = f"{sum(1 for d in d_pg_95 if d <= 1e-6)}/{n}"
        out[f"{label}_wins_q99_vs_pg"] = f"{sum(1 for d in d_pg_99 if d <= 1e-6)}/{n}"

    out["v9_fb_minus_eq_mean_dCVaR"] = float(
        np.mean([r["v9_fb"]["cvar_log"] - r["experts_equal"]["cvar_log"] for r in rows])
    )
    out["v9_fb_wins_vs_eq"] = sum(
        1 for r in rows if r["v9_fb"]["cvar_log"] <= r["experts_equal"]["cvar_log"] + 1e-6
    )
    out["v9_fb_wins_log_mae_vs_eq"] = sum(
        1 for r in rows if r["v9_fb"]["log_mae"] <= r["experts_equal"]["log_mae"] + 1e-6
    )
    out["v9_fb_wins_q95_vs_eq"] = sum(
        1 for r in rows if r["v9_fb"]["q_p95"] <= r["experts_equal"]["q_p95"] + 1e-6
    )
    out["v9_nofb_minus_eq_mean_dCVaR"] = float(
        np.mean([r["v9_nofb"]["cvar_log"] - r["experts_equal"]["cvar_log"] for r in rows])
    )
    return out


def eval_drift_runs(results_root: str = RESULTS_ROOT) -> Dict[str, dict]:
    """Compare ``experts_equal`` (+optional feedback) vs ``AdaCE-v9`` on all 24 SQL drift tiers."""
    parsed_tiers = {tier: _load_tier_specs(tier) for tier in TIERS}
    out: Dict[str, dict] = {}
    for dataset, run_name, r_nofb_file, r_fb_file in DRIFT_RUNS:
        cat, cfg, sysm = _load_system(dataset, run_name, results_root)
        use_planner = getattr(cfg, "anchor_source", "endogenous") == "planner"
        rep_nofb = json.load(open(os.path.join(results_root, dataset, r_nofb_file), encoding="utf-8"))
        rep_fb = json.load(open(os.path.join(results_root, dataset, r_fb_file), encoding="utf-8"))
        rows_nofb = {r["tier"]: r for r in rep_nofb["rows"]}
        rows_fb = {r["tier"]: r for r in rep_fb["rows"]}

        tier_rows: List[dict] = []
        for tier in TIERS:
            loaded = parsed_tiers[tier]
            if loaded is None:
                continue
            specs, truth, base_log = loaded
            ov = base_log if use_planner else None
            pack = featurize(specs, cat, sysm.anchor, anchor_log_override=ov)
            state = sysm.prepare(pack, need_memory=False)
            anchor_log = pack.anchor_log
            eq_raw = (state["l_log"] + state["t2_log"] + state["n_log"]) / 3.0

            # 1) Static unguarded experts_equal
            eq_clamped = AdaCEv9._clamp(eq_raw, pack.lo, pack.hi)
            eq_sum = summarize(np.exp(eq_clamped), truth)

            # 2) experts_equal + sequential DriftMonitor evidence_veto
            mon = DriftMonitor(sysm.cfg.scheduler)
            llo = np.log(np.maximum(pack.lo, 1.0))
            lhi = np.log(np.maximum(pack.hi, 1.0))
            blo, bhi = np.minimum(llo, lhi), np.maximum(llo, lhi)
            eq_fb_log = np.empty(len(truth), dtype=np.float64)
            for i in range(len(truth)):
                vetoed = float(anchor_log[i]) + sysm.scheduler.evidence_veto(
                    float(eq_raw[i] - anchor_log[i]), mon
                )
                eq_fb_log[i] = float(np.clip(vetoed, blo[i], bhi[i]))
                mon.update(math.log(truth[i]) - float(anchor_log[i]))
            eq_fb_sum = summarize(np.exp(eq_fb_log), truth)

            # Verify alignment against saved drift_sql reports
            r0 = rows_nofb[tier]
            r1 = rows_fb[tier]
            anc_cvar = float(cvar_log(qerror(np.exp(anchor_log), truth)))
            if abs(anc_cvar - float(r1["anchor"]["cvar_log"])) > 1e-4:
                raise RuntimeError(
                    f"{run_name}/{tier}: anchor CVaR {anc_cvar:.5f} != saved {r1['anchor']['cvar_log']:.5f}"
                )

            tier_rows.append(
                {
                    "tier": tier,
                    "family": _family_of(tier),
                    "n": int(len(truth)),
                    "pg": r1["base"],
                    "anchor": r1["anchor"],
                    "experts_equal": eq_sum,
                    "experts_equal_fb": eq_fb_sum,
                    "v9_nofb": r0["v9"],
                    "v9_fb": r1["v9"],
                    "quads_fb": r1.get("quads", {}),
                }
            )
            print(
                f"[drift:{run_name}] {tier:32s} PG {r1['base']['cvar_log']:5.2f}  "
                f"eq {eq_sum['cvar_log']:5.2f}  eq+fb {eq_fb_sum['cvar_log']:5.2f}  "
                f"v9 {r0['v9']['cvar_log']:5.2f}  v9+fb {r1['v9']['cvar_log']:5.2f}",
                flush=True,
            )

        agg = _aggregate_drift(tier_rows)
        ov_s = agg["overall"]
        print(
            f"==> {run_name} overall: eq wins PG {ov_s['eq_wins_vs_pg']} ({ov_s['eq_mean_dCVaR_vs_pg']:+.3f}), "
            f"v9+fb wins PG {ov_s['v9_fb_wins_vs_pg']} ({ov_s['v9_fb_mean_dCVaR_vs_pg']:+.3f}), "
            f"v9+fb wins vs eq {ov_s['v9_fb_wins_vs_eq']}/{ov_s['n_tiers']} "
            f"({ov_s['v9_fb_minus_eq_mean_dCVaR']:+.3f})",
            flush=True,
        )
        out[run_name] = {"dataset": dataset, "run": run_name, "summary": agg, "rows": tier_rows}
    return out


def main() -> None:
    res = {"static": eval_static_runs(), "drift_24tiers": eval_drift_runs()}
    out_path = os.path.join(RESULTS_ROOT, "experts_equal_comparison.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

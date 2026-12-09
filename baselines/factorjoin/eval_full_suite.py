"""Comprehensive, read-only-against-adacev9 evaluation of FactorJoin (SIGMOD 2023).

Evaluates the retrained official-spec FactorJoin models (n_dim_dist=2, n_bins=200)
across the exact same three suites reported in the HedgeCE manuscript:
  1. Static benchmarks: STATS (N=2,749), IMDB (N=766), ERGAST-F1 (N=1,422)
  2. Zero-retrain 24-tier WDB SQL drift on STATS (N=47,200 + disjoint check)
  3. End-to-end PostgreSQL 16.6 Plan-error (P-error) across 3,021 multi-table
     queries (STATS 1,813 / ERGAST-F1 802 / IMDB 406) + JOB-Light (67)

Writes all outputs strictly inside ``baselines/factorjoin/results/``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FJ_DIR = os.path.dirname(os.path.abspath(__file__))
FJ_CODE = os.path.join(FJ_DIR, "code")
ROOT_DIR = os.path.abspath(os.path.join(FJ_DIR, "..", "..", "..", ".."))
for _p in (ROOT_DIR, FJ_CODE, FJ_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_ergastf1 import preprocess_query as prep_ergastf1
from eval_imdb766 import preprocess_query as prep_imdb
from eval_stats import preprocess_query as prep_stats

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config, WORKLOAD_ROOT
from universal.adace.adacev9.data.workloads import canonical_sql_sig, load_workload
from universal.adace.adacev9.drift_sql import TIERS
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, holm, qerror, summarize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.tools.drift_baselines import _load_tier_specs_full, canon_wdb_sql
from universal.adace.adacev9.tools.eval_perror import (
    PG_FUZZ_FLOOR,
    _cluster_boot_perror,
    _perror_stats,
    connect_pg,
    explain_plan,
    format_rows_hint,
    shape_hints,
    shape_parts,
)

RESULTS_DIR = os.path.join(FJ_DIR, "results")
OUT_JSON = os.path.join(RESULTS_DIR, "factorjoin_full_eval_20261208.json")

MODEL_FILES = {
    "stats": "model_stats_greedy_200.pkl",
    "imdb": "model_imdb-light_fixed_start_key_200.pkl",
    "joblight": "model_imdb-light_fixed_start_key_200.pkl",
    "ergastf1": "model_ergastf1_greedy_200.pkl",
}

PREPROCESSORS = {
    "stats": prep_stats,
    "imdb": prep_imdb,
    "joblight": prep_imdb,
    "ergastf1": prep_ergastf1,
}


def load_fj_model(ds: str):
    import gzip
    base_ds = "imdb" if ds == "joblight" else ds
    mp = os.path.join(FJ_DIR, "models", MODEL_FILES[base_ds])
    if not os.path.exists(mp) and os.path.exists(mp + ".gz"):
        mp = mp + ".gz"
    if not os.path.exists(mp):
        raise FileNotFoundError(f"Missing FactorJoin model: {mp}")
    opener = gzip.open if mp.endswith(".gz") else open
    with opener(mp, "rb") as fh:
        be = pickle.load(fh)
    for t, bn in (be.bns or {}).items():
        bn.init_inference_method()
    return be, mp


def _load_hedgece_preds_and_check(ds: str, specs, truth: np.ndarray) -> np.ndarray:
    cat = Catalog.load(os.path.join(CATALOG_ROOT, ds))
    cfg = V9Config.load(os.path.join(RESULTS_ROOT, ds, "config.json"))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(RESULTS_ROOT, ds, "model"))
    pred = sysm.predict(specs).y
    rep = json.load(open(os.path.join(RESULTS_ROOT, ds, "evaluate_report.json"), encoding="utf-8"))
    ref_gmean = float(rep["AdaCE-v9"]["q_gmean"])
    got_gmean = float(summarize(pred, truth)["q_gmean"])
    if abs(got_gmean - ref_gmean) > 1e-4:
        raise RuntimeError(f"HedgeCE parity mismatch on {ds}: {got_gmean:.6f} vs {ref_gmean:.6f}")
    return pred


def eval_static(datasets: Sequence[str]) -> dict:
    out: dict = {}
    for ds in datasets:
        if ds == "joblight":
            continue
        t0 = time.time()
        be, mp = load_fj_model(ds)
        prep = PREPROCESSORS[ds]
        wk = load_workload(ds, "test")
        sqls = [sp.sql for sp in wk.specs]
        truth = np.maximum(wk.truth, 1.0)
        pg_est = np.maximum(wk.ref_est, 1.0)
        clusters = np.array([sp.template_key() for sp in wk.specs])

        # Warmup 20 queries cleanly before timing
        q_prepped = [prep(s) for s in sqls]
        for q in q_prepped[:20]:
            try:
                be.get_cardinality_bound_one(q)
            except Exception:
                pass

        preds = np.empty(len(sqls), dtype=np.float64)
        lats_ms = np.empty(len(sqls), dtype=np.float64)
        errs: Dict[str, int] = {}
        n_covered = 0
        for i, q in enumerate(q_prepped):
            ts = time.perf_counter()
            try:
                val = be.get_cardinality_bound_one(q)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(f"invalid_val:{val}")
                preds[i] = max(float(val), 1.0)
                n_covered += 1
            except Exception as exc:
                k = f"{type(exc).__name__}: {str(exc)[:80]}"
                errs[k] = errs.get(k, 0) + 1
                preds[i] = 1.0
            lats_ms[i] = (time.perf_counter() - ts) * 1e3

        np.save(os.path.join(RESULTS_DIR, f"factorjoin_static_{ds}_preds.npy"), preds)
        summ = summarize(preds, truth)
        summ["coverage"] = float(n_covered / len(sqls))
        summ["n_errors"] = int(len(sqls) - n_covered)
        summ["errors"] = errs
        summ["model_file"] = os.path.basename(mp)
        summ["model_size_mb"] = round(os.path.getsize(mp) / (1024.0 * 1024.0), 2)
        summ["lat_p50_ms"] = float(np.percentile(lats_ms, 50))
        summ["lat_mean_ms"] = float(np.mean(lats_ms))
        summ["lat_p99_ms"] = float(np.percentile(lats_ms, 99))
        summ["eval_seconds"] = round(time.time() - t0, 2)

        y_hedge = _load_hedgece_preds_and_check(ds, wk.specs, truth)
        summ["vs_hedgece_log_q"] = cluster_bootstrap_delta(preds, y_hedge, truth, clusters, stat="log_mae")
        summ["vs_pg_log_q"] = cluster_bootstrap_delta(preds, pg_est, truth, clusters, stat="log_mae")
        summ["hedgece_summary"] = summarize(y_hedge, truth)
        summ["pg_summary"] = summarize(pg_est, truth)
        out[ds] = summ
        print(
            f"[static:{ds}] cov={n_covered}/{len(sqls)} Q50={summ['q_p50']:.2f} "
            f"Q90={summ['q_p90']:.2f} Q95={summ['q_p95']:.2f} Q99={summ['q_p99']:.2f} "
            f"Max={summ['q_max']:.1f} Mean={summ['q_mean']:.2f} GM-Q={summ['q_gmean']:.3f} "
            f"Lat50={summ['lat_p50_ms']:.2f}ms (vs HedgeCE p={summ['vs_hedgece_log_q']['p_boot']:.4f})",
            flush=True,
        )
    return out


def eval_drift() -> dict:
    be, mp = load_fj_model("stats")
    prep = PREPROCESSORS["stats"]
    rep_base = json.load(open(os.path.join(RESULTS_ROOT, "drift_baselines", "drift_baselines_report.json"), encoding="utf-8"))
    base_rows = {r["tier"]: r for r in rep_base["rows"]}

    # Also build canonical STATS training-pool signatures for the disjoint (46,851) subset check
    from universal.adace.adacev9.tools.audit_repro_claims import _dedup_pool_sigs
    pool_sigs = _dedup_pool_sigs("stats")

    cache_sql: Dict[str, float] = {}
    tier_results: List[dict] = []
    disjoint_tier_results: List[dict] = []
    t0_all = time.time()

    for tier in TIERS:
        fam = tier.split("__", 1)[0]
        specs, raw_sqls, truth, _base_log = _load_tier_specs_full(tier)
        preds = np.empty(len(raw_sqls), dtype=np.float64)
        n_cov = 0
        errs: Dict[str, int] = {}
        t0 = time.time()

        for i, raw in enumerate(raw_sqls):
            q_canon = canon_wdb_sql(raw)
            q = prep(q_canon)
            if q in cache_sql:
                preds[i] = cache_sql[q]
                n_cov += 1
                continue
            try:
                val = be.get_cardinality_bound_one(q)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(f"invalid_val:{val}")
                est = max(float(val), 1.0)
                cache_sql[q] = est
                preds[i] = est
                n_cov += 1
            except Exception as exc:
                k = f"{type(exc).__name__}: {str(exc)[:80]}"
                errs[k] = errs.get(k, 0) + 1
                preds[i] = 1.0

        s_fj = summarize(preds, truth)
        s_fj["coverage"] = float(n_cov / len(raw_sqls))
        s_fj["log10_q50"] = float(math.log10(max(s_fj["q_p50"], 1.0)))
        s_fj["log10_q95"] = float(math.log10(max(s_fj["q_p95"], 1.0)))
        br = base_rows[tier]

        tier_results.append({
            "tier": tier,
            "family": fam,
            "n": len(raw_sqls),
            "covered": n_cov,
            "seconds": round(time.time() - t0, 2),
            "errors": errs,
            "factorjoin": s_fj,
            "pg": br["pg"],
            "price": br["price"],
            "mscn": br["mscn"],
            "equal3": br["experts_equal_self"],
            "hedgece_nofb": br["self_nofb"],
            "hedgece_fb": br["self_fb"],
        })

        # Strictly disjoint subset excluding pool signatures
        dis_mask = np.array([canonical_sql_sig(sp) not in pool_sigs for sp in specs], dtype=bool)
        if np.any(dis_mask):
            sd = summarize(preds[dis_mask], truth[dis_mask])
            disjoint_tier_results.append({"tier": tier, "family": fam, "n": int(dis_mask.sum()), "factorjoin": sd})

        print(
            f"[drift:{tier}] n={len(raw_sqls)} cov={n_cov} FJ(GM={s_fj['q_gmean']:.2f}, Q95={s_fj['q_p95']:.1f}, Q99={s_fj['q_p99']:.1f}) "
            f"| HedgeCE+FB(GM={br['self_fb']['q_gmean']:.2f}, Q95={br['self_fb']['q_p95']:.1f}, Q99={br['self_fb']['q_p99']:.1f})",
            flush=True,
        )

    def _agg(sub: List[dict]) -> dict:
        out = {"n_tiers": len(sub), "n_queries": int(sum(r["n"] for r in sub))}
        for m in ("pg", "price", "mscn", "equal3", "hedgece_nofb", "hedgece_fb", "factorjoin"):
            vals = [r[m] for r in sub]
            out[m] = {
                "mean_q50": float(np.mean([v["q_p50"] for v in vals])),
                "mean_log10_q50": float(np.mean([math.log10(max(v["q_p50"], 1.0)) for v in vals])),
                "mean_gmean": float(np.mean([v["q_gmean"] for v in vals])),
                "mean_q95": float(np.mean([v["q_p95"] for v in vals])),
                "mean_log10_q95": float(np.mean([math.log10(max(v["q_p95"], 1.0)) for v in vals])),
                "mean_q99": float(np.mean([v["q_p99"] for v in vals])),
            }
        # Win counts: HedgeCE+FB vs FactorJoin, and FactorJoin vs PG/PRICE/MSCN
        w_h_q95 = sum(1 for r in sub if r["hedgece_fb"]["q_p95"] < r["factorjoin"]["q_p95"] - 1e-9)
        w_h_q99 = sum(1 for r in sub if r["hedgece_fb"]["q_p99"] < r["factorjoin"]["q_p99"] - 1e-9)
        w_h_gm = sum(1 for r in sub if r["hedgece_fb"]["q_gmean"] < r["factorjoin"]["q_gmean"] - 1e-9)
        w_h_q50 = sum(1 for r in sub if r["hedgece_fb"]["q_p50"] < r["factorjoin"]["q_p50"] - 1e-9)
        w_fj_pg_q95 = sum(1 for r in sub if r["factorjoin"]["q_p95"] < r["pg"]["q_p95"] - 1e-9)
        w_fj_pr_q95 = sum(1 for r in sub if r["factorjoin"]["q_p95"] < r["price"]["q_p95"] - 1e-9)
        w_fj_ms_q95 = sum(1 for r in sub if r["factorjoin"]["q_p95"] < r["mscn"]["q_p95"] - 1e-9)
        out["wins_hedgece_fb_vs_fj"] = {"q50": w_h_q50, "gm_q": w_h_gm, "q95": w_h_q95, "q99": w_h_q99, "of": len(sub)}
        out["wins_fj_q95_vs"] = {"pg": w_fj_pg_q95, "price": w_fj_pr_q95, "mscn": w_fj_ms_q95, "of": len(sub)}
        return out

    disjoint_agg = {
        "n_queries": int(sum(d["n"] for d in disjoint_tier_results)),
        "mean_gmean": float(np.mean([d["factorjoin"]["q_gmean"] for d in disjoint_tier_results])),
        "mean_q95": float(np.mean([d["factorjoin"]["q_p95"] for d in disjoint_tier_results])),
        "mean_q99": float(np.mean([d["factorjoin"]["q_p99"] for d in disjoint_tier_results])),
        "mean_log10_q95": float(np.mean([math.log10(max(d["factorjoin"]["q_p95"], 1.0)) for d in disjoint_tier_results])),
    }
    return {
        "total_seconds": round(time.time() - t0_all, 1),
        "unique_cached_sqls": len(cache_sql),
        "overall": _agg(tier_results),
        "by_family": {fam: _agg([r for r in tier_results if r["family"] == fam]) for fam in ("value", "table", "column", "label")},
        "disjoint_subset": disjoint_agg,
        "tiers": tier_results,
    }


def eval_perror(datasets: Sequence[str], port: int = 55433) -> dict:
    out: dict = {}
    for ds in datasets:
        pdir = os.path.join(RESULTS_ROOT, "perror", ds)
        cache = json.load(open(os.path.join(pdir, "subplans_cache.json"), encoding="utf-8"))
        cached_rows = json.load(open(os.path.join(pdir, "perror_rows.json"), encoding="utf-8"))
        be, mp = load_fj_model(ds)
        prep = PREPROCESSORS[ds]

        # 1. Predict all valid unique subplan SQLs in subplans_cache
        sql_cache = cache["sql_cache"]
        valid_sqls = sorted(s for s, info in sql_cache.items() if info["pg"] is not None and info["true"] is not None)
        truth_arr = np.array([max(float(sql_cache[s]["true"]), 1.0) for s in valid_sqls], dtype=np.float64)

        fj_by_sql: Dict[str, Optional[float]] = {}
        fj_vals: List[float] = []
        fj_truths: List[float] = []
        sub_errs: Dict[str, int] = {}
        t0 = time.time()
        for idx_s, ssql in enumerate(valid_sqls):
            q = prep(ssql)
            try:
                val = be.get_cardinality_bound_one(q)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(f"invalid:{val}")
                est = float(min(max(float(val), 1.0), 1e12))
                fj_by_sql[ssql] = est
                fj_vals.append(est)
                fj_truths.append(truth_arr[idx_s])
            except Exception as exc:
                k = f"{type(exc).__name__}: {str(exc)[:80]}"
                sub_errs[k] = sub_errs.get(k, 0) + 1
                fj_by_sql[ssql] = None

        sub_diag = summarize(np.asarray(fj_vals), np.asarray(fj_truths)) if fj_vals else {}
        sub_diag["covered"] = len(fj_vals)
        sub_diag["total"] = len(valid_sqls)
        sub_diag["errors"] = sub_errs

        # 2. Replay inside PostgreSQL 16.6 with the exact cached queries & fixed shapes
        by_qid = {int(q["q"]): q for q in cache["queries"] if q.get("complete")}
        conn = connect_pg(ds, port=port, timeout_ms=15000)

        p_fj_list, p_pg_list, p_pr_list, p_hc_list, p_hpg_list, cl_list = [], [], [], [], [], []
        n_cov_q = 0
        n_rep_q = 0
        n_chg_q = 0
        anomalies = 0
        stage_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        pg_errors = 0

        for crow in cached_rows:
            qid = int(crow["q"])
            qrec = by_qid.get(qid)
            if qrec is None or "methods" not in crow:
                continue
            sql = qrec["sql"]
            subs = qrec["subplans"]
            subset_list = [sp["subset"] for sp in subs]
            true_hint = format_rows_hint(subset_list, [sp["true"] for sp in subs])
            cost_true = float(crow["cost_true"])
            true_shape = crow["shape_TrueCard"]
            pg_shape = crow["methods"].get("PG16", {}).get("shape")

            ests_m = [fj_by_sql.get(sp["sql"]) for sp in subs]
            if any(v is None for v in ests_m):
                continue
            n_cov_q += 1
            hint_m = format_rows_hint(subset_list, ests_m)
            try:
                plan_m = explain_plan(conn, sql, hint=hint_m)
                shape_m = shape_hints(plan_m)
                if shape_m == true_shape:
                    matched = True
                    raw_ratio = 1.0
                    stage_used = 0
                else:
                    leading, _joins, neg_joins, scans = shape_parts(plan_m)
                    h1 = " ".join(x for x in (true_hint, leading, *scans) if x)
                    fixed_plan = explain_plan(conn, sql, hint=h1)
                    replayed = shape_hints(fixed_plan)
                    matched = (replayed == shape_m)
                    stage_used = 1
                    if not matched and neg_joins:
                        h2 = " ".join(x for x in (true_hint, leading, *neg_joins, *scans) if x)
                        fixed_plan = explain_plan(conn, sql, hint=h2)
                        replayed = shape_hints(fixed_plan)
                        matched = (replayed == shape_m)
                        stage_used = 2
                    if not matched:
                        fixed_plan = explain_plan(conn, sql, hint=f"{true_hint} {shape_m}")
                        replayed = shape_hints(fixed_plan)
                        matched = (replayed == shape_m)
                        stage_used = 3
                    raw_ratio = float(fixed_plan["Total Cost"]) / cost_true
            except Exception:
                pg_errors += 1
                continue

            if not matched:
                continue
            stage_counts[stage_used] += 1
            if raw_ratio < 0.99:
                anomalies += 1
                p_err = raw_ratio
            elif raw_ratio < 1.0 - 1e-4:
                p_err = 1.0
            else:
                p_err = max(1.0, raw_ratio)

            n_rep_q += 1
            if pg_shape is not None and shape_m != pg_shape:
                n_chg_q += 1

            p_fj_list.append(float(p_err))
            p_pg_list.append(float(crow["methods"]["PG16"]["p_error"]))
            p_pr_list.append(float(crow["methods"]["PRICE"]["p_error"]))
            p_hc_list.append(float(crow["methods"]["HedgeCE"]["p_error"]))
            p_hpg_list.append(float(crow["methods"]["HedgeCE@PG"]["p_error"]))
            cl_list.append(crow["cluster"])

        conn.close()
        total_q = len(cached_rows)
        fj_arr = np.asarray(p_fj_list, dtype=np.float64)
        st = _perror_stats(fj_arr, total_q, n_cov_q, n_rep_q, n_chg_q)
        st["anomalies"] = anomalies
        st["pg_errors"] = pg_errors
        st["stage_counts"] = stage_counts
        st["seconds"] = round(time.time() - t0, 1)
        st["subplan_qerror"] = sub_diag

        st["vs_pg16"] = _cluster_boot_perror(fj_arr, np.asarray(p_pg_list), cl_list) if len(fj_arr) else {}
        st["vs_price"] = _cluster_boot_perror(fj_arr, np.asarray(p_pr_list), cl_list) if len(fj_arr) else {}
        st["vs_hedgece"] = _cluster_boot_perror(np.asarray(p_hc_list), fj_arr, cl_list) if len(fj_arr) else {}
        st["vs_hedgece_pg"] = _cluster_boot_perror(np.asarray(p_hpg_list), fj_arr, cl_list) if len(fj_arr) else {}
        # Reference Table 5 cached stats for immediate side-by-side view
        st["ref_cached"] = {
            m: _perror_stats(
                np.array([float(r["methods"][m]["p_error"]) for r in cached_rows if r["methods"].get(m, {}).get("shape_match")], dtype=np.float64),
                total_q, total_q, total_q, 0,
            )
            for m in ("PG16", "PRICE", "HedgeCE", "HedgeCE@PG")
        }
        out[ds] = st
        print(
            f"[perror:{ds}] rep={n_rep_q}/{total_q} P50={st.get('p50',0):.2f} P75={st.get('p75',0):.2f} "
            f"P90={st.get('p90',0):.2f} P95={st.get('p95',0):.2f} P99={st.get('p99',0):.2f} "
            f"Mean={st.get('mean',0):.3f} Max={st.get('max',0):.2f} | anom={anomalies}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="static,drift,perror")
    ap.add_argument("--datasets", default="stats,ergastf1,imdb,joblight")
    ap.add_argument("--pg-port", type=int, default=55433)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    report = json.load(open(OUT_JSON, encoding="utf-8")) if os.path.exists(OUT_JSON) else {}

    if "static" in phases:
        st_res = eval_static(datasets)
        report.setdefault("static", {}).update(st_res)
    if "drift" in phases and "stats" in datasets:
        report["drift_24tiers"] = eval_drift()
    if "perror" in phases:
        pe_res = eval_perror(datasets, port=args.pg_port)
        report.setdefault("perror", {}).update(pe_res)

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""Reproducible verification script for secondary paper audit claims.

Generates ``results/repro_audit.json`` covering:
1. Disjoint WDB drift subset (excluding canonical overlaps with STATS pool).
2. PG16 P-error root and proper-subplan overlap audit + zero-overlap P-error.
3. Unique subplan Q-error + signed log bias + paired HedgeCE-vs-PRICE P-error tests.

Usage::

    python -m universal.adace.adacev9.tools.audit_repro_claims
"""
from __future__ import annotations

import json
import math
import os
import sys
import zlib
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import canonical_sql_sig, dedup_against, load_workload
from universal.adace.adacev9.drift_sql import TIERS, load_tier_rows, load_tier_sql
from universal.adace.adacev9.evaluate_metrics import holm, seed_of, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.scheduler import DriftMonitor
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql


def _dedup_pool_sigs(dataset: str, pool_limit: int = 50_000) -> set:
    pool_raw = load_workload(dataset, "finetune")
    test = load_workload(dataset, "test")
    pool, _ = dedup_against(pool_raw, test.specs)
    if pool_limit and len(pool) > pool_limit:
        idx = np.linspace(0, len(pool) - 1, pool_limit).astype(np.int64)
        pool = pool.subset(idx)
    return {canonical_sql_sig(sp) for sp in pool.specs}


def audit_disjoint_wdb(results_root: str = RESULTS_ROOT) -> dict:
    cat = Catalog.load(os.path.join(CATALOG_ROOT, "stats"))
    cfg = V9Config.load(os.path.join(results_root, "stats", "config.json"))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(results_root, "stats", "model"))
    pool_sigs = _dedup_pool_sigs("stats")

    tier_rows: List[dict] = []
    n_total_all = 0
    n_disjoint_all = 0
    n_overlap_all = 0

    for tier in TIERS:
        rows = load_tier_rows(tier)
        stmts = load_tier_sql(tier)
        specs, truth, base_log = [], [], []
        for r in rows:
            idx = int(r["i"])
            if not (0 <= idx < len(stmts)):
                continue
            sp = parse_sql(stmts[idx])
            if not sp.tables or r.get("truth") is None or r.get("base_log") is None:
                continue
            specs.append(sp)
            truth.append(float(r["truth"]))
            base_log.append(float(r["base_log"]))

        truth_arr = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
        base_arr = np.maximum(np.asarray(base_log, dtype=np.float64), 0.0)
        pg_est = np.exp(base_arr)

        disj_mask = np.array([canonical_sql_sig(sp) not in pool_sigs for sp in specs], dtype=bool)
        n_total_all += len(specs)
        n_disjoint_all += int(disj_mask.sum())
        n_overlap_all += int((~disj_mask).sum())

        pack = featurize(specs, cat, sysm.anchor)
        state = sysm.prepare(pack)
        anchor_est = np.exp(pack.anchor_log)
        eq_log = AdaCEv9._clamp((state["l_log"] + state["t2_log"] + state["n_log"]) / 3.0, pack.lo, pack.hi)
        eq_est = np.exp(eq_log)

        pred_nofb = sysm.predict_pack(pack)
        mon = DriftMonitor(cfg.scheduler)
        y_fb = np.empty(len(specs), dtype=np.float64)
        for i in range(len(specs)):
            pi = sysm.predict([specs[i]], monitor=mon)
            y_fb[i] = float(pi.y[0])
            mon.update(math.log(truth_arr[i]) - float(pi.anchor_log[0]))

        tr_d = truth_arr[disj_mask]
        s_pg = summarize(pg_est[disj_mask], tr_d)
        s_anc = summarize(anchor_est[disj_mask], tr_d)
        s_eq = summarize(eq_est[disj_mask], tr_d)
        s_nofb = summarize(pred_nofb.y[disj_mask], tr_d)
        s_fb = summarize(y_fb[disj_mask], tr_d)

        tier_rows.append({
            "tier": tier,
            "n_total": int(len(specs)),
            "n_disjoint": int(disj_mask.sum()),
            "n_overlap": int((~disj_mask).sum()),
            "pg": s_pg,
            "anchor": s_anc,
            "experts_equal": s_eq,
            "self_nofb": s_nofb,
            "self_fb": s_fb,
        })

    def _agg(mkey: str) -> dict:
        out = {
            "mean_log_mae": float(np.mean([r[mkey]["log_mae"] for r in tier_rows])),
            "mean_gmean": float(np.mean([r[mkey]["q_gmean"] for r in tier_rows])),
            "mean_cvar": float(np.mean([r[mkey]["cvar_log"] for r in tier_rows])),
            "mean_p50": float(np.mean([r[mkey]["q_p50"] for r in tier_rows])),
            "mean_p90": float(np.mean([r[mkey]["q_p90"] for r in tier_rows])),
            "mean_p95": float(np.mean([r[mkey]["q_p95"] for r in tier_rows])),
            "mean_p99": float(np.mean([r[mkey]["q_p99"] for r in tier_rows])),
        }
        return out

    wins_cvar = {
        bk: f"{sum(1 for r in tier_rows if r['self_fb']['cvar_log'] < r[bk]['cvar_log'] - 1e-9)}/{len(tier_rows)}"
        for bk in ("pg", "anchor", "experts_equal")
    }
    wins_lmae = {
        bk: f"{sum(1 for r in tier_rows if r['self_fb']['log_mae'] < r[bk]['log_mae'] - 1e-9)}/{len(tier_rows)}"
        for bk in ("pg", "anchor", "experts_equal")
    }
    wins_q95 = {
        bk: f"{sum(1 for r in tier_rows if r['self_fb']['q_p95'] < r[bk]['q_p95'] - 1e-9)}/{len(tier_rows)}"
        for bk in ("pg", "anchor", "experts_equal")
    }
    return {
        "n_total": n_total_all,
        "n_disjoint": n_disjoint_all,
        "n_overlap": n_overlap_all,
        "disjoint_frac": float(n_disjoint_all / max(n_total_all, 1)),
        "overall": {k: _agg(k) for k in ("pg", "anchor", "experts_equal", "self_nofb", "self_fb")},
        "self_fb_wins_cvar": wins_cvar,
        "self_fb_wins_log_mae": wins_lmae,
        "self_fb_wins_q95": wins_q95,
        "tiers": tier_rows,
    }


def _perror_stats_arr(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "log_mean": float(np.mean(np.log(np.maximum(arr, 1e-12)))),
    }


def _boot_log_mean_perror(est_a: np.ndarray, est_b: np.ndarray, clusters: List[str],
                          n_boot: int = 2000, seed: int = 42) -> dict:
    la = np.log(np.maximum(np.asarray(est_a, dtype=np.float64), 1e-12))
    lb = np.log(np.maximum(np.asarray(est_b, dtype=np.float64), 1e-12))
    diff = la - lb
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_groups = len(uniq)
    members = [np.flatnonzero(inv == g) for g in range(n_groups)]
    delta = float(np.mean(diff))
    rng = np.random.RandomState(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.randint(0, n_groups, n_groups)
        idx = np.concatenate([members[g] for g in pick]) if n_groups > 1 else np.arange(len(diff))
        deltas[b] = float(np.mean(diff[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    return {
        "delta_log_mean": delta,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_boot_log_mean": float(min(1.0, 2.0 * min(p_pos, p_neg))),
        "wins": int(np.sum(est_a < est_b - 1e-6)),
        "losses": int(np.sum(est_a > est_b + 1e-6)),
        "ties": int(len(est_a) - np.sum(est_a < est_b - 1e-6) - np.sum(est_a > est_b + 1e-6)),
        "n_templates": int(n_groups),
    }


def audit_perror_subplans(results_root: str = RESULTS_ROOT, n_boot: int = 2000) -> dict:
    pools = {ds: _dedup_pool_sigs(ds) for ds in ("stats", "imdb", "ergastf1")}
    out: Dict[str, dict] = {}
    for ds in ("stats", "ergastf1", "imdb", "joblight"):
        pdir = os.path.join(results_root, "perror", ds)
        cache_p = os.path.join(pdir, "subplans_cache.json")
        preds_p = os.path.join(pdir, "subplan_preds.json")
        rows_p = os.path.join(pdir, "perror_rows.json")
        if not (os.path.exists(cache_p) and os.path.exists(preds_p) and os.path.exists(rows_p)):
            continue
        scache = json.load(open(cache_p, encoding="utf-8"))
        spreds = json.load(open(preds_p, encoding="utf-8"))
        prows = json.load(open(rows_p, encoding="utf-8"))
        pool_ds = "imdb" if ds == "joblight" else ds
        psigs = pools[pool_ds]

        # Root + subplan overlap audit
        valid_rows = [r for r in prows if "methods" in r]
        valid_q_idxs = {r["q"] for r in valid_rows}
        sig_cache: Dict[str, tuple] = {}
        def _sig(sql_str: str):
            if sql_str not in sig_cache:
                sig_cache[sql_str] = canonical_sql_sig(parse_sql(sql_str))
            return sig_cache[sql_str]

        root_overlaps = 0
        subplan_instances_total = 0
        subplan_instances_overlap = 0
        zero_ov_rows = []
        for r in valid_rows:
            q_rec = next((q for q in scache["queries"] if q["q"] == r["q"]), None)
            if q_rec is None:
                continue
            r_ov = _sig(q_rec["sql"]) in psigs
            if r_ov:
                root_overlaps += 1
            sps = q_rec.get("subplans", [])
            sub_ov = False
            for sp in sps:
                ssql = sp if isinstance(sp, str) else sp["sql"]
                subplan_instances_total += 1
                if _sig(ssql) in psigs:
                    subplan_instances_overlap += 1
                    sub_ov = True
            if not r_ov and not sub_ov:
                zero_ov_rows.append(r)

        zero_ov_common5 = [
            r for r in zero_ov_rows
            if all(r["methods"][m].get("shape_match") for m in ("PG16", "PRICE", "MSCN", "HedgeCE", "HedgeCE@PG"))
        ]
        zero_ov_stats = {
            m: _perror_stats_arr(np.array([r["methods"][m]["p_error"] for r in zero_ov_common5], dtype=np.float64))
            for m in ("PG16", "PRICE", "MSCN", "HedgeCE", "HedgeCE@PG")
        }

        # Paired cluster bootstrap vs PRICE over full common_5
        c5_rows = [
            r for r in valid_rows
            if all(r["methods"][m].get("shape_match") for m in ("PG16", "PRICE", "MSCN", "HedgeCE", "HedgeCE@PG"))
        ]
        clusters = [r["cluster"] for r in c5_rows]
        pr_arr = np.array([r["methods"]["PRICE"]["p_error"] for r in c5_rows], dtype=np.float64)
        sig_vs_price = {}
        for m in ("HedgeCE", "HedgeCE@PG"):
            arr = np.array([r["methods"][m]["p_error"] for r in c5_rows], dtype=np.float64)
            sig_vs_price[m] = _boot_log_mean_perror(arr, pr_arr, clusters, n_boot=n_boot, seed=42)

        # Unique subplan Q-error & mean signed log bias
        sql_truth = {sql: max(float(v["true"]), 1.0) for sql, v in scache["sql_cache"].items() if v.get("true") is not None}
        preds_by_sql = spreds.get("preds_by_sql", {})
        subplan_bias: Dict[str, dict] = {}
        for m in ("PG16", "PRICE", "HedgeCE", "HedgeCE@PG"):
            ests, trs = [], []
            for sql, tval in sql_truth.items():
                val = preds_by_sql.get(sql, {}).get(m)
                if val is not None:
                    ests.append(max(float(val), 1.0))
                    trs.append(tval)
            if ests:
                ea, ta = np.asarray(ests, dtype=np.float64), np.asarray(trs, dtype=np.float64)
                st = summarize(ea, ta)
                st["mean_signed_log_bias"] = float(np.mean(np.log(ea) - np.log(ta)))
                subplan_bias[m] = st

        out[ds] = {
            "n_valid_queries": len(valid_rows),
            "root_overlaps": root_overlaps,
            "subplan_instances_total": subplan_instances_total,
            "subplan_instances_overlap": subplan_instances_overlap,
            "subplan_overlap_rate": float(subplan_instances_overlap / max(subplan_instances_total, 1)),
            "n_zero_subplan_overlap_common5": len(zero_ov_common5),
            "zero_subplan_overlap_perror": zero_ov_stats,
            "sig_vs_price_common5": sig_vs_price,
            "unique_subplan_stats": subplan_bias,
        }
    return out


def main() -> None:
    payload = {
        "disjoint_wdb_drift": audit_disjoint_wdb(),
        "perror_subplan_audits": audit_perror_subplans(),
    }
    out_p = os.path.join(RESULTS_ROOT, "repro_audit.json")
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    dw = payload["disjoint_wdb_drift"]
    print(f"[audit] Disjoint WDB: {dw['n_disjoint']}/{dw['n_total']} ({dw['disjoint_frac']*100:.2f}%), "
          f"wins_log_mae={dw['self_fb_wins_log_mae']}, wins_q95={dw['self_fb_wins_q95']}")
    for ds, rec in payload["perror_subplan_audits"].items():
        sp = rec["sig_vs_price_common5"]
        hc = sp.get("HedgeCE", {})
        print(f"[audit] P-error {ds:8s}: root_ov={rec['root_overlaps']}/{rec['n_valid_queries']}, "
              f"sub_ov={rec['subplan_instances_overlap']}/{rec['subplan_instances_total']} ({rec['subplan_overlap_rate']*100:.2f}%), "
              f"HedgeCE vs PRICE dlogP={hc.get('delta_log_mean', 0):+.4f} p={hc.get('p_boot_log_mean', 1):.3f}")
    print(f"wrote {out_p}")


if __name__ == "__main__":
    main()

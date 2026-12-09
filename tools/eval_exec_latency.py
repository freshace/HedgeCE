"""Measure JOB-Light wall-clock execution latency in PG16 and full-query subplan inference latency.

Addresses M7:
  Part 1 -> results/perror/joblight_exec_latency.json
    Real PostgreSQL 16.6 EXPLAIN (ANALYZE, FORMAT JSON) execution and planning times
    across the 67 multi-table JOB-Light queries for PG16, PRICE, MSCN, HedgeCE,
    HedgeCE@PG, and TrueCard using the exact Rows(...) hints from P-error.
  Part 2 -> results/subplan_latency_report.json
    Total per-query HedgeCE inference latency across ALL connected multi-table subplans
    per query (both sequential predict_one and batched predict) on STATS, ERGAST-F1,
    IMDB, and JOB-Light.

Usage::
    python -m universal.adace.adacev9.tools.eval_exec_latency --port 55433
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.evaluate_metrics import holm
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql
from universal.adace.adacev9.tools.eval_perror import connect_pg, explain_plan, format_rows_hint

METHODS_EXEC = ("PG16", "PRICE", "MSCN", "FactorJoin", "HedgeCE", "HedgeCE@PG", "TrueCard")


def _phys_sig(node: dict) -> tuple:
    """Canonical hashable signature of a physical PostgreSQL EXPLAIN plan tree."""
    return (
        node.get("Node Type"),
        node.get("Relation Name"),
        node.get("Alias"),
        node.get("Index Name"),
        node.get("Join Type"),
        tuple(_phys_sig(ch) for ch in (node.get("Plans") or [])),
    )


def _explain_analyze(conn, sql: str, hint: Optional[str] = None) -> dict:
    clean = sql.strip().rstrip(";")
    stmt = "EXPLAIN (ANALYZE, FORMAT JSON) " + (f"/*+ {hint} */ " if hint else "") + clean
    with conn.cursor() as cur:
        cur.execute(stmt)
        raw = cur.fetchone()[0]
    doc = raw[0] if isinstance(raw, list) else json.loads(raw)[0]
    return {
        "execution_ms": float(doc["Execution Time"]),
        "planning_ms": float(doc["Planning Time"]),
    }


def _build_hint_for_method(m: str, qrec: dict, preds_sql: dict, preds_mscn: dict, per_q_mscn: bool) -> Optional[str]:
    subs = qrec["subplans"]
    subset_list = [sp["subset"] for sp in subs]
    if m == "PG16":
        return None
    if m == "TrueCard":
        return format_rows_hint(subset_list, [sp["true"] for sp in subs])
    qid = int(qrec["q"])
    ests = []
    for sp in subs:
        ssql = sp["sql"]
        if m == "MSCN":
            k = f"{qid}|{' '.join(sp['subset'])}" if per_q_mscn else ssql
            val = preds_mscn.get(k)
        else:
            val = preds_sql.get(ssql, {}).get(m)
        if val is None:
            return None
        ests.append(float(val))
    return format_rows_hint(subset_list, ests)


def _boot_log_mean(a: np.ndarray, b: np.ndarray, groups: List[str], n_boot: int = 2000, seed: int = 42) -> dict:
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    ng = len(uniq)
    members = [np.flatnonzero(inv == g) for g in range(ng)]
    la, lb = np.log(np.maximum(a, 1e-3)), np.log(np.maximum(b, 1e-3))
    rng = np.random.RandomState(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        pick = rng.randint(0, ng, ng)
        idx = np.concatenate([members[g] for g in pick]) if ng > 1 else np.arange(len(a))
        deltas[k] = float(np.mean(la[idx]) - np.mean(lb[idx]))
    p = float(min(1.0, 2.0 * min(float(np.mean(deltas >= 0.0)), float(np.mean(deltas <= 0.0)))))
    return {
        "delta_log_mean": float(np.mean(la) - np.mean(lb)),
        "p_boot": p,
    }


def _summarize_exec_rows(rows: List[dict], port: int, timeout_ms: int, reps: int, t0: float) -> dict:
    summary: dict = {}
    clusters = [r["cluster"] for r in rows]
    pg_arr = np.array([r["methods"]["PG16"]["exec_ms"] for r in rows], dtype=np.float64)
    for m in METHODS_EXEC:
        earr = np.array([r["methods"][m]["exec_ms"] for r in rows], dtype=np.float64)
        parr = np.array([r["methods"][m]["plan_ms"] for r in rows], dtype=np.float64)
        non_to_parr = np.array(
            [
                r["methods"][m]["plan_ms"]
                for r in rows
                if not r["methods"][m].get("timed_out") and r["methods"][m]["plan_ms"] > 0.0
            ],
            dtype=np.float64,
        )
        to_cnt = sum(1 for r in rows if r["methods"][m].get("timed_out"))
        summary[m] = {
            "n": int(len(rows)),
            "timeouts": int(to_cnt),
            "n_non_timeout_plan": int(non_to_parr.size),
            "total_exec_s": float(np.sum(earr) / 1000.0),
            "mean_exec_ms": float(np.mean(earr)),
            "p50_exec_ms": float(np.percentile(earr, 50)),
            "p90_exec_ms": float(np.percentile(earr, 90)),
            "p95_exec_ms": float(np.percentile(earr, 95)),
            "p99_exec_ms": float(np.percentile(earr, 99)),
            "max_exec_ms": float(np.max(earr)),
            "mean_plan_ms": float(np.mean(non_to_parr)) if non_to_parr.size else 0.0,
            "mean_plan_ms_all_incl_timeout_zero": float(np.mean(parr)),
            "vs_pg_boot": _boot_log_mean(earr, pg_arr, clusters) if m != "PG16" else None,
        }

    # 5-way Holm correction across non-oracle estimators vs PG16; keep 6-way incl. oracle explicitly
    p_comp_non_oracle = [m for m in METHODS_EXEC if m not in ("PG16", "TrueCard")]
    pvals_no = holm([summary[m]["vs_pg_boot"]["p_boot"] for m in p_comp_non_oracle])
    for m, hp in zip(p_comp_non_oracle, pvals_no):
        summary[m]["vs_pg_boot"]["p_holm"] = float(hp)

    p_comp_all = [m for m in METHODS_EXEC if m != "PG16"]
    pvals_all = holm([summary[m]["vs_pg_boot"]["p_boot"] for m in p_comp_all])
    for m, hp_all in zip(p_comp_all, pvals_all):
        summary[m]["vs_pg_boot"]["p_holm_6way_incl_oracle"] = float(hp_all)
    summary["TrueCard"]["vs_pg_boot"]["p_holm"] = None

    pdir = os.path.join(RESULTS_ROOT, "perror")
    os.makedirs(pdir, exist_ok=True)
    out_path = os.path.abspath(os.path.join(pdir, "joblight_exec_latency.json"))
    payload = {
        "dataset": "joblight",
        "port": port,
        "timeout_ms": timeout_ms,
        "reps": reps,
        "seconds": round(time.time() - t0, 1),
        "summary": summary,
        "rows": rows,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print("\n=== JOB-Light Real Execution Time (PG16 Docker) ===")
    for m in METHODS_EXEC:
        s = summary[m]
        vb = s["vs_pg_boot"] or {}
        ph_s = f"{vb['p_holm']:.3f}" if vb.get("p_holm") is not None else "  N/A"
        print(
            f"  {m:10s}: total={s['total_exec_s']:6.2f}s mean={s['mean_exec_ms']:7.1f}ms "
            f"P50={s['p50_exec_ms']:6.1f}ms P90={s['p90_exec_ms']:7.1f}ms P95={s['p95_exec_ms']:7.1f}ms "
            f"plan(no-to)={s['mean_plan_ms']:.3f}ms p_holm4={ph_s} to={s['timeouts']}"
        )
    return payload


def resummarize_joblight_exec() -> dict:
    """Recompute summary statistics cleanly over saved joblight_exec_latency.json rows."""
    t0 = time.time()
    out_path = os.path.join(RESULTS_ROOT, "perror", "joblight_exec_latency.json")
    with open(out_path, "r", encoding="utf-8") as fh:
        saved = json.load(fh)
    return _summarize_exec_rows(
        saved["rows"],
        port=int(saved.get("port", 55433)),
        timeout_ms=int(saved.get("timeout_ms", 30000)),
        reps=int(saved.get("reps", 1)),
        t0=t0,
    )


def augment_factorjoin_exec(port: int = 55433) -> dict:
    """Incrementally add FactorJoin execution timing to saved joblight_exec_latency.json."""
    t0 = time.time()
    out_path = os.path.join(RESULTS_ROOT, "perror", "joblight_exec_latency.json")
    with open(out_path, "r", encoding="utf-8") as fh:
        saved = json.load(fh)
    timeout_ms = int(saved.get("timeout_ms", 30000))
    reps = int(saved.get("reps", 2))

    pdir = os.path.join(RESULTS_ROOT, "perror", "joblight")
    cache = json.load(open(os.path.join(pdir, "subplans_cache.json"), encoding="utf-8"))
    preds = json.load(open(os.path.join(pdir, "subplan_preds.json"), encoding="utf-8"))
    preds_sql = preds["preds_by_sql"]
    preds_mscn = preds["preds_mscn_by_key"]
    per_q_mscn = bool(preds["has_per_query_mscn_key"])
    by_qid = {int(q["q"]): q for q in cache["queries"] if q.get("complete")}

    conn = connect_pg("joblight", port=port, timeout_ms=timeout_ms, parallel_workers=0)
    n_reused = 0
    n_novel = 0
    for idx, row in enumerate(saved["rows"]):
        qrec = by_qid[int(row["q"])]
        hint_fj = _build_hint_for_method("FactorJoin", qrec, preds_sql, preds_mscn, per_q_mscn)
        if hint_fj is None:
            raise RuntimeError(f"Missing FactorJoin subplan prediction on JOB-Light q={row['q']}")
        plan_fj = explain_plan(conn, qrec["sql"], hint=hint_fj)
        sig_fj = _phys_sig(plan_fj)

        matched_entry = None
        existing_sigs = set()
        for em, edata in row["methods"].items():
            h_em = _build_hint_for_method(em, qrec, preds_sql, preds_mscn, per_q_mscn)
            s_em = _phys_sig(explain_plan(conn, qrec["sql"], hint=h_em))
            existing_sigs.add(s_em)
            if s_em == sig_fj:
                matched_entry = dict(edata)

        if matched_entry is not None:
            row["methods"]["FactorJoin"] = matched_entry
            n_reused += 1
        else:
            n_novel += 1
            row["n_distinct_plans"] = len(existing_sigs) + 1
            try:
                _explain_analyze(conn, qrec["sql"], hint=hint_fj)  # single warmup pass
            except Exception:
                pass
            exec_runs, plan_runs = [], []
            timed_out = False
            err_msg = ""
            for _ in range(reps):
                try:
                    res = _explain_analyze(conn, qrec["sql"], hint=hint_fj)
                    exec_runs.append(res["execution_ms"])
                    plan_runs.append(res["planning_ms"])
                except Exception as exc:  # noqa: BLE001
                    timed_out = True
                    err_msg = str(exc)[:120]
                    break
            row["methods"]["FactorJoin"] = (
                {"exec_ms": float(timeout_ms), "plan_ms": 0.0, "timed_out": True, "error": err_msg}
                if timed_out
                else {"exec_ms": float(np.median(exec_runs)), "plan_ms": float(np.median(plan_runs)), "timed_out": False}
            )
        if (idx + 1) % 15 == 0 or (idx + 1) == len(saved["rows"]):
            print(f"[exec-aug-fj] {idx + 1}/{len(saved['rows'])} (reused={n_reused}, novel={n_novel}, {time.time() - t0:.1f}s)", flush=True)

    conn.close()
    print(f"[exec-aug-fj] complete: reused={n_reused}, novel={n_novel} out of {len(saved['rows'])}")
    return _summarize_exec_rows(saved["rows"], port=port, timeout_ms=timeout_ms, reps=reps, t0=t0)


def run_joblight_exec(port: int = 55433, timeout_ms: int = 30000, reps: int = 2) -> dict:
    t0 = time.time()
    pdir = os.path.join(RESULTS_ROOT, "perror", "joblight")
    cache = json.load(open(os.path.join(pdir, "subplans_cache.json"), encoding="utf-8"))
    preds = json.load(open(os.path.join(pdir, "subplan_preds.json"), encoding="utf-8"))
    preds_sql = preds["preds_by_sql"]
    preds_mscn = preds["preds_mscn_by_key"]
    per_q_mscn = bool(preds["has_per_query_mscn_key"])

    queries = [q for q in cache["queries"] if q.get("complete")]
    conn = connect_pg("joblight", port=port, timeout_ms=timeout_ms, parallel_workers=0)

    rows: List[dict] = []
    print(f"[exec:joblight] evaluating {len(queries)} queries on port {port} (plan-deduplicated)...", flush=True)
    for idx, qrec in enumerate(queries):
        qres = {"q": int(qrec["q"]), "cluster": qrec["cluster"], "n_tables": int(qrec["n_tables"]), "methods": {}}
        hints = {m: _build_hint_for_method(m, qrec, preds_sql, preds_mscn, per_q_mscn) for m in METHODS_EXEC}

        # Group methods sharing the identical physical PG16 plan tree
        sig_groups: Dict[tuple, List[str]] = {}
        for m in METHODS_EXEC:
            plan_m = explain_plan(conn, qrec["sql"], hint=hints[m])
            sig = _phys_sig(plan_m)
            sig_groups.setdefault(sig, []).append(m)
        qres["n_distinct_plans"] = len(sig_groups)

        # Warm up base tables/indexes once per query
        try:
            _explain_analyze(conn, qrec["sql"], hint=hints["TrueCard"])
        except Exception:
            pass

        items = list(sig_groups.items())
        rng = np.random.RandomState(42 + int(qrec["q"]))
        order = rng.permutation(len(items))
        for k in order:
            _sig, grp = items[int(k)]
            rep_hint = hints[grp[0]]
            exec_runs, plan_runs = [], []
            timed_out = False
            err_msg = ""
            for _ in range(reps):
                try:
                    res = _explain_analyze(conn, qrec["sql"], hint=rep_hint)
                    exec_runs.append(res["execution_ms"])
                    plan_runs.append(res["planning_ms"])
                except Exception as exc:  # noqa: BLE001
                    timed_out = True
                    err_msg = str(exc)[:120]
                    break
            if timed_out:
                entry = {
                    "exec_ms": float(timeout_ms),
                    "plan_ms": 0.0,
                    "timed_out": True,
                    "error": err_msg,
                }
            else:
                entry = {
                    "exec_ms": float(np.median(exec_runs)),
                    "plan_ms": float(np.median(plan_runs)),
                    "timed_out": False,
                }
            for m in grp:
                qres["methods"][m] = dict(entry)

        rows.append(qres)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(queries):
            print(f"[exec:joblight] {idx + 1}/{len(queries)} done ({time.time() - t0:.1f}s)", flush=True)

    conn.close()
    return _summarize_exec_rows(rows, port=port, timeout_ms=timeout_ms, reps=reps, t0=t0)


def run_subplan_inference_latency(max_queries: int = 0, reps: int = 3) -> dict:
    t0 = time.time()
    out: dict = {}
    for ds in ("stats", "imdb", "ergastf1", "joblight"):
        model_ds = "imdb" if ds == "joblight" else ds
        cat = Catalog.load(os.path.join(CATALOG_ROOT, model_ds))
        run_dir = os.path.join(RESULTS_ROOT, model_ds)
        cfg = V9Config.load(os.path.join(run_dir, "config.json"))
        sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))

        sc_path = os.path.join(RESULTS_ROOT, "perror", ds, "subplans_cache.json")
        sc = json.load(open(sc_path, encoding="utf-8"))
        queries = [q for q in sc["queries"] if q.get("complete")]
        if max_queries > 0:
            queries = queries[:max_queries]

        parsed_q = []
        for q in queries:
            sps = [parse_sql(sp["sql"]) for sp in q["subplans"]]
            parsed_q.append(sps)

        # Warm up on first 10 queries
        for sps in parsed_q[:10]:
            for sp in sps:
                sysm.predict_one(sp)
            sysm.predict(sps)

        seq_ms, batch_ms, n_subs = [], [], []
        for sps in parsed_q:
            n_subs.append(len(sps))
            s_runs, b_runs = [], []
            for _ in range(reps):
                ts0 = time.perf_counter()
                for sp in sps:
                    sysm.predict_one(sp)
                s_runs.append((time.perf_counter() - ts0) * 1e3)

                tb0 = time.perf_counter()
                sysm.predict(sps)
                b_runs.append((time.perf_counter() - tb0) * 1e3)
            seq_ms.append(float(np.median(s_runs)))
            batch_ms.append(float(np.median(b_runs)))

        n_arr = np.asarray(n_subs, dtype=np.float64)
        s_arr = np.asarray(seq_ms, dtype=np.float64)
        b_arr = np.asarray(batch_ms, dtype=np.float64)
        out[ds] = {
            "n_queries": int(len(parsed_q)),
            "subplans_per_query": {
                "mean": float(np.mean(n_arr)),
                "p50": float(np.percentile(n_arr, 50)),
                "p95": float(np.percentile(n_arr, 95)),
                "max": int(np.max(n_arr)),
            },
            "sequential_predict_one_ms": {
                "mean": float(np.mean(s_arr)),
                "p50": float(np.percentile(s_arr, 50)),
                "p90": float(np.percentile(s_arr, 90)),
                "p95": float(np.percentile(s_arr, 95)),
                "max": float(np.max(s_arr)),
            },
            "batched_predict_ms": {
                "mean": float(np.mean(b_arr)),
                "p50": float(np.percentile(b_arr, 50)),
                "p90": float(np.percentile(b_arr, 90)),
                "p95": float(np.percentile(b_arr, 95)),
                "max": float(np.max(b_arr)),
            },
        }
        print(
            f"[subplan_lat:{ds:8s}] subs mean={out[ds]['subplans_per_query']['mean']:.2f} "
            f"(p50={out[ds]['subplans_per_query']['p50']:.0f}, max={out[ds]['subplans_per_query']['max']}) | "
            f"seq p50={out[ds]['sequential_predict_one_ms']['p50']:.2f}ms mean={out[ds]['sequential_predict_one_ms']['mean']:.2f}ms | "
            f"batch p50={out[ds]['batched_predict_ms']['p50']:.2f}ms mean={out[ds]['batched_predict_ms']['mean']:.2f}ms",
            flush=True,
        )

    out_path = os.path.join(RESULTS_ROOT, "subplan_latency_report.json")
    payload = {"seconds": round(time.time() - t0, 1), "datasets": out}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=55433)
    ap.add_argument("--timeout-ms", type=int, default=30000)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-subplan-queries", type=int, default=0,
                    help="Max queries for subplan inference timing (0 = full workload)")
    ap.add_argument("--subplan-reps", type=int, default=3)
    ap.add_argument("--resummarize-exec", action="store_true",
                    help="Recompute summary from saved joblight_exec_latency.json without live PG16")
    ap.add_argument("--augment-factorjoin", action="store_true",
                    help="Incrementally add FactorJoin timing on novel JOB-Light plans")
    ap.add_argument("--skip-exec", action="store_true")
    ap.add_argument("--skip-subplan", action="store_true")
    args = ap.parse_args()

    if not args.skip_subplan:
        run_subplan_inference_latency(max_queries=args.max_subplan_queries, reps=args.subplan_reps)
    if args.augment_factorjoin:
        augment_factorjoin_exec(port=args.port)
    elif args.resummarize_exec:
        resummarize_joblight_exec()
    elif not args.skip_exec:
        run_joblight_exec(port=args.port, timeout_ms=args.timeout_ms, reps=args.reps)


if __name__ == "__main__":
    main()

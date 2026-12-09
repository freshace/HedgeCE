"""End-to-end evaluation on the 24 Workload-Drift-Benchmark tiers **with SQL**.

Why this module exists
----------------------
``drift.py`` can only see the frozen ``.npz`` artifacts (13-d meta + the planner
estimate), because those files carry no SQL.  That makes it a test of the
*scheduler*, not of the system: the 44-d featuriser, the endogenous anchor, the
gate and the evidence veto never run.

The WDB snapshot ships the original statements
(``universal/third_party/wdb/stats-drift/**/*.sql``) and the store rows carry the
statement index ``i``, so the full pipeline can be replayed:

    statement i  ->  parse  ->  endogenous anchor + 44-d features  ->  experts
                 ->  memory  ->  gate  ->  scheduler  ->  estimate

against the frozen truth ``yt`` and the planner estimate ``exp(yb)`` of the same
row.  This is the experiment the paper needs: *the self-contained system* versus
*the planner*, on a workload it was never trained for.

Scale conventions: ``store["yb"]`` is
log-cardinality, ``store["yt"]`` is raw.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, PROJECT_DIR, RESULTS_ROOT, V8_AUDIT
from universal.adace.adacev9.evaluate_metrics import cvar_log, qerror, summarize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql

WDB = os.environ.get("HEDGECE_WDB_ROOT") or os.path.join(PROJECT_DIR, "universal", "third_party", "wdb", "stats-drift")

TIERS: Dict[str, str] = {}
for n in range(2, 7):
    TIERS[f"table__queries_{n}_tables"] = f"varying_table_queries/queries_{n}_tables.sql"
for n in range(1, 10):
    TIERS[f"column__queries_{n}_columns"] = f"varying_column_queries/queries_{n}_columns.sql"
for a, b in ((1, 1), (2, 2), (2, 3), (2, 5), (2, 7), (3, 2), (5, 2), (7, 2)):
    TIERS[f"value__value_distribution_{a}_{b}"] = f"varying_value_queries/value_distribution_{a}_{b}.sql"
TIERS["label__small_label_queries"] = "varying_label_queries/small_label_queries.sql"
TIERS["label__large_label_queries"] = "varying_label_queries/large_label_queries.sql"


def load_tier_sql(tier: str) -> List[str]:
    text = open(os.path.join(WDB, TIERS[tier]), "r", encoding="utf-8", errors="ignore").read()
    return [s.strip() for s in text.split(";") if s.strip()]


def load_tier_rows(tier: str) -> List[dict]:
    p = os.path.join(V8_AUDIT, "drift", f"{tier}.jsonl")
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def evaluate_tier(sysm: AdaCEv9, tier: str, cat: Catalog, limit: int = 0,
                  verbose: bool = False, feedback: bool = False) -> Optional[dict]:
    rows = load_tier_rows(tier)
    if limit:
        rows = rows[:limit]
    stmts = load_tier_sql(tier)

    specs, truth, base_log, missing = [], [], [], 0
    for r in rows:
        i = int(r["i"])
        if not (0 <= i < len(stmts)):
            continue
        spec = parse_sql(stmts[i])
        if not spec.tables:
            continue
        for t, cols in spec.columns_needed().items():
            if cat.table(t) is None:
                missing += 1
                break
            missing += sum(1 for c in cols if not cat.has(t, c))
        if r.get("truth") is None or r.get("base_log") is None:
            continue
        specs.append(spec)
        truth.append(float(r["truth"]))
        base_log.append(float(r["base_log"]))
    if not specs:
        return None

    truth = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
    base_log_arr = np.maximum(np.asarray(base_log, dtype=np.float64), 0.0)
    base = np.exp(base_log_arr)
    use_planner = getattr(sysm.cfg, "anchor_source", "endogenous") == "planner"

    if feedback:
        # deployment mode: the original statement is predicted one at a time and the
        # residual of the *previous* query on the active anchor is what a DBMS would
        # observe (EXPLAIN ANALYZE / AQP feedback), so the evidence veto has
        # something to bound the correction with.
        from universal.adace.adacev9.model.scheduler import DriftMonitor

        mon = DriftMonitor(sysm.cfg.scheduler)
        y = np.zeros(len(specs))
        anchor_log = np.zeros(len(specs))
        quads: Dict[str, float] = {}
        for i, spec in enumerate(specs):
            ov = base_log_arr[i:i + 1] if use_planner else None
            p = sysm.predict([spec], monitor=mon, anchor_override=ov)
            y[i] = p.y[0]
            anchor_log[i] = p.anchor_log[0]
            for k, v in p.quadrant_share().items():
                quads[str(k)] = quads.get(str(k), 0.0) + float(v) / len(specs)
            # The monitor must watch the active spine that the veto bounds
            # (endogenous anchor in self-contained mode, planner estimate in
            # planner-anchored mode).
            mon.update(math.log(truth[i]) - float(anchor_log[i]))
        pred_y = y
        quad_share = quads
    else:
        ov = base_log_arr if use_planner else None
        pred = sysm.predict(specs, anchor_override=ov)
        pred_y = pred.y
        anchor_log = pred.anchor_log
        quad_share = pred.quadrant_share()

    q_base = qerror(base, truth)
    q_v9 = qerror(pred_y, truth)
    anchor_est = np.exp(anchor_log)
    q_anchor = qerror(anchor_est, truth)
    return {
        "tier": tier,
        "n": int(len(truth)),
        "base": summarize(base, truth),
        "v9": summarize(pred_y, truth),
        "delta_cvar": float(cvar_log(q_v9) - cvar_log(q_base)),
        "delta_cvar_anchor": float(cvar_log(q_v9) - cvar_log(q_anchor)),
        "delta_median": float(np.median(q_v9) - np.median(q_base)),
        "quads": {str(k): float(v) for k, v in quad_share.items()},
        "anchor": summarize(anchor_est, truth),
        "missing_columns": int(missing),
        "feedback": bool(feedback),
    }


def run(dataset: str = "stats", limit: int = 600, results_root: str = RESULTS_ROOT,
        verbose: bool = True, feedback: bool = False, run_name: str | None = None) -> dict:
    from universal.adace.adacev9.config import V9Config

    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    run_name = run_name or dataset
    run_dir = os.path.join(results_root, run_name)
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config_for(dataset)
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))

    rows: List[dict] = []
    for tier in TIERS:
        rec = evaluate_tier(sysm, tier, cat, limit=limit, feedback=feedback)
        if rec is None:
            continue
        rows.append(rec)
        if verbose:
            print(f"{tier:34s} n {rec['n']:4d} base {rec['base']['q_median']:9.1f}/"
                  f"{rec['base']['cvar_log']:5.2f}  v9 {rec['v9']['q_median']:9.1f}/"
                  f"{rec['v9']['cvar_log']:5.2f}  dCVaR {rec['delta_cvar']:+.3f}  "
                  f"dAnc {rec['delta_cvar_anchor']:+.3f}  "
                  f"miss-col {rec['missing_columns']}", flush=True)

    worse = [r["tier"] for r in rows if r["delta_cvar"] > 1e-6]
    better = [r["tier"] for r in rows if r["delta_cvar"] < -1e-6]
    worse_anc = [r["tier"] for r in rows if r["delta_cvar_anchor"] > 1e-6]
    better_anc = [r["tier"] for r in rows if r["delta_cvar_anchor"] < -1e-6]
    out = {
        "dataset": dataset,
        "run": run_name,
        "anchor_source": getattr(cfg, "anchor_source", "endogenous"),
        "limit_per_tier": limit,
        "feedback": bool(feedback),
        "n_tiers": len(rows),
        "v9_worse": worse,
        "v9_better": better,
        "v9_ties_or_wins": f"{len(rows) - len(worse)}/{len(rows)}",
        "mean_delta_cvar": float(np.mean([r["delta_cvar"] for r in rows])) if rows else None,
        "v9_worse_anchor": worse_anc,
        "v9_better_anchor": better_anc,
        "v9_ties_or_wins_anchor": f"{len(rows) - len(worse_anc)}/{len(rows)}",
        "mean_delta_cvar_anchor": float(np.mean([r["delta_cvar_anchor"] for r in rows])) if rows else None,
        "mean_median_base": float(np.mean([r["base"]["q_median"] for r in rows])) if rows else None,
        "mean_median_v9": float(np.mean([r["v9"]["q_median"] for r in rows])) if rows else None,
        "mean_anchor_cvar": float(np.mean([r["anchor"]["cvar_log"] for r in rows])) if rows else None,
        "rows": rows,
    }
    out_dir = os.path.join(results_root, dataset)
    os.makedirs(out_dir, exist_ok=True)
    tag = "" if run_name == dataset else f"_{run_name}"
    fname = ("drift_sql_report" if not feedback else "drift_sql_report_feedback") + tag + ".json"
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return out


def V9Config_for(dataset: str):
    from universal.adace.adacev9.config import V9Config

    return V9Config(dataset=dataset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="stats")
    ap.add_argument("--limit", type=int, default=600,
                    help="statements per tier (0 = all)")
    ap.add_argument("--results", default=RESULTS_ROOT)
    ap.add_argument("--run", default=None, help="model directory under results/ (default: dataset)")
    ap.add_argument("--feedback", action="store_true",
                    help="answer each query with the planner residual of the previous one")
    args = ap.parse_args()
    run(args.dataset, limit=args.limit, results_root=args.results, feedback=args.feedback,
        run_name=args.run)


if __name__ == "__main__":
    main()




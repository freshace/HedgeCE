"""External workload-drift benchmark (the 24 v8 tiers).

The tiers live in ``_audit/drift/store/*.npz`` and carry only per-query
``meta(13)``, the planner estimate ``yb``, the truth ``yt`` —?no SQL, so the
44-d featuriser and the learned gate cannot run on them.  That is exactly the
deployment situation the design targets: a *different* workload arrives, the
only thing available is the planner's own estimate plus the portable meta view.

Three policies are compared per tier:

``base``        trust the planner (this is the bar v8 failed to clear)
``mem-raw``     v8 behaviour: always apply the retrieved memory residual
``v9``          the four-quadrant scheduler over [anchor, memory], with an
                online sliding-window drift monitor fed the *base* residual
                (``log y_true - log y_base``) as plan feedback

Acceptance: ``v9`` must not be worse than ``base`` on any tier (delta <= 0 in
CVaR of log Q-error), and where it is better, the bounded-correction quadrant
must be the one that fires.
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

from universal.adace.adacev9.config import (RESULTS_ROOT, V8_AUDIT, V8_CACHE, MemoryConfig,
                                            SchedulerConfig, V9Config)
from universal.adace.adacev9.data.workloads import DRIFT_TIERS, load_drift_store, load_expert_cache
from universal.adace.adacev9.evaluate_metrics import cvar_log, qerror, summarize
from universal.adace.adacev9.memory.schema_rag import RobustScaler, SchemaRAG
from universal.adace.adacev9.model.scheduler import DriftMonitor, MetaScheduler, Q1_FAST, Q2_GATE, Q3_ABSTAIN, Q4_BOUNDED
from universal.adace.adacev9.model.system import AdaCEv9


def build_portable(dataset: str = "stats", base: str = "pg",
                   cfg: Optional[MemoryConfig] = None):
    """Portable view: v8 meta-13 + coarse (J,C) structural bucket.

    Scale note (this was a real bug): ``expert_cache.pool_yb`` is **already in
    natural-log space** (``exp(pool_yb)`` reproduces the planner estimate) while
    ``pool_yb``'s companion ``pool_yt`` is **raw** cardinality.  The residual is
    therefore ``log(pool_yt) - pool_yb`` — not ``log(pool_yt) - log(pool_yb)``,
    which double-logs the estimate and turned a median Q-error of 1.41 into
    1.6e5.
    """
    cache = load_expert_cache(base, dataset, cache_root=V8_CACHE)
    if cache is None:
        raise FileNotFoundError(f"no expert cache for {base}/{dataset}")
    meta = np.asarray(cache.pool_meta, dtype=np.float64)
    resid = np.log(np.maximum(cache.pool_yt, 1.0)) - np.asarray(cache.pool_yb, dtype=np.float64)
    struct = _coarse_key(meta)
    templ = [f"{int(s)}" for s in struct]
    rag = SchemaRAG(cfg or MemoryConfig()).fit(meta, struct, templ, resid)
    return rag, struct


def _coarse_key(meta: np.ndarray) -> np.ndarray:
    """(n_join_cols, n_filter_cols) - the coarsest value-free structural key."""
    j = np.round(meta[:, 2]).astype(np.int64)
    c = np.round(meta[:, 3]).astype(np.int64)
    return j * 1000 + c


def _sanity_check_space(tier: str, est: np.ndarray, truth: np.ndarray) -> None:
    """Fail loudly if a log/raw mismatch ever creeps back in.

    A correct planner estimate on these tiers has a median Q-error near 1.4 and a
    double-logged one lands near 1e5, so anything above 1e3 means the two arrays
    are not in the same space and the tier must not be reported.
    """
    q = np.maximum(est / truth, truth / est)
    med = float(np.median(q))
    if med > 1e3:
        raise ValueError(f"{tier}: median Q-error {med:.3g} -- estimate and truth are in "
                         f"different spaces (store['yb'] is log, store['yt'] is raw)")


def self_veto(sysm: AdaCEv9, correction: float, monitor: Optional[DriftMonitor]) -> float:
    """Thin wrapper so the drift loop can call the scheduler's evidence veto."""
    return sysm.scheduler.evidence_veto(float(correction), monitor)


def evaluate_tier(rag: SchemaRAG, tier: str, sysm: AdaCEv9,
                  cfg: V9Config, feedback: bool = True) -> Optional[dict]:
    store = load_drift_store(tier)
    if store is None:
        return None
    meta = np.asarray(store["meta"], dtype=np.float64)
    # ``store["yb"]`` is log(cardinality); ``store["yt"]`` is raw cardinality.
    a_log = np.maximum(np.asarray(store["yb"], dtype=np.float64), 0.0)
    yt = np.maximum(np.asarray(store["yt"], dtype=np.float64), 1.0)
    yb = np.exp(a_log)
    _sanity_check_space(tier, yb, yt)

    struct = _coarse_key(meta)
    n = len(meta)
    z_all = rag.scaler.transform(meta)
    zmax = np.max(np.abs(z_all), axis=1)
    mem = np.zeros(n)
    d = np.full(n, np.inf)
    sig = np.zeros(n)
    cov = np.zeros(n, dtype=bool)
    hit = np.zeros(n, dtype=bool)
    for i in range(n):
        h = rag.query(z_all[i], int(struct[i]), str(int(struct[i])), already_scaled=True)
        mem[i], d[i], sig[i], cov[i], hit[i] = h.w_mem, h.d_knn, h.sigma, h.coverage, h.template_hit

    # policy: v8 behaviour - always apply the memory residual
    y_raw = a_log + mem

    # policy: v9 scheduler with online feedback
    monitor = DriftMonitor(cfg.scheduler) if feedback else None
    y_v9 = np.zeros(n)
    quads = np.zeros(n, dtype=np.int32)
    for i in range(n):
        dec = sysm.scheduler.decide(
            zmax=float(zmax[i]), d_knn=float(d[i]), coverage=bool(cov[i]),
            template_hit=bool(hit[i]), disagree=0.0, sigma=float(sig[i]),
            gate_w=(np.array([1.0, 0.0, 0.0, 0.0]) if mem[i] == 0 else
                     np.array([1.0 - cfg.scheduler.portable_mem_weight, 0.0, 0.0,
                               cfg.scheduler.portable_mem_weight])),
            mem_resid=float(mem[i]), monitor=monitor)
        quads[i] = dec.quadrant
        if dec.override_log is not None:
            y_v9[i] = a_log[i] + dec.override_log
        else:
            cand = np.array([a_log[i], a_log[i], a_log[i], a_log[i] + mem[i]])
            y_v9[i] = float(np.dot(dec.weights, cand))
        # global evidence veto: the feedback window bounds how far the output may
        # move from the spine, in *every* quadrant (Q1/Q2 used to ignore it and were
        # exactly where the 16 damaged tiers came from)
        y_v9[i] = a_log[i] + self_veto(sysm, y_v9[i] - a_log[i], monitor)
        if monitor is not None:
            monitor.update(math.log(yt[i]) - a_log[i])

    base_m = summarize(yb, yt)
    raw_m = summarize(np.exp(y_raw), yt)
    v9_m = summarize(np.exp(y_v9), yt)
    vb, vr, vv = (np.mean(np.log(qerror(x, yt))) for x in (yb, np.exp(y_raw), np.exp(y_v9)))
    return {
        "tier": tier, "n": int(n),
        "base": base_m, "mem_raw": raw_m, "v9": v9_m,
        "delta_cvar_v9": v9_m["cvar_log"] - base_m["cvar_log"],
        "delta_cvar_raw": raw_m["cvar_log"] - base_m["cvar_log"],
        "delta_median_v9": v9_m["q_median"] - base_m["q_median"],
        "quads": {str(k): float(v) for k, v in zip(*np.unique(quads, return_counts=True))},
        "mean_d_knn": float(np.mean(d[np.isfinite(d)])) if np.isfinite(d).any() else float("inf"),
        "coverage": float(np.mean(cov)),
    }


def run(dataset: str = "stats", results_root: str = RESULTS_ROOT,
        n_boot: int = 0, verbose: bool = True) -> dict:
    import math  # local import: used inside the feedback loop

    cfg = V9Config(dataset=dataset)
    sysm = AdaCEv9(cfg, None)  # scheduler only; catalog/gate unused on this path
    sysm.scheduler = MetaScheduler(cfg.scheduler)
    rag, struct = build_portable(dataset)
    # calibrate the scheduler on the pool's own portable distances
    d_pool = np.array([rag.query(rag.Z[i], int(struct[i]), str(int(struct[i])),
                                 exclude=i, already_scaled=True).d_knn for i in range(min(len(struct), 4000))])
    d_pool = d_pool[np.isfinite(d_pool)]
    sysm.scheduler.calibrate(d_pool, np.zeros_like(d_pool), np.zeros_like(d_pool))

    rows: List[dict] = []
    for tier in DRIFT_TIERS:
        rec = evaluate_tier(rag, tier, sysm, cfg)
        if rec is None:
            continue
        rows.append(rec)
        if verbose:
            print(f"{tier:36s} base cvar {rec['base']['cvar_log']:8.3f}  "
                  f"raw {rec['mem_raw']['cvar_log']:8.3f} ({rec['delta_cvar_raw']:+.3f})  "
                  f"v9 {rec['v9']['cvar_log']:8.3f} ({rec['delta_cvar_v9']:+.3f})  "
                  f"quads {rec['quads']}", flush=True)

    worse = [r["tier"] for r in rows if r["delta_cvar_v9"] > 1e-6]
    better = [r["tier"] for r in rows if r["delta_cvar_v9"] < -1e-6]
    raw_worse = [r["tier"] for r in rows if r["delta_cvar_raw"] > 1e-6]
    summary = {
        "dataset": dataset,
        "n_tiers": len(rows),
        "v9_worse": worse, "v9_better": better,
        "v9_ties_or_wins": f"{len(rows) - len(worse)}/{len(rows)}",
        "mem_raw_worse": len(raw_worse),
        "mean_delta_cvar_v9": float(np.mean([r["delta_cvar_v9"] for r in rows])),
        "mean_delta_cvar_raw": float(np.mean([r["delta_cvar_raw"] for r in rows])),
        "mean_median_v9": float(np.mean([r["v9"]["q_median"] for r in rows])),
        "mean_median_base": float(np.mean([r["base"]["q_median"] for r in rows])),
        "rows": rows,
    }
    out_dir = os.path.join(results_root, dataset)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "drift_report.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    if verbose:
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="stats")
    ap.add_argument("--results", default=RESULTS_ROOT)
    args = ap.parse_args()
    run(args.dataset, results_root=args.results)


if __name__ == "__main__":
    main()




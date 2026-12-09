"""Train AdaCE-v9 on one dataset and write a self-describing run directory.

    python -m universal.adace.adacev9.train --dataset stats

Produces ``results/<dataset>/``::

    config.json           every knob that produced the numbers
    model/                system.pkl, memory.npz, features.json
    train_report.json     pool-side and held-out diagnostics (anchor error,
                          OOF expert MAE, gate curve, scheduler calibration)
                          (use ``evaluate.py`` to produce ``evaluate_report.json``)

The pool is the *finetune* workload (50 000 queries); the test set is the
dataset's own ``workloads.sql`` test split, which no model in this package ever
sees during fit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from universal.adace.adacev9.anchor.endogenous import measure_anchor_latency
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import qerror, summarize
from universal.adace.adacev9.model.system import AdaCEv9


def train(dataset: str, pool_limit: int = 50_000, seeds=(42,), verbose: bool = True,
          results_root: str = RESULTS_ROOT, anchor_source: str = "endogenous") -> dict:
    cfg = V9Config(dataset=dataset, seeds=tuple(seeds), anchor_source=anchor_source)
    cfg.gate.seed = int(seeds[0])
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    pool_raw = load_workload(dataset, "finetune")
    test = load_workload(dataset, "test")
    n_pool_raw = len(pool_raw)
    pool, n_dedup_dropped = dedup_against(pool_raw, test.specs)
    if pool_limit and len(pool) > pool_limit:
        idx = np.linspace(0, len(pool) - 1, pool_limit).astype(np.int64)
        pool = pool.subset(idx)
    _, rem_ov = dedup_against(pool, test.specs)
    if rem_ov != 0:
        raise RuntimeError(f"{dataset}: canonical test overlap persisted after dedup ({rem_ov})")
    if verbose:
        print(f"[data] pool {len(pool)} (raw {n_pool_raw}, dedup -{n_dedup_dropped})  "
              f"test {len(test)}  catalog {cat.summary()['tables']} tables",
              flush=True)

    run_name = dataset if anchor_source == "endogenous" else f"{dataset}_planner"
    out_dir = os.path.join(results_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    sysm = AdaCEv9(cfg, cat)

    def _override(wl):
        if anchor_source != "planner":
            return None
        return np.log(np.maximum(np.asarray(wl.ref_est, dtype=np.float64), 1.0))

    hist = sysm.fit(pool.specs, pool.truth, verbose=verbose if verbose else False,
                    anchor_override=_override(pool))

    t0 = time.time()
    pred = sysm.predict(test.specs, anchor_override=_override(test))
    test_seconds = time.time() - t0

    anchor_stats = summarize(np.exp(pred.anchor_log), test.truth)
    system_stats = summarize(pred.y, test.truth)

    # anchor latency on the test workload
    lat = measure_anchor_latency(sysm.anchor, test.specs[:300], warmup=30, reps=3)

    report = {
        "dataset": dataset,
        "anchor_source": anchor_source,
        "run": run_name,
        "n_pool": len(pool),
        "n_pool_raw": int(n_pool_raw),
        "n_dedup_dropped": int(n_dedup_dropped),
        "canonical_test_overlap": 0,
        "n_test": len(test),
        "fit": hist,
        "anchor_test": anchor_stats,
        "system_test": system_stats,
        "quadrants": {str(k): v for k, v in pred.quadrant_share().items()},
        "memory_coverage": float(np.mean(pred.coverage)),
        "anchor_latency_ms": lat["median_ms"],
        "predict_seconds_total": round(test_seconds, 2),
        "predict_ms_per_query": round(test_seconds / max(len(test), 1) * 1e3, 3),
    }

    sysm.save(os.path.join(out_dir, "model"))
    cfg.dump(os.path.join(out_dir, "config.json"))
    with open(os.path.join(out_dir, "train_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)

    if verbose:
        print(json.dumps({k: report[k] for k in
                          ("anchor_test", "system_test", "quadrants", "memory_coverage")},
                         indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pool-limit", type=int, default=50_000)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--results", default=RESULTS_ROOT)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--anchor", default="endogenous", choices=["endogenous", "planner"])
    args = ap.parse_args()
    train(args.dataset, pool_limit=args.pool_limit,
          seeds=[int(s) for s in args.seeds.split(",")],
          verbose=not args.quiet, results_root=args.results,
          anchor_source=args.anchor)


if __name__ == "__main__":
    main()


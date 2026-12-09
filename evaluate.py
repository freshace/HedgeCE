"""Evaluate a trained AdaCE-v9 model against anchors and the v8 baselines.

    python -m universal.adace.adacev9.evaluate --dataset stats

Significance is a paired **template-cluster bootstrap** (2 000 draws) of the
CVaR-of-log-Q-error difference, not a per-query t-test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from typing import Dict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from universal.adace.adacev9.anchor.endogenous import measure_anchor_latency
from universal.adace.adacev9.anchor.legacy import LegacyEquiWidthAnchor
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import load_expert_cache, load_workload
from universal.adace.adacev9.evaluate_metrics import (cluster_bootstrap_delta, holm, seed_of,
                                                      summarize)
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.system import AdaCEv9

BASES = ("pg", "price", "mscn")
DISPLAY = {"pg": "PG", "price": "PRICE", "mscn": "MSCN"}


def _align_v8(cache, truth: np.ndarray):
    if cache is None:
        return None
    if len(cache.test_yt) != len(truth):
        return None
    yt = np.maximum(np.asarray(cache.test_yt, dtype=np.float64), 1.0)
    if not np.allclose(yt, truth, rtol=1e-4, atol=1.0):
        return None
    return cache


def evaluate(dataset: str, results_root: str = RESULTS_ROOT, n_boot: int = 2000,
             verbose: bool = True, run: str = None) -> dict:
    run_name = run or dataset
    run_dir = os.path.join(results_root, run_name)
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config(dataset=dataset)
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    test = load_workload(dataset, "test")
    truth = np.maximum(test.truth, 1.0)
    groups = np.array([zlib.crc32(s.template_key().encode()) & 0x7FFFFFFF for s in test.specs])

    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    override = (np.log(np.maximum(np.asarray(test.ref_est, dtype=np.float64), 1.0))
                if getattr(cfg, "anchor_source", "endogenous") == "planner" else None)
    pred = sysm.predict(test.specs, anchor_override=override)

    out: Dict[str, object] = {"dataset": dataset, "n_test": int(len(test))}
    systems: Dict[str, np.ndarray] = {}

    # -- anchors ---------------------------------------------------------
    legacy = LegacyEquiWidthAnchor(dataset)
    legacy_est = np.array([max(legacy.estimate(s).est, 1.0) for s in test.specs])
    fb = sum(legacy.estimate(s).fallback_preds for s in test.specs)
    n_pred = sum(len(s.predicates) for s in test.specs)
    systems["v8-anchor"] = legacy_est
    systems["v9-anchor"] = np.exp(pred.anchor_log)
    out["v8-anchor"] = summarize(legacy_est, truth)
    out["v8-anchor"]["fallback_pred_share"] = float(fb / max(n_pred, 1))
    out["legacy_anchor"] = out["v8-anchor"]
    out["v9-anchor"] = summarize(np.exp(pred.anchor_log), truth)
    out["v9_anchor"] = out["v9-anchor"]

    # -- v8 base estimators ---------------------------------------------
    for base in BASES:
        cache = _align_v8(load_expert_cache(base, dataset), truth)
        if cache is None:
            continue
        est = np.exp(np.asarray(cache.test_yb, dtype=np.float64))
        name = DISPLAY.get(base, base.upper())
        systems[name] = est
        out[name] = summarize(est, truth)
        if cache.test_Y.shape[1] >= 3:
            Y = np.maximum(np.asarray(cache.test_Y, dtype=np.float64), 1.0)
            eqa = np.mean(Y, axis=1)
            systems[f"{name}+EqualArith"] = eqa
            out[f"{name}+EqualArith"] = summarize(eqa, truth)
            eql = np.exp(np.mean(np.log(Y), axis=1))
            systems[f"{name}+EqualLog"] = eql
            out[f"{name}+EqualLog"] = summarize(eql, truth)

    # -- FactorJoin (consolidated official-spec cache) ------------------
    fj_cache = os.path.join(
        os.path.dirname(__file__), "baselines", "factorjoin", "cache", f"factorjoin_{dataset}_preds.npz"
    )
    if os.path.exists(fj_cache):
        fz = np.load(fj_cache)
        f_yt = np.maximum(np.asarray(fz["test_yt"], dtype=np.float64), 1.0)
        if len(f_yt) == len(truth) and np.allclose(f_yt, truth, rtol=1e-4, atol=1.0):
            fj_est = np.exp(np.asarray(fz["test_yb"], dtype=np.float64))
            systems["FactorJoin"] = fj_est
            out["FactorJoin"] = summarize(fj_est, truth)

    # -- the system's own single-expert baselines -----------------------
    pack = featurize(test.specs, cat, sysm.anchor, anchor_log_override=override)
    state = sysm.prepare(pack)
    l_only = np.exp(AdaCEv9._clamp(state["l_log"], pack.lo, pack.hi))
    t2_only = np.exp(AdaCEv9._clamp(state["t2_log"], pack.lo, pack.hi))
    n_only = np.exp(AdaCEv9._clamp(state["n_log"], pack.lo, pack.hi))
    systems["L_only"] = l_only
    systems["T2_only"] = t2_only
    systems["N_only"] = n_only
    out["L_only"] = summarize(l_only, truth)
    out["T2_only"] = summarize(t2_only, truth)
    out["N_only"] = summarize(n_only, truth)

    # -- the system ------------------------------------------------------
    systems["AdaCE-v9"] = pred.y
    out["AdaCE-v9"] = summarize(pred.y, truth)
    out["quadrants"] = {str(k): v for k, v in pred.quadrant_share().items()}
    out["memory_coverage"] = float(np.mean(pred.coverage))
    out["mean_weights"] = dict(zip(["anchor", "L", "T2", "N"],
                                   np.mean(pred.weights, axis=0).round(4).tolist()))
    q2_mask = (pred.quadrant == 2)
    out["sparsity"] = {
        "ge1_zero_all": float(np.mean(np.any(pred.weights < 1e-6, axis=1))),
        "active_all": float(np.mean(np.sum(pred.weights > 1e-6, axis=1))),
        "q1_skip": float(np.mean(pred.quadrant == 1)),
        "ge1_zero_q2": float(np.mean(np.any(pred.weights[q2_mask] < 1e-6, axis=1))) if q2_mask.any() else 0.0,
        "active_q2": float(np.mean(np.sum(pred.weights[q2_mask] > 1e-6, axis=1))) if q2_mask.any() else 0.0,
    }

    # -- significance vs every baseline, with a Holm correction -----------
    refs = {k: v for k, v in systems.items() if k != "AdaCE-v9"}
    best_ref = min(refs, key=lambda k: summarize(refs[k], truth)["q_p95"]) \
        if refs else "v9-anchor"
    out["reference"] = best_ref
    sig = {}
    for name in refs:
        rec = cluster_bootstrap_delta(
            pred.y, refs[name], truth, groups, n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs", name), stat="cvar_log")
        rec["median"] = cluster_bootstrap_delta(
            pred.y, refs[name], truth, groups, n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-median", name), stat="median")
        rec["log_mae"] = cluster_bootstrap_delta(
            pred.y, refs[name], truth, groups, n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-log_mae", name), stat="log_mae")
        rec["q95"] = cluster_bootstrap_delta(
            pred.y, refs[name], truth, groups, n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-q95", name), stat="q95")
        rec["q99"] = cluster_bootstrap_delta(
            pred.y, refs[name], truth, groups, n_boot=n_boot,
            seed=seed_of(dataset, "v9-vs-q99", name), stat="q99")
        sig[name] = rec
    names = list(sig.keys())
    adj_cvar = holm([sig[n]["p_boot"] for n in names])
    adj_med = holm([sig[n]["median"]["p_boot"] for n in names])
    adj_lmae = holm([sig[n]["log_mae"]["p_boot"] for n in names])
    adj_q95 = holm([sig[n]["q95"]["p_boot"] for n in names])
    adj_q99 = holm([sig[n]["q99"]["p_boot"] for n in names])
    for n, a, b, c, d, e in zip(names, adj_cvar, adj_med, adj_lmae, adj_q95, adj_q99):
        sig[n]["p_holm_cvar"] = float(a)
        sig[n]["p_holm_median"] = float(b)
        sig[n]["p_holm_log_mae"] = float(c)
        sig[n]["p_holm_q95"] = float(d)
        sig[n]["p_holm_q99"] = float(e)
    out["significance"] = sig

    # -- latency ---------------------------------------------------------
    lat = measure_anchor_latency(sysm.anchor, test.specs, warmup=30, reps=3)
    out["anchor_latency_ms"] = lat["median_ms"]
    out["e2e_latency_ms"] = _e2e_latency(sysm, test.specs, n=0, reps=3)
    out["coverage_mix"] = _source_mix(test.specs, sysm)

    if verbose:
        _print_table(out)
    with open(os.path.join(run_dir, "evaluate_report.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


def _e2e_latency(sysm, specs, n: int = 0, reps: int = 3) -> float:
    """Sequential single-query latency via ``predict_one``, on warm caches."""
    import time

    sample = list(specs) if n <= 0 else list(specs[:n])
    for s in sample[:20]:
        sysm.predict_one(s)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for s in sample:
            sysm.predict_one(s)
        times.append((time.perf_counter() - t0) / max(len(sample), 1) * 1e3)
    return float(np.median(times))


def _source_mix(specs, sysm) -> Dict[str, float]:
    mix: Dict[str, int] = {}
    total = 0
    for s in specs:
        r = sysm.anchor.estimate(s)
        for k, v in r.sources.items():
            mix[v] = mix.get(v, 0) + 1
            total += 1
    return {k: v / max(total, 1) for k, v in mix.items()}


def _print_table(out: dict) -> None:
    rows = []
    for key in ("v8-anchor", "v9-anchor", "PG", "PRICE", "FactorJoin", "MSCN",
                "PG+EqualArith", "PG+EqualLog", "PRICE+EqualArith", "PRICE+EqualLog",
                "L_only", "T2_only", "N_only", "AdaCE-v9"):
        if key not in out or not isinstance(out[key], dict):
            continue
        s = out[key]
        rows.append(f"{key:16s} median {s['q_median']:8.2f}  mean {s['q_mean']:12.1f}  "
                    f"p90 {s['q_p90']:9.1f}  p99 {s['q_p99']:11.1f}  cvar {s['cvar_log']:6.3f}  "
                    f"acc50 {s['acc50']:.3f}")
    print("\n".join(rows))
    print(f"quadrants {out.get('quadrants')}  mem-coverage {out.get('memory_coverage'):.3f}  "
          f"weights {out.get('mean_weights')}")
    sig = out.get("significance", {})
    if sig:
        print("significance (paired template-cluster bootstrap, Holm across baselines):")
        for name, s in sorted(sig.items(), key=lambda kv: kv[1]["p_boot"]):
            print(f"  vs {name:20s} dCVaR {s['delta']:+.3f} [{s['ci_lo']:+.3f},{s['ci_hi']:+.3f}] "
                  f"p {s['p_boot']:.4f} / holm {s.get('p_holm_cvar', float('nan')):.4f}  |  "
                  f"dMedian {s['median']['delta']:+.3f} p {s['median']['p_boot']:.4f} / "
                  f"holm {s.get('p_holm_median', float('nan')):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--results", default=RESULTS_ROOT)
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    evaluate(args.dataset, results_root=args.results, n_boot=args.n_boot, run=args.run)


if __name__ == "__main__":
    main()

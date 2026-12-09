"""Per-component and quantile latency profiler (P50-P99) of one query through HedgeCE."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import load_workload
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.features.schema_block import extract_flat
from universal.adace.adacev9.model.experts import expert_matrix
from universal.adace.adacev9.model.system import AdaCEv9

DISPLAY_NAMES = {"stats": "STATS", "imdb": "IMDB", "ergastf1": "ERGAST-F1"}


def profile_dataset(ds: str, n_queries: int = 0, warmup: int = 30, reps: int = 3,
                    results_root: str = RESULTS_ROOT) -> dict:
    cat = Catalog.load(os.path.join(CATALOG_ROOT, ds))
    run_dir = os.path.join(results_root, ds)
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config(dataset=ds)
    test = load_workload(ds, "test")
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    all_specs = list(test.specs)
    specs = all_specs if n_queries <= 0 else all_specs[:min(len(all_specs), n_queries)]
    nq = len(specs)
    wup = min(warmup, nq)

    def bench_avg(fn, n=None) -> float:
        lim = min(n or nq, nq)
        for j in range(min(warmup, lim)):
            fn(specs[j])
        t0 = time.perf_counter()
        for i in range(lim):
            fn(specs[i])
        return (time.perf_counter() - t0) / max(lim, 1) * 1e3

    t_anchor_ms = bench_avg(lambda s: sysm.anchor.estimate(s), n=nq)
    t_feat_ms = bench_avg(lambda s: extract_flat(s, cat, sysm.anchor.estimate(s)), n=nq)

    # Per-query warm latency distribution via predict_one
    for j in range(wup):
        sysm.predict_one(specs[j])
    pass_means = []
    per_q_reps = np.empty((reps, nq), dtype=np.float64)
    for r in range(reps):
        tp0 = time.perf_counter()
        for i, s in enumerate(specs):
            q0 = time.perf_counter()
            sysm.predict_one(s)
            per_q_reps[r, i] = (time.perf_counter() - q0) * 1e3
        pass_means.append((time.perf_counter() - tp0) / max(nq, 1) * 1e3)
    per_q_ms = np.median(per_q_reps, axis=0)

    pack = featurize(specs, cat, sysm.anchor)
    Z = sysm.scaler.transform(pack.X)
    Xe = expert_matrix(Z, pack.anchor_log).astype(np.float32)

    n_iter = 200
    for j in range(20):
        sysm.tree.predict(Xe[j % len(Xe): (j % len(Xe)) + 1])
    t0 = time.perf_counter()
    for j in range(n_iter):
        k = j % len(Xe)
        sysm.tree.predict(Xe[k: k + 1])
    t_tree_us = (time.perf_counter() - t0) / n_iter * 1e6

    if sysm.direct_tree is not None:
        for j in range(20):
            sysm.direct_tree.predict(Xe[j % len(Xe): (j % len(Xe)) + 1])
        t0 = time.perf_counter()
        for j in range(n_iter):
            k = j % len(Xe)
            sysm.direct_tree.predict(Xe[k: k + 1])
        t_dtree_us = (time.perf_counter() - t0) / n_iter * 1e6
    else:
        t_dtree_us = 0.0

    if sysm.neural is not None:
        for j in range(20):
            sysm.neural.predict_one(Xe[j % len(Xe)])
        t0 = time.perf_counter()
        for j in range(n_iter):
            sysm.neural.predict_one(Xe[j % len(Xe)])
        t_neural_us = (time.perf_counter() - t0) / n_iter * 1e6
    else:
        t_neural_us = 0.0

    for j in range(20):
        k = j % len(Z)
        sysm.memory.query(Z[k], int(pack.struct_keys[k]), pack.template_keys[k],
                          struct_coarse=int(pack.struct_coarse[k]))
    t0 = time.perf_counter()
    for j in range(n_iter):
        k = j % len(Z)
        sysm.memory.query(Z[k], int(pack.struct_keys[k]), pack.template_keys[k],
                          struct_coarse=int(pack.struct_coarse[k]))
    t_mem_us = (time.perf_counter() - t0) / n_iter * 1e6

    state = sysm.prepare(pack)
    Xg32 = state["Xg"].astype(np.float32)
    for j in range(20):
        sysm.gate.forward_numpy_one(Xg32[j % len(Xg32)])
    t0 = time.perf_counter()
    for j in range(n_iter):
        sysm.gate.forward_numpy_one(Xg32[j % len(Xg32)])
    t_gate_us = (time.perf_counter() - t0) / n_iter * 1e6

    mean_pass_ms = float(np.median(pass_means))
    prof = {
        "dataset": DISPLAY_NAMES.get(ds, ds.upper()),
        "dataset_key": ds,
        "n_queries": int(nq),
        "warmup": int(wup),
        "reps": int(reps),
        "anchor_us": round(float(t_anchor_ms * 1e3), 2),
        "feat_total_us": round(float(t_feat_ms * 1e3), 2),
        "L_us": round(float(t_tree_us), 2),
        "T2_us": round(float(t_dtree_us), 2),
        "N_us": round(float(t_neural_us), 2),
        "memory_us": round(float(t_mem_us), 2),
        "gate_us": round(float(t_gate_us), 2),
        "predict_one_ms": round(mean_pass_ms, 4),
        "mean_ms": round(float(np.mean(per_q_ms)), 4),
        "p50_ms": round(float(np.percentile(per_q_ms, 50)), 4),
        "p75_ms": round(float(np.percentile(per_q_ms, 75)), 4),
        "p90_ms": round(float(np.percentile(per_q_ms, 90)), 4),
        "p95_ms": round(float(np.percentile(per_q_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(per_q_ms, 99)), 4),
        "max_ms": round(float(np.max(per_q_ms)), 4),
    }
    os.makedirs(run_dir, exist_ok=True)
    out_path = os.path.join(run_dir, "latency_profile.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(prof, fh, indent=1, ensure_ascii=False)

    print(
        f"{ds}: anchor {prof['anchor_us']:.1f}us  extract_flat(incl anchor) {t_feat_ms:.3f}ms  "
        f"predict_one mean={prof['mean_ms']:.3f}ms  p50={prof['p50_ms']:.3f}  "
        f"p75={prof['p75_ms']:.3f}  p90={prof['p90_ms']:.3f}  "
        f"p95={prof['p95_ms']:.3f}  p99={prof['p99_ms']:.3f}  max={prof['max_ms']:.3f}ms",
        flush=True,
    )
    print(
        f"   L(1row) {prof['L_us']:.1f}us  T2(1row) {prof['T2_us']:.1f}us  "
        f"N(1row) {prof['N_us']:.1f}us  memory {prof['memory_us']:.1f}us  gate(1row) {prof['gate_us']:.1f}us",
        flush=True,
    )
    return prof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="stats")
    ap.add_argument("--n-queries", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--results", default=RESULTS_ROOT)
    args = ap.parse_args()
    profile_dataset(args.dataset, n_queries=args.n_queries, warmup=args.warmup,
                    reps=args.reps, results_root=args.results)


if __name__ == "__main__":
    main()

"""Seed study: stability across gate/tree/MLP random seeds."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.system import AdaCEv9


def one(dataset: str, seed: int, pool_limit: int = 50_000) -> dict:
    cfg = V9Config(dataset=dataset, seeds=(seed,))
    cfg.gate.seed = seed
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    pool = load_workload(dataset, "finetune")
    test = load_workload(dataset, "test")
    pool, _ = dedup_against(pool, test.specs)
    if pool_limit and len(pool) > pool_limit:
        idx = np.linspace(0, len(pool) - 1, pool_limit).astype(np.int64)
        pool = pool.subset(idx)
    truth = np.maximum(test.truth, 1.0)

    sysm = AdaCEv9(cfg, cat)
    sysm.fit(pool.specs, pool.truth, verbose=False)

    pack = featurize(test.specs, cat, sysm.anchor)
    state = sysm.prepare(pack)
    l_only = np.exp(AdaCEv9._clamp(state["l_log"], pack.lo, pack.hi))
    t2_only = np.exp(AdaCEv9._clamp(state["t2_log"], pack.lo, pack.hi))
    pred = sysm.predict_pack(pack)

    s_sys = summarize(pred.y, truth)
    s_l = summarize(l_only, truth)
    s_t2 = summarize(t2_only, truth)
    cols = ("q_median", "q_p50", "q_p75", "q_p90", "q_p95", "q_p99", "q_max", "q_gmean", "log_mae", "cvar_log", "acc50")
    return {
        "seed": seed,
        "system": {k: s_sys[k] for k in cols},
        "l_only": {k: s_l[k] for k in cols},
        "t2_only": {k: s_t2[k] for k in cols},
        "delta_cvar": s_sys["cvar_log"] - s_l["cvar_log"],
        "delta_cvar_vs_t2": s_sys["cvar_log"] - s_t2["cvar_log"],
        "delta_log_mae": s_sys["log_mae"] - s_l["log_mae"],
        "delta_log_mae_vs_t2": s_sys["log_mae"] - s_t2["log_mae"],
        "delta_q95": s_sys["q_p95"] - s_l["q_p95"],
        "delta_q99": s_sys["q_p99"] - s_l["q_p99"],
        "delta_median": s_sys["q_median"] - s_l["q_median"],
        "delta_acc": s_sys["acc50"] - s_l["acc50"],
        "q1_share": float((pred.quadrant == 1).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="stats")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for sd in seeds:
        rec = one(args.dataset, sd)
        rows.append(rec)
        print(f"seed {sd}: system {rec['system']['q_median']:.2f}/{rec['system']['cvar_log']:.3f}/"
              f"{rec['system']['acc50']:.3f}  L_only {rec['l_only']['q_median']:.2f}/"
              f"{rec['l_only']['cvar_log']:.3f}/{rec['l_only']['acc50']:.3f}  "
              f"T2_only {rec['t2_only']['q_median']:.2f}/{rec['t2_only']['cvar_log']:.3f}/"
              f"{rec['t2_only']['acc50']:.3f}  dL {rec['delta_cvar']:+.3f}  dT2 {rec['delta_cvar_vs_t2']:+.3f}",
              flush=True)
    d = np.array([r["delta_cvar"] for r in rows])
    dt2 = np.array([r["delta_cvar_vs_t2"] for r in rows])
    dm = np.array([r["delta_median"] for r in rows])
    print(f"\n{args.dataset}: dCVaR_vs_L mean {d.mean():+.3f} min {d.min():+.3f} max {d.max():+.3f} "
          f"| dCVaR_vs_T2 mean {dt2.mean():+.3f} min {dt2.min():+.3f} max {dt2.max():+.3f} "
          f"| dMedian_vs_L mean {dm.mean():+.3f}")
    out_dir = os.path.join(RESULTS_ROOT, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "seed_study.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": args.dataset, "rows": rows}, fh, indent=1, ensure_ascii=False)
    print("[saved]", out)


if __name__ == "__main__":
    main()

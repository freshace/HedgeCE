"""Evaluate unconstrained Stacking baselines (Ridge, Huber, LGBM) and Oracle routing bounds.

Compares HedgeCE against:
  - RidgeStacking (L2 linear stacking over OOF [a, L, T2, N])
  - HuberStacking (robust linear stacking over OOF [a, L, T2, N])
  - LGBMStacking (non-linear tree stacking over 56-d gate context Xg)
  - Equal-3 (uniform log-average over [L, T2, N])
  - OracleExperts3 / OracleAll4 (per-query hindsight minimum error upper bound)

Evaluates both stationary benchmarks (STATS, IMDB, ERGAST-F1) with 2,000-draw
template-cluster bootstrap + Holm correction, and 24-tier WDB SQL drift (STATS).

Usage::
    python -m universal.adace.adacev9.tools.eval_stacking_oracle
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import zlib
from typing import Dict, List

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9 import drift_sql
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, holm, seed_of, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.scheduler import DriftMonitor
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql
from universal.adace.adacev9.tools._ablate_shared import _build_oof_pool_ctx


def _oracle_preds(cand: np.ndarray, y_log: np.ndarray, cols: List[int]) -> np.ndarray:
    sub = cand[:, cols]
    err = np.abs(sub - y_log[:, None])
    best = np.argmin(err, axis=1)
    return sub[np.arange(len(y_log)), best]


def _fit_stackers(ctx: dict) -> dict:
    cand = ctx["cand_pool"]
    a_pool = ctx["a_pool"]
    resid = ctx["resid_pool"]
    y = a_pool + resid

    ridge = Ridge(alpha=1.0, random_state=42).fit(cand, y)
    huber = HuberRegressor(epsilon=2.0, max_iter=500, alpha=1e-2).fit(cand, y)
    lgbm = lgb.LGBMRegressor(
        n_estimators=250,
        num_leaves=63,
        learning_rate=0.06,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    ).fit(cand, resid)
    return {"RidgeStacking": ridge, "HuberStacking": huber, "LGBMStacking": lgbm}


def eval_static_dataset(ds: str, n_boot: int = 2000) -> dict:
    run_dir = os.path.join(RESULTS_ROOT, ds)
    cfg = V9Config.load(os.path.join(run_dir, "config.json"))
    cat = Catalog.load(os.path.join(CATALOG_ROOT, ds))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))

    pool_raw = load_workload(ds, "finetune")
    test = load_workload(ds, "test")
    pool, _ = dedup_against(pool_raw, test.specs)
    if len(pool) > 50_000:
        idx = np.linspace(0, len(pool) - 1, 50_000).astype(np.int64)
        pool = pool.subset(idx)

    pack_pool = featurize(pool.specs, cat, sysm.anchor)
    y_pool = np.log(np.maximum(pool.truth, 1.0))
    ctx = _build_oof_pool_ctx(sysm, cfg, pack_pool, y_pool)
    stackers = _fit_stackers(ctx)

    pack_test = featurize(test.specs, cat, sysm.anchor)
    st_test = sysm.prepare(pack_test, need_memory=True)
    pred_hedge = sysm.predict_pack(pack_test)

    truth_test = np.maximum(np.asarray(test.truth, dtype=np.float64), 1.0)
    y_test_log = np.log(truth_test)
    cand_test = st_test["cand"]

    def _clamp_exp(raw_log: np.ndarray) -> np.ndarray:
        return np.exp(AdaCEv9._clamp(raw_log, pack_test.lo, pack_test.hi))

    preds: Dict[str, np.ndarray] = {
        "HedgeCE": pred_hedge.y,
        "Equal-3": _clamp_exp(np.mean(cand_test[:, 1:4], axis=1)),
        "RidgeStacking": _clamp_exp(stackers["RidgeStacking"].predict(cand_test)),
        "HuberStacking": _clamp_exp(stackers["HuberStacking"].predict(cand_test)),
        "LGBMStacking": _clamp_exp(st_test["a_log"] + stackers["LGBMStacking"].predict(cand_test)),
        "OracleExperts3": _clamp_exp(_oracle_preds(cand_test, y_test_log, [1, 2, 3])),
        "OracleAll4": _clamp_exp(_oracle_preds(cand_test, y_test_log, [0, 1, 2, 3])),
    }

    groups = np.array([zlib.crc32(s.template_key().encode()) & 0x7FFFFFFF for s in test.specs], dtype=np.int64)
    metrics = {k: summarize(v, truth_test) for k, v in preds.items()}
    comp_keys = [k for k in preds if k != "HedgeCE"]
    sig_vs_hedge: Dict[str, dict] = {}
    for k in comp_keys:
        # delta < 0 means HedgeCE is better (lower Q-error)
        d_lm = cluster_bootstrap_delta(
            preds["HedgeCE"], preds[k], truth_test, groups,
            n_boot=n_boot, seed=seed_of(ds, "stack-lm", k), stat="log_mae",
        )
        d_q95 = cluster_bootstrap_delta(
            preds["HedgeCE"], preds[k], truth_test, groups,
            n_boot=n_boot, seed=seed_of(ds, "stack-q95", k), stat="q95",
        )
        sig_vs_hedge[k] = {"log_mae": d_lm, "q95": d_q95}

    # Holm across the 3 learned stackers + Equal-3 (exclude Oracles from null-test family)
    test_keys = ["Equal-3", "RidgeStacking", "HuberStacking", "LGBMStacking"]
    p_lm = holm([sig_vs_hedge[k]["log_mae"]["p_boot"] for k in test_keys])
    p_95 = holm([sig_vs_hedge[k]["q95"]["p_boot"] for k in test_keys])
    for k, hl, h95 in zip(test_keys, p_lm, p_95):
        sig_vs_hedge[k]["log_mae"]["p_holm"] = float(hl)
        sig_vs_hedge[k]["q95"]["p_holm"] = float(h95)

    ridge_coef = {
        "intercept": float(stackers["RidgeStacking"].intercept_),
        "coef": [float(x) for x in stackers["RidgeStacking"].coef_],
    }
    huber_coef = {
        "intercept": float(stackers["HuberStacking"].intercept_),
        "coef": [float(x) for x in stackers["HuberStacking"].coef_],
    }
    return {
        "dataset": ds,
        "n_pool": int(len(pool)),
        "n_test": int(len(test)),
        "metrics": metrics,
        "sig_hedgece_minus_baseline": sig_vs_hedge,
        "ridge_params": ridge_coef,
        "huber_params": huber_coef,
        "stackers": stackers,
        "sysm": sysm,
        "cat": cat,
    }


def eval_stats_drift(stats_bundle: dict) -> dict:
    sysm: AdaCEv9 = stats_bundle["sysm"]
    cat: Catalog = stats_bundle["cat"]
    stackers = stats_bundle["stackers"]

    tiers_out: List[dict] = []
    for tier in drift_sql.TIERS:
        rows = drift_sql.load_tier_rows(tier)
        stmts = drift_sql.load_tier_sql(tier)
        specs, truth = [], []
        for r in rows:
            idx = int(r["i"])
            if not (0 <= idx < len(stmts)):
                continue
            sp = parse_sql(stmts[idx])
            if not sp.tables or r.get("truth") is None:
                continue
            specs.append(sp)
            truth.append(float(r["truth"]))
        truth_arr = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
        y_log = np.log(truth_arr)

        pack = featurize(specs, cat, sysm.anchor)
        st = sysm.prepare(pack, need_memory=True)
        cand = st["cand"]
        a_log = pack.anchor_log

        raw_logs = {
            "Equal-3": np.mean(cand[:, 1:4], axis=1),
            "RidgeStacking": stackers["RidgeStacking"].predict(cand),
            "HuberStacking": stackers["HuberStacking"].predict(cand),
            "LGBMStacking": a_log + stackers["LGBMStacking"].predict(cand),
            "OracleExperts3": _oracle_preds(cand, y_log, [1, 2, 3]),
            "OracleAll4": _oracle_preds(cand, y_log, [0, 1, 2, 3]),
        }

        # HedgeCE (w/o FB and w/ FB)
        pred_nofb = sysm.predict_pack(pack)
        mon_h = DriftMonitor(sysm.cfg.scheduler)
        y_h_fb = np.empty(len(specs), dtype=np.float64)
        for i in range(len(specs)):
            pi = sysm.predict([specs[i]], monitor=mon_h)
            y_h_fb[i] = float(pi.y[0])
            mon_h.update(math.log(truth_arr[i]) - float(pi.anchor_log[0]))

        tier_rec: dict = {"tier": tier, "n": int(len(specs)), "no_fb": {}, "with_fb": {}}
        tier_rec["no_fb"]["HedgeCE"] = summarize(pred_nofb.y, truth_arr)
        tier_rec["with_fb"]["HedgeCE"] = summarize(y_h_fb, truth_arr)

        llo = np.log(np.maximum(pack.lo, 1.0))
        lhi = np.log(np.maximum(pack.hi, 1.0))
        blo, bhi = np.minimum(llo, lhi), np.maximum(llo, lhi)

        for name, larr in raw_logs.items():
            est_nofb = np.exp(AdaCEv9._clamp(larr, pack.lo, pack.hi))
            tier_rec["no_fb"][name] = summarize(est_nofb, truth_arr)
            if name.startswith("Oracle"):
                tier_rec["with_fb"][name] = tier_rec["no_fb"][name]
                continue
            mon = DriftMonitor(sysm.cfg.scheduler)
            y_fb = np.empty(len(specs), dtype=np.float64)
            for i in range(len(specs)):
                ai = float(a_log[i])
                yv = ai + sysm.scheduler.evidence_veto(float(larr[i]) - ai, mon)
                if yv < blo[i]:
                    yv = float(blo[i])
                elif yv > bhi[i]:
                    yv = float(bhi[i])
                y_fb[i] = math.exp(yv)
                mon.update(math.log(truth_arr[i]) - ai)
            tier_rec["with_fb"][name] = summarize(y_fb, truth_arr)

        tiers_out.append(tier_rec)

    methods = ["HedgeCE", "Equal-3", "RidgeStacking", "HuberStacking", "LGBMStacking", "OracleExperts3", "OracleAll4"]
    overall: dict = {"no_fb": {}, "with_fb": {}}
    for mode in ("no_fb", "with_fb"):
        for m in methods:
            overall[mode][m] = {
                "mean_p50": float(np.mean([t[mode][m]["q_p50"] for t in tiers_out])),
                "mean_gmean": float(np.mean([t[mode][m]["q_gmean"] for t in tiers_out])),
                "mean_p90": float(np.mean([t[mode][m]["q_p90"] for t in tiers_out])),
                "mean_p95": float(np.mean([t[mode][m]["q_p95"] for t in tiers_out])),
                "mean_p99": float(np.mean([t[mode][m]["q_p99"] for t in tiers_out])),
                "mean_cvar": float(np.mean([t[mode][m]["cvar_log"] for t in tiers_out])),
            }
    return {"overall": overall, "tiers": tiers_out}


def main() -> None:
    t0 = time.time()
    static_out: dict = {}
    bundles: dict = {}
    for ds in ("stats", "imdb", "ergastf1"):
        res = eval_static_dataset(ds, n_boot=2000)
        bundles[ds] = res
        static_out[ds] = {k: v for k, v in res.items() if k not in ("stackers", "sysm", "cat")}
        print(f"=== Static {ds} ===")
        for m in ("HedgeCE", "Equal-3", "RidgeStacking", "HuberStacking", "LGBMStacking", "OracleExperts3", "OracleAll4"):
            s = res["metrics"][m]
            print(f"  {m:15s}: Q50={s['q_p50']:5.2f} GM-Q={s['q_gmean']:6.3f} Q95={s['q_p95']:7.2f} Q99={s['q_p99']:8.1f} Max={s['q_max']:9.1f}")

    print("=== STATS 24-Tier Drift ===")
    drift_out = eval_stats_drift(bundles["stats"])
    for mode in ("no_fb", "with_fb"):
        print(f"  [{mode}]")
        for m, s in drift_out["overall"][mode].items():
            print(f"    {m:15s}: Q50={s['mean_p50']:5.2f} GM-Q={s['mean_gmean']:6.3f} Q95={s['mean_p95']:9.1f} Q99={s['mean_p99']:10.1f}")

    out_path = os.path.join(RESULTS_ROOT, "stacking_oracle_report.json")
    payload = {
        "seconds": round(time.time() - t0, 1),
        "static": static_out,
        "stats_drift": drift_out,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out_path} in {payload['seconds']}s")


if __name__ == "__main__":
    main()

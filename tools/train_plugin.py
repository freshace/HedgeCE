"""Plug-in benchmark runner: attach AdaCE-v9 gate/experts atop X in {PG, PRICE, DeepDB, MSCN}.

Trains cleanly into ``results/plugin/<base>_<ds>/`` without touching any existing
model/result files under ``results/<ds>/``. Supports parallel per-dataset execution
followed by ``--aggregate`` to compute global 12-config Holm-corrected significance.

Usage::

    python -m universal.adace.adacev9.tools.train_plugin --dataset stats
    python -m universal.adace.adacev9.tools.train_plugin --aggregate
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import canonical_sql_sig, load_expert_cache, load_workload
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, holm, seed_of, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql

DATASETS = ("stats", "imdb", "ergastf1")
BASES = ("pg", "price", "mscn", "factorjoin")
DISPLAY = {"pg": "PG", "price": "PRICE", "mscn": "MSCN", "factorjoin": "FactorJoin"}
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
V9_BASELINES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "baselines"))
PLUGIN_ROOT = os.path.join(RESULTS_ROOT, "plugin")


def _align_finetune_pool(cache, ds: str, base: str) -> Tuple[List, np.ndarray, np.ndarray, dict]:
    """Align cache pool rows to full ``finetune`` workload via backward tail-anchored scan."""
    pool = load_workload(ds, "finetune")
    pyt = np.asarray(cache.pool_yt, dtype=np.float64)
    pyb = np.asarray(cache.pool_yb, dtype=np.float64)
    pt = np.asarray(pool.truth, dtype=np.float64)
    pr_log = np.log(np.maximum(np.asarray(pool.ref_est, dtype=np.float64), 1.0))

    ho_tables: Optional[List[List[str]]] = None
    if base == "mscn":
        ho_local = os.path.join(V9_BASELINES, "mscn", "models", ds, "held_out_data.pkl")
        ho_path = ho_local if os.path.exists(ho_local) else os.path.join(BASE_DIR, "universal", "models", "mscn", ds, "held_out_data.pkl")
        if os.path.exists(ho_path):
            import pickle
            from universal.adace.scripts.mscn.run_experiment import filter_test_overlap

            with open(ho_path, "rb") as fh:
                ho = pickle.load(fh)
            keep = filter_test_overlap(ho["tables"], ho["joins"], ho["predicates"], ds)
            cand_tables = [
                [str(x).strip().split()[0].lower() for x in tbls if str(x).strip()]
                for tbls, k in zip(ho["tables"], keep) if k
            ]
            if len(cand_tables) == len(pyt):
                ho_tables = cand_tables

    pool_tbl_sets = [set(sp.base_tables) for sp in pool.specs] if ho_tables is not None else None
    rev_specs: List = []
    rev_truth: List[float] = []
    rev_yb: List[float] = []
    j = len(pt) - 1
    for i in range(len(pyt) - 1, -1, -1):
        t_i = pyt[i]
        tol = max(1.0, abs(t_i)) * 1e-6
        want_tbls = ho_tables[i] if ho_tables is not None else None
        while j >= 0:
            if abs(pt[j] - t_i) <= tol:
                if base == "pg" and abs(pr_log[j] - pyb[i]) > 1e-2:
                    j -= 1
                    continue
                if want_tbls is not None and not all(t in pool_tbl_sets[j] for t in want_tbls):
                    j -= 1
                    continue
                rev_specs.append(pool.specs[j])
                rev_truth.append(float(pt[j]))
                rev_yb.append(float(pyb[i]))
                j -= 1
                break
            j -= 1

    specs = list(reversed(rev_specs))
    truth = list(reversed(rev_truth))
    yb = list(reversed(rev_yb))

    match_rate = len(specs) / max(len(pyt), 1)
    if match_rate < 0.99:
        raise RuntimeError(f"{base}/{ds}: finetune alignment match rate {match_rate:.4f} < 0.99")

    meta = {
        "pool_source": f"datas/datas/workloads/finetune/{ds}/workloads.sql",
        "cache_pool_rows": int(len(pyt)),
        "matched_rows": int(len(specs)),
        "match_rate": float(match_rate),
    }
    return specs, np.maximum(np.asarray(truth, dtype=np.float64), 1.0), np.asarray(yb, dtype=np.float64), meta


def _reconstruct_imdb_mscn_pool(cache, cat: Catalog) -> Tuple[List, np.ndarray, np.ndarray, dict]:
    """Decision 1A: reconstruct MSCN IMDB held-out pool identically to build_schema_features.py."""
    from universal.adace.scripts.mscn.run_experiment import filter_test_overlap

    ho_local = os.path.join(V9_BASELINES, "mscn", "models", "imdb", "held_out_data.pkl")
    ho_path = ho_local if os.path.exists(ho_local) else os.path.join(BASE_DIR, "universal", "models", "mscn", "imdb", "held_out_data.pkl")
    with open(ho_path, "rb") as fh:
        ho = pickle.load(fh)
    tables, joins, predicates, labels = ho["tables"], ho["joins"], ho["predicates"], ho["label"]
    keep = filter_test_overlap(tables, joins, predicates, "imdb")
    idx = [i for i, k in enumerate(keep) if k][:10_000]
    if len(idx) < 9000:
        raise RuntimeError(f"imdb/mscn expected >=9000 kept rows, got {len(idx)}")

    pyt = np.asarray(cache.pool_yt, dtype=np.float64)
    ho_truth = np.asarray([float(labels[i]) for i in idx], dtype=np.float64)
    if not np.allclose(ho_truth, pyt, atol=1e-6):
        raise RuntimeError("imdb/mscn held_out_data.pkl labels do not match expert_cache pool_yt")

    pyb = np.asarray(cache.pool_yb, dtype=np.float64)
    specs: List = []
    truth: List[float] = []
    yb: List[float] = []
    for k, row_i in enumerate(idx):
        tbls = tables[row_i]
        jns = [j for j in joins[row_i] if j]
        preds = predicates[row_i]
        conds = list(jns)
        if preds and not isinstance(preds[0], (list, tuple)):
            chunks = [preds[m:m + 3] for m in range(0, len(preds), 3)]
        else:
            chunks = preds
        for ch in chunks:
            if len(ch) != 3 or not ch[0]:
                continue
            conds.append(f"{ch[0]} {ch[1]} {ch[2]}")
        sql = "SELECT COUNT(*) FROM " + ", ".join(tbls) + (" WHERE " + " AND ".join(conds) if conds else "")
        sp = parse_sql(sql)
        if not sp.tables:
            continue
        if not all(cat.has(t, col) for t, cols in sp.columns_needed().items() for col in cols):
            continue
        specs.append(sp)
        truth.append(float(ho_truth[k]))
        yb.append(float(pyb[k]))

    parse_rate = len(specs) / len(idx)
    if parse_rate < 0.99:
        raise RuntimeError(f"imdb/mscn 1A parse+catalog rate {parse_rate:.4f} < 0.99")

    ho_rel = (
        "baselines/mscn/models/imdb/held_out_data.pkl"
        if os.path.exists(ho_local)
        else "universal/models/mscn/imdb/held_out_data.pkl"
    )
    meta = {
        "pool_source": f"{ho_rel} (MSCN held-out IMDB workload, not finetune split)",
        "cache_pool_rows": int(len(idx)),
        "matched_rows": int(len(specs)),
        "match_rate": float(parse_rate),
    }
    return specs, np.maximum(np.asarray(truth, dtype=np.float64), 1.0), np.asarray(yb, dtype=np.float64), meta


def _load_factorjoin_pool_and_cache(ds: str):
    """Load cached FactorJoin pool and test predictions aligned to the deduplicated pool."""
    import hashlib
    from types import SimpleNamespace
    from universal.adace.adacev9.data.workloads import dedup_against

    npz_path = os.path.join(V9_BASELINES, "factorjoin", "cache", f"factorjoin_{ds}_preds.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing FactorJoin prediction cache: {npz_path}")
    z = np.load(npz_path)

    pool_raw = load_workload(ds, "finetune")
    test = load_workload(ds, "test")
    pool, n_dropped = dedup_against(pool_raw, test.specs)
    if len(pool) > 50_000:
        idx = np.linspace(0, len(pool) - 1, 50_000).astype(np.int64)
        pool = pool.subset(idx)
    n_pool_dedup = int(len(pool))
    if "pool_keep_idx" in z.files:
        pool = pool.subset(np.asarray(z["pool_keep_idx"], dtype=np.int64))

    if len(pool) != len(z["pool_yb"]):
        raise RuntimeError(f"factorjoin/{ds}: pool len {len(pool)} != cached {len(z['pool_yb'])}")
    exp_hashes = np.array(
        [int.from_bytes(hashlib.blake2b(repr(canonical_sql_sig(sp)).encode("utf-8"), digest_size=8).digest(), "little", signed=False)
         for sp in pool.specs],
        dtype=np.uint64,
    )
    if not np.array_equal(exp_hashes, z["pool_sig_hashes"]):
        raise RuntimeError(f"factorjoin/{ds}: canonical signature order mismatch with cached predictions")

    cache_ns = SimpleNamespace(
        pool_yb=np.asarray(z["pool_yb"], dtype=np.float64),
        pool_yt=np.asarray(z["pool_yt"], dtype=np.float64),
        test_yb=np.asarray(z["test_yb"], dtype=np.float64),
        test_yt=np.asarray(z["test_yt"], dtype=np.float64),
        test_Y=np.zeros((len(z["test_yb"]), 1), dtype=np.float64),
    )
    meta = {
        "pool_source": f"datas/datas/workloads/finetune/{ds}/workloads.sql (FactorJoin official n_dim_dist=2, n_bins=200, schema-supported subset)",
        "cache_pool_rows": n_pool_dedup,
        "matched_rows": int(len(pool)),
        "match_rate": float(len(pool) / max(n_pool_dedup, 1)),
    }
    return list(pool.specs), np.maximum(np.asarray(pool.truth, dtype=np.float64), 1.0), np.asarray(z["pool_yb"], dtype=np.float64), meta, cache_ns


def _eval_plugin_test(
    ds: str, base: str, sysm: AdaCEv9, cache, test, n_boot: int = 2000
) -> dict:
    """Shared held-out evaluation helper for both ``run_one`` and ``reeval_one``."""
    truth_test = np.maximum(np.asarray(test.truth, dtype=np.float64), 1.0)
    test_yb = np.maximum(np.asarray(cache.test_yb, dtype=np.float64), 0.0)
    if len(test_yb) != len(truth_test):
        raise RuntimeError(f"{base}/{ds}: test cache len {len(test_yb)} != {len(truth_test)}")

    pg_test_max_diff: Optional[float] = None
    if base == "pg":
        ref_log = np.log(np.maximum(np.asarray(test.ref_est, dtype=np.float64), 1.0))
        pg_test_max_diff = float(np.max(np.abs(test_yb - ref_log)))

    test_base_est = np.exp(test_yb)
    test_base_sum = summarize(test_base_est, truth_test)
    pred = sysm.predict(test.specs, anchor_override=test_yb)
    pred_sum = summarize(pred.y, truth_test)

    # True 4-way uniform log-average over [a_X, L, T2, N] from the current model
    pack_test = featurize(test.specs, sysm.cat, sysm.anchor, anchor_log_override=test_yb)
    st_test = sysm.prepare(pack_test, need_memory=False)
    cand4 = st_test["cand"]
    eql_log = AdaCEv9._clamp(np.mean(cand4, axis=1), pack_test.lo, pack_test.hi)
    eql_est = np.exp(eql_log)
    eql_sum = summarize(eql_est, truth_test)

    eql3_log = AdaCEv9._clamp(np.mean(cand4[:, 1:4], axis=1), pack_test.lo, pack_test.hi)
    eql3_sum = summarize(np.exp(eql3_log), truth_test)

    if cache.test_Y.shape[1] >= 3:
        Y_legacy = np.maximum(np.asarray(cache.test_Y, dtype=np.float64), 1.0)
        eql_legacy_est = np.exp(np.mean(np.log(Y_legacy), axis=1))
    else:
        eql_legacy_est = test_base_est.copy()
    eql_legacy_sum = summarize(eql_legacy_est, truth_test)

    groups = np.array([zlib.crc32(s.template_key().encode()) & 0x7FFFFFFF for s in test.specs], dtype=np.int64)
    disp = DISPLAY[base]
    sig_vs_base_cvar = cluster_bootstrap_delta(
        pred.y, test_base_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs", base, disp), stat="cvar_log",
    )
    sig_vs_base_med = cluster_bootstrap_delta(
        pred.y, test_base_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-med", base, disp), stat="median",
    )
    sig_vs_eql_cvar = cluster_bootstrap_delta(
        pred.y, eql_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs", base, f"{disp}+EqualLog"), stat="cvar_log",
    )
    sig_vs_eql_med = cluster_bootstrap_delta(
        pred.y, eql_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-med", base, f"{disp}+EqualLog"), stat="median",
    )

    sig_vs_base_lmae = cluster_bootstrap_delta(
        pred.y, test_base_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-lmae", base, disp), stat="log_mae",
    )
    sig_vs_base_q95 = cluster_bootstrap_delta(
        pred.y, test_base_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-q95", base, disp), stat="q95",
    )
    sig_vs_base_q99 = cluster_bootstrap_delta(
        pred.y, test_base_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-q99", base, disp), stat="q99",
    )
    sig_vs_eql_lmae = cluster_bootstrap_delta(
        pred.y, eql_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-lmae", base, f"{disp}+EqualLog"), stat="log_mae",
    )
    sig_vs_eql_q95 = cluster_bootstrap_delta(
        pred.y, eql_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-q95", base, f"{disp}+EqualLog"), stat="q95",
    )
    sig_vs_eql_q99 = cluster_bootstrap_delta(
        pred.y, eql_est, truth_test, groups, n_boot=n_boot,
        seed=seed_of(ds, "plugin-vs-q99", base, f"{disp}+EqualLog"), stat="q99",
    )

    with open(os.path.join(RESULTS_ROOT, ds, "evaluate_report.json"), "r", encoding="utf-8") as fh:
        self_rep = json.load(fh)["AdaCE-v9"]

    return {
        "pg_test_max_diff": pg_test_max_diff,
        "test_base_cvar": float(test_base_sum["cvar_log"]),
        "quadrants": {str(k): float(v) for k, v in pred.quadrant_share().items()},
        "mean_weights": dict(zip(["anchor", "L", "T2", "N"], np.mean(pred.weights, axis=0).round(4).tolist())),
        "memory_coverage": float(np.mean(pred.coverage)),
        "base_X": test_base_sum,
        "base_EqualLog": eql_sum,
        "base_Equal3_experts": eql3_sum,
        "base_EqualLog_v8_legacy": eql_legacy_sum,
        "plugin": pred_sum,
        "self_ref": self_rep,
        "sig_vs_X": {
            "cvar": sig_vs_base_cvar,
            "median": sig_vs_base_med,
            "log_mae": sig_vs_base_lmae,
            "q95": sig_vs_base_q95,
            "q99": sig_vs_base_q99,
        },
        "sig_vs_EqualLog": {
            "cvar": sig_vs_eql_cvar,
            "median": sig_vs_eql_med,
            "log_mae": sig_vs_eql_lmae,
            "q95": sig_vs_eql_q95,
            "q99": sig_vs_eql_q99,
        },
    }


def run_one(ds: str, base: str, seed: int = 42, n_boot: int = 2000) -> dict:
    t0 = time.time()
    cat = Catalog.load(os.path.join(CATALOG_ROOT, ds))
    if base == "factorjoin":
        pool_specs, pool_truth, pool_yb, pool_meta, cache = _load_factorjoin_pool_and_cache(ds)
    else:
        cache = load_expert_cache(base, ds)
        if cache is None:
            raise FileNotFoundError(f"Missing expert cache for {base}/{ds}")

        if ds == "imdb" and base == "mscn":
            pool_specs, pool_truth, pool_yb, pool_meta = _reconstruct_imdb_mscn_pool(cache, cat)
        else:
            pool_specs, pool_truth, pool_yb, pool_meta = _align_finetune_pool(cache, ds, base)

    test = load_workload(ds, "test")
    forb = {canonical_sql_sig(s) for s in test.specs}
    keep_idx = [i for i, sp in enumerate(pool_specs) if canonical_sql_sig(sp) not in forb]
    n_pre_dedup = len(pool_specs)
    pool_specs = [pool_specs[i] for i in keep_idx]
    pool_truth = pool_truth[keep_idx]
    pool_yb = pool_yb[keep_idx]
    if any(canonical_sql_sig(sp) in forb for sp in pool_specs):
        raise RuntimeError(f"{base}/{ds}: canonical test overlap persisted after dedup")
    pool_meta = dict(pool_meta)
    pool_meta["matched_rows_pre_dedup"] = int(n_pre_dedup)
    pool_meta["n_dedup_dropped"] = int(n_pre_dedup - len(pool_specs))
    pool_meta["matched_rows"] = int(len(pool_specs))
    pool_meta["canonical_test_overlap"] = 0

    pool_yb = np.maximum(np.asarray(pool_yb, dtype=np.float64), 0.0)
    pool_base_sum = summarize(np.exp(pool_yb), pool_truth)
    cfg = V9Config(dataset=ds, seeds=(seed,), anchor_source="planner")
    cfg.gate.seed = int(seed)
    sysm = AdaCEv9(cfg, cat)
    fit_hist = sysm.fit(pool_specs, pool_truth, verbose=False, anchor_override=pool_yb)

    run_dir = os.path.join(PLUGIN_ROOT, f"{base}_{ds}")
    os.makedirs(run_dir, exist_ok=True)
    sysm.save(os.path.join(run_dir, "model"))
    cfg.dump(os.path.join(run_dir, "config.json"))

    ev = _eval_plugin_test(ds, base, sysm, cache, test, n_boot=n_boot)
    cvar_gap = float(pool_base_sum["cvar_log"] - ev["test_base_cvar"])
    is_mscn_heldout = base == "mscn"
    leakage_flag = False if is_mscn_heldout else (cvar_gap < -1.0)
    disp = DISPLAY[base]

    meta = {
        "dataset": ds,
        "base": base,
        "base_display": disp,
        "seed": int(seed),
        "seconds": round(time.time() - t0, 2),
        **pool_meta,
        "pg_test_max_diff": ev["pg_test_max_diff"],
        "pool_base_cvar": float(pool_base_sum["cvar_log"]),
        "test_base_cvar": ev["test_base_cvar"],
        "pool_minus_test_cvar": cvar_gap,
        "leakage_flag": bool(leakage_flag),
        "leakage_note": (
            "clean (held-out finetune split vs shifted test)"
            if is_mscn_heldout
            else ("possible in-sample base estimates" if leakage_flag else "clean")
        ),
        "quadrants": ev["quadrants"],
        "mean_weights": ev["mean_weights"],
        "memory_coverage": ev["memory_coverage"],
        "base_X": ev["base_X"],
        "base_EqualLog": ev["base_EqualLog"],
        "base_Equal3_experts": ev["base_Equal3_experts"],
        "base_EqualLog_v8_legacy": ev["base_EqualLog_v8_legacy"],
        "plugin": ev["plugin"],
        "self_ref": ev["self_ref"],
        "sig_vs_X": ev["sig_vs_X"],
        "sig_vs_EqualLog": ev["sig_vs_EqualLog"],
        "fit": fit_hist,
    }
    with open(os.path.join(run_dir, "plugin_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)

    sx, se = ev["sig_vs_X"]["cvar"], ev["sig_vs_EqualLog"]["cvar"]
    print(
        f"[{ds:8s} @ {disp:6s}] match={meta['match_rate']*100:.2f}% | "
        f"X={ev['base_X']['q_median']:.2f}/{ev['base_X']['cvar_log']:.3f} | "
        f"EqL={ev['base_EqualLog']['q_median']:.2f}/{ev['base_EqualLog']['cvar_log']:.3f} | "
        f"Ours={ev['plugin']['q_median']:.2f}/{ev['plugin']['cvar_log']:.3f} "
        f"(dX={sx['delta']:+.3f} p={sx['p_boot']:.3f}, "
        f"dEq={se['delta']:+.3f} p={se['p_boot']:.3f})",
        flush=True,
    )
    return meta


def reeval_one(ds: str, base: str, n_boot: int = 2000) -> dict:
    """Re-evaluate an existing saved plug-in checkpoint without retraining."""
    run_dir = os.path.join(PLUGIN_ROOT, f"{base}_{ds}")
    meta_path = os.path.join(run_dir, "plugin_meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    old_cvar = float(meta["plugin"]["cvar_log"])

    cfg = V9Config.load(os.path.join(run_dir, "config.json"))
    cat = Catalog.load(os.path.join(CATALOG_ROOT, ds))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    if base == "factorjoin":
        _, _, _, _, cache = _load_factorjoin_pool_and_cache(ds)
    else:
        cache = load_expert_cache(base, ds)
        if cache is None:
            raise FileNotFoundError(f"Missing expert cache for {base}/{ds}")
    test = load_workload(ds, "test")

    ev = _eval_plugin_test(ds, base, sysm, cache, test, n_boot=n_boot)
    new_cvar = float(ev["plugin"]["cvar_log"])
    if abs(new_cvar - old_cvar) >= 1e-5:
        raise RuntimeError(
            f"{base}/{ds}: reeval CVaR {new_cvar:.6f} != saved {old_cvar:.6f}"
        )

    cvar_gap = float(meta["pool_base_cvar"] - ev["test_base_cvar"])
    is_mscn_heldout = base == "mscn"
    leakage_flag = False if is_mscn_heldout else (cvar_gap < -1.0)
    meta["pg_test_max_diff"] = ev["pg_test_max_diff"]
    meta["test_base_cvar"] = ev["test_base_cvar"]
    meta["pool_minus_test_cvar"] = cvar_gap
    meta["leakage_flag"] = bool(leakage_flag)
    meta["leakage_note"] = (
        "clean (held-out finetune split vs shifted test)"
        if is_mscn_heldout
        else ("possible in-sample base estimates" if leakage_flag else "clean")
    )
    meta["quadrants"] = ev["quadrants"]
    meta["mean_weights"] = ev["mean_weights"]
    meta["memory_coverage"] = ev["memory_coverage"]
    meta["base_X"] = ev["base_X"]
    meta["base_EqualLog"] = ev["base_EqualLog"]
    meta["base_Equal3_experts"] = ev["base_Equal3_experts"]
    meta["base_EqualLog_v8_legacy"] = ev["base_EqualLog_v8_legacy"]
    meta["plugin"] = ev["plugin"]
    meta["self_ref"] = ev["self_ref"]
    meta["sig_vs_X"] = ev["sig_vs_X"]
    meta["sig_vs_EqualLog"] = ev["sig_vs_EqualLog"]
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)
    print(
        f"[reeval {ds:8s} @ {DISPLAY[base]:6s}] "
        f"p50={ev['plugin']['q_p50']:.2f} p90={ev['plugin']['q_p90']:.1f} "
        f"p95={ev['plugin']['q_p95']:.1f} p99={ev['plugin']['q_p99']:.1f} "
        f"cvar={new_cvar:.3f}",
        flush=True,
    )
    return meta


def aggregate_all() -> dict:
    rows: List[dict] = []
    for ds in DATASETS:
        for base in BASES:
            p = os.path.join(PLUGIN_ROOT, f"{base}_{ds}", "plugin_meta.json")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing {p}")
            with open(p, "r", encoding="utf-8") as fh:
                rows.append(json.load(fh))

    # Global Holm across 9 configs per family
    for key_fam in ("sig_vs_X", "sig_vs_EqualLog"):
        p_cvar = holm([r[key_fam]["cvar"]["p_boot"] for r in rows])
        p_med = holm([r[key_fam]["median"]["p_boot"] for r in rows])
        for r, hc, hm in zip(rows, p_cvar, p_med):
            r[key_fam]["cvar"]["p_holm"] = float(hc)
            r[key_fam]["median"]["p_holm"] = float(hm)
        for mkey in ("log_mae", "q95", "q99"):
            if all(mkey in r[key_fam] for r in rows):
                pm = holm([r[key_fam][mkey]["p_boot"] for r in rows])
                for r, hp in zip(rows, pm):
                    r[key_fam][mkey]["p_holm"] = float(hp)

    # Sanity check vs stats_planner evaluate_report.json
    sp_path = os.path.join(RESULTS_ROOT, "stats_planner", "evaluate_report.json")
    with open(sp_path, "r", encoding="utf-8") as fh:
        sp_cvar = float(json.load(fh)["AdaCE-v9"]["cvar_log"])
    sp_tr_path = os.path.join(RESULTS_ROOT, "stats_planner", "train_report.json")
    with open(sp_tr_path, "r", encoding="utf-8") as fh:
        sp_n_pool = int(json.load(fh).get("n_pool", 50000))
    pg_stats = next(r for r in rows if r["dataset"] == "stats" and r["base"] == "pg")

    wins_vs_x = sum(1 for r in rows if r["plugin"]["cvar_log"] < r["base_X"]["cvar_log"])
    wins_vs_eq = sum(1 for r in rows if r["plugin"]["cvar_log"] < r["base_EqualLog"]["cvar_log"])
    wins_vs_self = sum(1 for r in rows if r["plugin"]["cvar_log"] < r["self_ref"]["cvar_log"])
    wins_lmae_vs_x = sum(1 for r in rows if r["plugin"]["log_mae"] < r["base_X"]["log_mae"])
    wins_lmae_vs_eq = sum(1 for r in rows if r["plugin"]["log_mae"] < r["base_EqualLog"]["log_mae"])
    wins_q95_vs_x = sum(1 for r in rows if r["plugin"]["q_p95"] < r["base_X"]["q_p95"])
    wins_q95_vs_eq = sum(1 for r in rows if r["plugin"]["q_p95"] < r["base_EqualLog"]["q_p95"])
    wins_q99_vs_x = sum(1 for r in rows if r["plugin"]["q_p99"] < r["base_X"]["q_p99"])
    wins_q99_vs_eq = sum(1 for r in rows if r["plugin"]["q_p99"] < r["base_EqualLog"]["q_p99"])

    report = {
        "n_configs": len(rows),
        "wins_cvar_vs_X": f"{wins_vs_x}/{len(rows)}",
        "wins_cvar_vs_EqualLog": f"{wins_vs_eq}/{len(rows)}",
        "wins_cvar_vs_Self": f"{wins_vs_self}/{len(rows)}",
        "wins_log_mae_vs_X": f"{wins_lmae_vs_x}/{len(rows)}",
        "wins_log_mae_vs_EqualLog": f"{wins_lmae_vs_eq}/{len(rows)}",
        "wins_q95_vs_X": f"{wins_q95_vs_x}/{len(rows)}",
        "wins_q95_vs_EqualLog": f"{wins_q95_vs_eq}/{len(rows)}",
        "wins_q99_vs_X": f"{wins_q99_vs_x}/{len(rows)}",
        "wins_q99_vs_EqualLog": f"{wins_q99_vs_eq}/{len(rows)}",
        "sanity_pg_stats": {
            "plugin_cvar": float(pg_stats["plugin"]["cvar_log"]),
            "existing_stats_planner_cvar": sp_cvar,
            "diff": float(pg_stats["plugin"]["cvar_log"] - sp_cvar),
        },
        "rows": rows,
    }
    with open(os.path.join(PLUGIN_ROOT, "plugin_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)

    md = [
        f"# Plug-In Mounting Benchmark Summary ({len(rows)} Configurations: {len(BASES)} Full-Coverage Bases x {len(DATASETS)} Datasets)",
        "",
        f"- Wins on CVaR90: vs Base `X` = **{report['wins_cvar_vs_X']}**, vs `X+EqualLog` = **{report['wins_cvar_vs_EqualLog']}**, vs Self-Contained = **{report['wins_cvar_vs_Self']}**",
        f"- Sanity `PG@STATS`: plug-in CVaR = `{pg_stats['plugin']['cvar_log']:.3f}` vs existing `stats_planner` = `{sp_cvar:.3f}` (diff `{pg_stats['plugin']['cvar_log'] - sp_cvar:+.4f}`; pool {pg_stats['matched_rows']:,} matched vs {sp_n_pool:,} dedup pool)",
        "",
        "| Dataset | Base (X) | Match% | Leak? | X Med / CVaR | X+EqLog Med / CVaR | Plug-in Med / CVaR | dCVaR vs X (p_holm) | dCVaR vs EqL (p_holm) | Self Med / CVaR |",
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        bx, eq, pl, sf = r["base_X"], r["base_EqualLog"], r["plugin"], r["self_ref"]
        sx = r["sig_vs_X"]["cvar"]
        se = r["sig_vs_EqualLog"]["cvar"]
        leak = "YES" if r["leakage_flag"] else "No"
        md.append(
            f"| {r['dataset']} | {r['base_display']} | {r['match_rate']*100:.1f}% | {leak} | "
            f"{bx['q_median']:.2f} / {bx['cvar_log']:.3f} | "
            f"{eq['q_median']:.2f} / {eq['cvar_log']:.3f} | "
            f"{pl['q_median']:.2f} / {pl['cvar_log']:.3f} | "
            f"{sx['delta']:+.3f} ({sx['p_holm']:.3f}) | "
            f"{se['delta']:+.3f} ({se['p_holm']:.3f}) | "
            f"{sf['q_median']:.2f} / {sf['cvar_log']:.3f} |"
        )
    with open(os.path.join(PLUGIN_ROOT, "PLUGIN_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default=None)
    ap.add_argument("--bases", nargs="+", choices=BASES, default=list(BASES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--reeval", action="store_true",
                    help="Re-evaluate saved plug-in checkpoints without retraining")
    args = ap.parse_args()

    if args.aggregate:
        aggregate_all()
        return

    target_ds = [args.dataset] if args.dataset else list(DATASETS)
    if args.reeval:
        for ds in target_ds:
            for base in args.bases:
                reeval_one(ds, base, n_boot=args.n_boot)
        if args.dataset is None and len(args.bases) == len(BASES):
            aggregate_all()
        return

    for ds in target_ds:
        for base in args.bases:
            run_one(ds, base, seed=args.seed, n_boot=args.n_boot)
    if args.dataset is None and len(args.bases) == len(BASES):
        aggregate_all()


if __name__ == "__main__":
    main()

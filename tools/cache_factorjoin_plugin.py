"""Precompute and cache FactorJoin (SIGMOD 2023) predictions for plug-in mounting.

Evaluates the consolidated official-spec FactorJoin models (n_dim_dist=2, n_bins=200)
across the canonically deduplicated ``finetune`` pools (up to 50,000 queries per
dataset, matching HedgeCE and PG/PRICE parity: 49,908 / 49,974 / 49,606) and the
held-out ``test`` splits for STATS, IMDB, and ERGAST-F1.

Writes ``baselines/factorjoin/cache/factorjoin_<ds>_preds.npz``.

Usage::

    python -m universal.adace.adacev9.tools.cache_factorjoin_plugin
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

V9_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_DIR = os.path.abspath(os.path.join(V9_DIR, "..", "..", ".."))
FJ_DIR = os.path.join(V9_DIR, "baselines", "factorjoin")
FJ_CODE = os.path.join(FJ_DIR, "code")
CACHE_DIR = os.path.join(FJ_DIR, "cache")

for _p in (BASE_DIR, FJ_CODE, FJ_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from universal.adace.adacev9.data.workloads import canonical_sql_sig, dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import summarize

_WORKER_BE = None
_WORKER_PREP = None
_WORKER_STRICT = True


def _worker_init(ds: str, strict: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = "42"
    for p in (BASE_DIR, FJ_CODE, FJ_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    from eval_full_suite import PREPROCESSORS, load_fj_model

    global _WORKER_BE, _WORKER_PREP, _WORKER_STRICT
    _WORKER_BE, _ = load_fj_model(ds)
    _WORKER_PREP = PREPROCESSORS[ds]
    _WORKER_STRICT = bool(strict)


def _worker_eval_chunk(raw_sqls: Sequence[str]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    if _WORKER_STRICT:
        for raw in raw_sqls:
            q = _WORKER_PREP(raw)
            res = _WORKER_BE.parse_query_simple(q)
            if res[0] is None:
                raise RuntimeError(f"FactorJoin parse failure on strict query: {raw[:120]}")
            val = _WORKER_BE.get_cardinality_bound_one(q)
            if val is None or not math.isfinite(float(val)):
                raise RuntimeError(f"Invalid FactorJoin prediction {val!r} on {raw[:120]}")
            out.append((raw, max(float(val), 1.0)))
        return out

    from Join_scheme.join_graph import get_join_hyper_graph

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for raw in raw_sqls:
            try:
                q = _WORKER_PREP(raw)
                res = _WORKER_BE.parse_query_simple(q)
                if res[0] is None:
                    out.append((raw, math.nan))
                    continue
                if len(res[0]) > 1 and len(res[3]) > 0:
                    get_join_hyper_graph(res[3], _WORKER_BE.equivalent_keys)
                val = _WORKER_BE.get_cardinality_bound_one(q)
                if val is None or not math.isfinite(float(val)):
                    out.append((raw, math.nan))
                else:
                    out.append((raw, max(float(val), 1.0)))
            except (AssertionError, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
                out.append((raw, math.nan))
    return out


def _sig_hash(sp) -> int:
    h = hashlib.blake2b(repr(canonical_sql_sig(sp)).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=False)


def _eval_unique_parallel(
    ds: str,
    unique_sqls: List[str],
    n_workers: int,
    strict: bool = True,
    chunk_size: int = 400,
) -> Dict[str, float]:
    if not unique_sqls:
        return {}
    if n_workers <= 1 or len(unique_sqls) < 500:
        _worker_init(ds, strict=strict)
        return dict(_worker_eval_chunk(unique_sqls))

    chunks = [unique_sqls[i : i + chunk_size] for i in range(0, len(unique_sqls), chunk_size)]
    res_map: Dict[str, float] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_worker_init, initargs=(ds, strict)) as pool:
        for chunk_res in pool.imap_unordered(_worker_eval_chunk, chunks):
            for raw, est in chunk_res:
                res_map[raw] = est
    return res_map


def cache_one(ds: str, pool_limit: int = 50_000, n_workers: int = 6) -> dict:
    t0 = time.time()
    pool_raw = load_workload(ds, "finetune")
    test = load_workload(ds, "test")
    pool, n_dropped = dedup_against(pool_raw, test.specs)
    if pool_limit and len(pool) > pool_limit:
        idx = np.linspace(0, len(pool) - 1, pool_limit).astype(np.int64)
        pool = pool.subset(idx)
    _, rem_ov = dedup_against(pool, test.specs)
    if rem_ov != 0:
        raise RuntimeError(f"{ds}: canonical overlap remained after dedup ({rem_ov})")

    pool_sqls = [sp.sql for sp in pool.specs]
    test_sqls = [sp.sql for sp in test.specs]
    uniq_test = sorted(set(test_sqls))
    uniq_pool_only = sorted(set(pool_sqls) - set(uniq_test))
    print(
        f"[fj-cache:{ds}] pool={len(pool)} (-{n_dropped} dedup) test={len(test)} "
        f"uniq_test={len(uniq_test)} uniq_pool_only={len(uniq_pool_only)} workers={n_workers}",
        flush=True,
    )

    test_map = _eval_unique_parallel(ds, uniq_test, n_workers=n_workers, strict=True)
    pool_map = _eval_unique_parallel(ds, uniq_pool_only, n_workers=n_workers, strict=False)
    pred_map = {**pool_map, **test_map}

    test_preds = np.array([pred_map[s] for s in test_sqls], dtype=np.float64)
    test_yb = np.log(np.maximum(test_preds, 1.0))
    test_yt = np.maximum(np.asarray(test.truth, dtype=np.float64), 1.0)

    # Verify exact test parity against factorjoin_full_eval_20261208.json
    ref_path = os.path.join(FJ_DIR, "results", "factorjoin_full_eval_20261208.json")
    if os.path.exists(ref_path):
        ref_st = json.load(open(ref_path, "r", encoding="utf-8"))["static"][ds]
        got_st = summarize(test_preds, test_yt)
        if abs(got_st["q_gmean"] - ref_st["q_gmean"]) > 1e-6 or abs(got_st["q_p95"] - ref_st["q_p95"]) > 1e-6:
            raise RuntimeError(
                f"{ds}: test parity mismatch vs factorjoin_full_eval_20261208.json: "
                f"GM {got_st['q_gmean']:.6f} vs {ref_st['q_gmean']:.6f}"
            )

    pool_keep_idx = np.array(
        [i for i, s in enumerate(pool_sqls) if math.isfinite(pred_map.get(s, math.nan))],
        dtype=np.int64,
    )
    if len(pool_keep_idx) < 3000:
        raise RuntimeError(
            f"{ds}: only {len(pool_keep_idx)} / {len(pool)} pool queries supported by FactorJoin (< 3000)"
        )
    pool_kept = pool.subset(pool_keep_idx)
    pool_preds = np.array([pred_map[sp.sql] for sp in pool_kept.specs], dtype=np.float64)
    pool_yb = np.log(np.maximum(pool_preds, 1.0))
    pool_yt = np.maximum(np.asarray(pool_kept.truth, dtype=np.float64), 1.0)
    sig_hashes = np.array([_sig_hash(sp) for sp in pool_kept.specs], dtype=np.uint64)

    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(CACHE_DIR, f"factorjoin_{ds}_preds.npz")
    np.savez_compressed(
        out_path,
        pool_keep_idx=pool_keep_idx,
        pool_yb=pool_yb,
        pool_yt=pool_yt,
        test_yb=test_yb,
        test_yt=test_yt,
        pool_sig_hashes=sig_hashes,
        n_pool_raw=np.int64(len(pool_raw)),
        n_dedup_dropped=np.int64(n_dropped),
        n_pool_dedup=np.int64(len(pool)),
        n_pool_supported=np.int64(len(pool_kept)),
    )
    pool_sum = summarize(pool_preds, pool_yt)
    test_sum = summarize(test_preds, test_yt)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[fj-cache:{ds}] DONE in {elapsed}s -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | "
        f"kept={len(pool_kept)}/{len(pool)} ({100.0*len(pool_kept)/len(pool):.1f}%) | "
        f"pool GM={pool_sum['q_gmean']:.3f} test GM={test_sum['q_gmean']:.3f}",
        flush=True,
    )
    return {
        "dataset": ds,
        "pool_dedup": len(pool),
        "pool_supported": len(pool_kept),
        "test": len(test),
        "seconds": elapsed,
        "test_gmean": test_sum["q_gmean"],
    }


def main() -> None:
    os.environ["PYTHONHASHSEED"] = "42"
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="stats,imdb,ergastf1")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        cache_one(ds, n_workers=args.workers)


if __name__ == "__main__":
    main()

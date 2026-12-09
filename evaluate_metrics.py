"""Metrics: Q-error summaries, template-cluster bootstrap, Holm correction.

Reported quantities (the paper's Table 1/2 & Supplementary):

``q_median`` / ``q_p50``   median (50th percentile) Q-error;
``q_p75`` / ``q_p90`` / ``q_p95`` / ``q_p99`` / ``q_max``  full Q-error quantile ladder;
``q_mean``     mean Q-error, dominated by the tail;
``cvar_log``   mean log Q-error over the worst 10 % of queries (CVaR);
``log_mae``    mean absolute log Q-error;
``acc5``/``acc20``/``acc50``  fraction of queries with Q-error <= 1.05, 1.2, 1.5.

Significance: a **template-cluster bootstrap** — queries sharing a template are
resampled together, because predicates of one template are not independent
draws and a naive per-query bootstrap under-states the interval.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def qerror(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    e = np.maximum(np.asarray(est, dtype=np.float64), 1.0)
    t = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
    return np.maximum(e / t, t / e)


def cvar_log(q: np.ndarray, frac: float = 0.1) -> float:
    """Mean log Q-error of the worst ``frac`` share."""
    q = np.asarray(q, dtype=np.float64)
    if q.size == 0:
        return float("nan")
    k = max(int(math.ceil(frac * q.size)), 1)
    worst = np.sort(q)[-k:]
    return float(np.mean(np.log(worst)))


def summarize(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    q = qerror(est, truth)
    log_mae = float(np.mean(np.log(q)))
    return {
        "n": int(q.size),
        "q_median": float(np.median(q)),
        "q_p50": float(np.percentile(q, 50)),
        "q_p75": float(np.percentile(q, 75)),
        "q_mean": float(np.mean(q)),
        "q_gmean": float(math.exp(log_mae)),
        "q_p90": float(np.percentile(q, 90)),
        "q_p95": float(np.percentile(q, 95)),
        "q_p99": float(np.percentile(q, 99)),
        "q_max": float(np.max(q)),
        "cvar_log": cvar_log(q),
        "log_mae": log_mae,
        "acc5": float(np.mean(q <= 1.05)),
        "acc20": float(np.mean(q <= 1.2)),
        "acc50": float(np.mean(q <= 1.5)),
    }


def _stat_val(q: np.ndarray, stat: str) -> float:
    if stat == "cvar_log":
        return cvar_log(q)
    if stat == "log_mae":
        return float(np.mean(np.log(q)))
    if stat == "q_gmean":
        return float(math.exp(float(np.mean(np.log(q)))))
    if stat == "median":
        return float(np.median(q))
    if stat == "q90":
        return float(np.percentile(q, 90))
    if stat == "q95":
        return float(np.percentile(q, 95))
    if stat == "q99":
        return float(np.percentile(q, 99))
    if stat == "mean":
        return float(np.mean(q))
    raise ValueError(f"Unsupported bootstrap stat: {stat}")


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------
def _cluster_index(groups: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=len(uniq))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, starts


def cluster_bootstrap_delta(est_a: np.ndarray, est_b: np.ndarray, truth: np.ndarray,
                            groups: np.ndarray, n_boot: int = 2000, seed: int = 42,
                            stat: str = "log_mae") -> Dict[str, float]:
    """Paired template-cluster bootstrap of ``stat(A) - stat(B)``.

    Negative delta means A is better (lower Q-error / log Q-error).
    """
    est_a = np.asarray(est_a, dtype=np.float64)
    est_b = np.asarray(est_b, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = len(uniq)
    members = [np.flatnonzero(inv == g) for g in range(n_groups)]

    def _stat(idx: np.ndarray) -> float:
        qa = qerror(est_a[idx], truth[idx])
        qb = qerror(est_b[idx], truth[idx])
        return _stat_val(qa, stat) - _stat_val(qb, stat)

    full = np.arange(len(truth))
    delta = _stat(full)
    rng = np.random.RandomState(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, n_groups, n_groups)
        idx = np.concatenate([members[g] for g in pick]) if n_groups > 1 else full
        deltas[b] = _stat(idx)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    return {"delta": float(delta), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_boot": float(min(1.0, 2.0 * min(p_pos, p_neg))), "n_templates": int(n_groups)}


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def seed_of(*parts: str) -> int:
    return int(zlib.crc32("|".join(parts).encode()) & 0x7FFFFFFF)


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
def time_callable(fn, args_list: Sequence, warmup: int = 20, reps: int = 3) -> Dict[str, float]:
    import time

    for a in args_list[:warmup]:
        fn(a)
    per_rep = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for a in args_list:
            fn(a)
        per_rep.append((time.perf_counter() - t0) / max(len(args_list), 1) * 1e3)
    return {"n": float(len(args_list)), "median_ms": float(np.median(per_rep)),
            "min_ms": float(np.min(per_rep)), "max_ms": float(np.max(per_rep))}

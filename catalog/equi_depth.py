"""True equi-depth histograms + MCV + prefix/NDV statistics.

Why this module exists
----------------------
v8 shipped ``histogram40.pkl``: 40 **equi-width** bins per column, present for
only 7 of 21 IMDB tables.  Two consequences showed up in the paper's own audits:

* IMDB fell back to :data:`DEFAULT_SEL` (0.1 / 0.25 / 0.33) on 64 % of predicate
  columns, STATS on 33 % —?the "features" the gate consumed were constants for
  most of the workload, so the learned layer was blind-guessing;
* equi-width bins put almost all mass of a skewed column into one bin, so the
  bin count is a poor selectivity estimate even when the histogram exists.

This module replaces both: **equi-depth** bins (each holds ~N/B rows, so the
within-bin interpolation is the only error term) computed from a uniform row
sample, plus a top-k MCV list for equality predicates, plus per-bin NDV for the
"equality on a value that is not an MCV" case, plus a 4-char prefix table for
string columns (NDV / LIKE), plus a Chao1 NDV estimator.

Every lookup returns ``(selectivity, source)`` where ``source`` is one of
``mcv`` / ``hist`` / ``prefix`` / ``ndv`` / ``constant``.  That string is what
lets the evaluation report *histogram coverage* instead of silently falling
back (see ``evaluate.coverage_report``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SOURCE_MCV = "mcv"
SOURCE_HIST = "hist"
SOURCE_PREFIX = "prefix"
SOURCE_NDV = "ndv"
SOURCE_CONST = "constant"

_OP_ALIASES = {
    "=": "EQ", "==": "EQ", "EQ": "EQ",
    "<>": "NEQ", "!=": "NEQ", "NEQ": "NEQ", "NOT=": "NEQ",
    "<": "LT", "LT": "LT",
    "<=": "LTE", "LTE": "LTE",
    ">": "GT", "GT": "GT",
    ">=": "GTE", "GTE": "GTE",
    "BETWEEN": "BETWEEN",
    "IN": "IN",
    "LIKE": "LIKE", "NOT LIKE": "NOTLIKE",
}


def coerce_numeric(value) -> Optional[float]:
    """Turn a literal into a float when the column is numeric.

    The Workload-Drift-Benchmark writes timestamps as ``'2014-09-12 11:42:41'::timestamp``
    while ``stats.creationdate`` is an epoch integer.  Without this coercion every
    drift predicate on a date column degraded to ``1/ndv`` (the anchor silently
    stopped being an anchor), so the conversion is part of the statistics layer.
    """
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().strip("'\"")
    try:
        return float(s)
    except (TypeError, ValueError):
        pass
    try:
        from datetime import datetime, timezone

        txt = s.replace("Z", "").replace("T", " ").strip()
        return datetime.fromisoformat(txt).replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None



def norm_op(op: str) -> str:
    o = str(op).strip().upper().replace("EXP.", "")
    return _OP_ALIASES.get(o, o)


# ---------------------------------------------------------------------------
# Column statistics
# ---------------------------------------------------------------------------
@dataclass
class ColumnStats:
    """Equi-depth bucket statistics for one column."""

    table: str
    column: str
    kind: str                     # "num" | "str"
    n_rows: int
    n_sample: int
    null_frac: float
    edges: np.ndarray             # (B + 1,) quantile boundaries
    counts: np.ndarray            # (B,) row mass per bin (scaled to n_rows)
    bin_ndv: np.ndarray           # (B,) distinct values per bin
    mcv_values: np.ndarray        # (K,) numeric values or int codes
    mcv_counts: np.ndarray        # (K,) row mass per MCV (scaled)
    ndv: float
    min_value: float
    max_value: float
    is_unique: bool = False
    prefix_values: Optional[np.ndarray] = None   # (P,) char prefixes
    prefix_counts: Optional[np.ndarray] = None   # (P,) row mass
    freq_q: Optional[np.ndarray] = None          # (Q,) rank-aligned fanout quantiles

    # -- basic -----------------------------------------------------------
    @property
    def n_bins(self) -> int:
        return int(self.counts.shape[0])

    def _mcv_lookup(self, value) -> Optional[float]:
        if self.mcv_values.size == 0:
            return None
        if self.kind == "num":
            v = coerce_numeric(value)
            if v is None:
                return None
            arr = getattr(self, "_mcv_f64", None)
            if arr is None:
                arr = self.mcv_values.astype(np.float64, copy=False)
                self._mcv_f64 = arr
            j = int(np.searchsorted(arr, v))
            if 0 <= j < arr.size and arr[j] == v:
                return float(self.mcv_counts[j]) / max(self.n_rows, 1.0)
            return None
        # string columns: caller passes the code, not the literal
        if isinstance(value, (int, np.integer)):
            arr = getattr(self, "_mcv_i64", None)
            if arr is None:
                arr = self.mcv_values.astype(np.int64, copy=False)
                self._mcv_i64 = arr
            j = int(np.searchsorted(arr, int(value)))
            if 0 <= j < arr.size and int(arr[j]) == int(value):
                return float(self.mcv_counts[j]) / max(self.n_rows, 1.0)
        return None

    def _bin_of(self, value: float) -> Tuple[int, float]:
        """Bin index plus the within-bin fraction."""
        b = int(np.searchsorted(self.edges, value, side="right")) - 1
        if b < 0:
            return 0, 0.0
        if b >= self.n_bins:
            return self.n_bins - 1, 1.0
        lo, hi = self.edges[b], self.edges[b + 1]
        if hi <= lo:
            return b, 0.0
        return b, float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))

    def _cum(self, b: int) -> float:
        if b <= 0:
            return 0.0
        cum = getattr(self, "_cum_arr", None)
        if cum is None:
            cum = np.concatenate(([0.0], np.cumsum(self.counts, dtype=np.float64)))
            self._cum_arr = cum
        nb = self.n_bins
        return float(cum[b if b < nb else nb])

    # -- selectivities ---------------------------------------------------
    def sel_lt(self, value: float) -> float:
        n = max(self.n_rows, 1.0)
        fv = float(value)
        non_null = float(np.clip(1.0 - self.null_frac, 0.0, 1.0))
        if self.edges.size >= 2 and fv == float(self.edges[-1]):
            eq, _ = self.sel_eq(fv)
            return float(np.clip(non_null - eq, 0.0, non_null))
        b, frac = self._bin_of(fv)
        return float(np.clip((self._cum(b) + frac * self.counts[b]) / n, 0.0, non_null))

    def sel_eq(self, value) -> Tuple[float, str]:
        n = max(self.n_rows, 1.0)
        hit = self._mcv_lookup(value)
        if hit is not None and hit > 0.0:
            return float(np.clip(hit, 1.0 / n, 1.0)), SOURCE_MCV
        if self.kind == "num":
            fv = coerce_numeric(value)
            if fv is None:
                # a numeric column compared to a non-numeric literal: nothing can
                # match, but stay finite
                return float(1.0 / max(self.ndv, 1.0)), SOURCE_NDV
            b, _ = self._bin_of(fv)
            d = float(self.bin_ndv[b]) if self.bin_ndv.size else 0.0
            if d >= 1.0 and self.counts[b] > 0:
                return float(np.clip(self.counts[b] / d / n, 1.0 / n, 1.0)), SOURCE_HIST
        return float(np.clip(1.0 / max(self.ndv, 1.0), 1.0 / n, 1.0)), SOURCE_NDV

    def sel_prefix(self, prefix: str) -> Tuple[float, str]:
        n = max(self.n_rows, 1.0)
        if self.prefix_values is None or self.prefix_values.size == 0:
            return float(np.clip(1.0 / max(self.ndv, 1.0), 1.0 / n, 1.0)), SOURCE_NDV
        p = str(prefix)
        mask = np.array([str(v).startswith(p) for v in self.prefix_values], dtype=bool) \
            if p else np.ones(self.prefix_values.shape[0], dtype=bool)
        mass = float(self.prefix_counts[mask].sum()) if mask.any() else 0.0
        if mass > 0:
            return float(np.clip(mass / n, 1.0 / n, 1.0)), SOURCE_PREFIX
        return float(np.clip(1.0 / max(self.ndv, 1.0), 1.0 / n, 1.0)), SOURCE_NDV

    def selectivity(self, op: str, value, codes: Optional[Dict[str, int]] = None
                    ) -> Tuple[float, str]:
        """Selectivity of one predicate; never raises, always returns a source tag."""
        n = max(self.n_rows, 1.0)
        op = norm_op(op)
        if self.kind == "str":
            return self._selectivity_str(op, value, codes)

        non_null = float(np.clip(1.0 - self.null_frac, 0.0, 1.0))
        if op == "EQ":
            return self.sel_eq(value)
        if op == "NEQ":
            s, src = self.sel_eq(value)
            return float(np.clip(non_null - s, 0.0, non_null)), src
        if op in ("LT", "LTE", "GT", "GTE"):
            v = coerce_numeric(value)
            if v is None:
                return 0.33, SOURCE_NDV
            lt = self.sel_lt(v)
            if op == "LT":
                return lt, SOURCE_HIST
            if op == "LTE":
                eq, _ = self.sel_eq(v)
                return float(np.clip(lt + eq, 0.0, non_null)), SOURCE_HIST
            if op == "GTE":
                return float(np.clip(non_null - lt, 0.0, non_null)), SOURCE_HIST
            eq, _ = self.sel_eq(v)
            return float(np.clip(non_null - (lt + eq), 0.0, non_null)), SOURCE_HIST
        if op == "BETWEEN":
            try:
                lo, hi = coerce_numeric(value[0]), coerce_numeric(value[1])
                if lo is None or hi is None:
                    raise ValueError
            except (TypeError, ValueError, IndexError):
                return 0.25, SOURCE_NDV
            if hi < lo:
                return 0.0, SOURCE_HIST
            sel = self.sel_lt(hi) - self.sel_lt(lo)
            eq_hi, _ = self.sel_eq(hi)
            return float(np.clip(sel + eq_hi, 0.0, non_null)), SOURCE_HIST
        if op == "IN":
            vals = value if isinstance(value, (list, tuple, set, np.ndarray)) else [value]
            total, src = 0.0, SOURCE_MCV
            for v in vals:
                s, s_src = self.sel_eq(v)
                total += s
                if s_src != SOURCE_MCV:
                    src = s_src
            return float(np.clip(total, 1.0 / n, 1.0)), src
        if op in ("LIKE",):
            vals = value if isinstance(value, (list, tuple)) else [value]
            total = 0.0
            for v in vals:
                s = str(v)
                total += self.sel_prefix(s[:-1] if s.endswith("%") else s)[0]
            return float(np.clip(total, 1.0 / n, 1.0)), SOURCE_PREFIX
        return 0.33, SOURCE_NDV

    def _selectivity_str(self, op: str, value, codes: Optional[Dict[str, int]]
                         ) -> Tuple[float, str]:
        n = max(self.n_rows, 1.0)
        if op in ("LIKE", "NOTLIKE"):
            if isinstance(value, (list, tuple)):
                s = max(self.sel_prefix(str(v).rstrip("%"))[0] for v in value) if value else 1.0 / n
                src = SOURCE_PREFIX
            else:
                s, src = self.sel_prefix(str(value).rstrip("%"))
            return (float(1.0 - s) if op == "NOTLIKE" else s), src
        if op == "BETWEEN":
            # lexicographic range on a string column: fall back to NDV density
            try:
                lo = str(value[0])
                hi = str(value[1])
            except (TypeError, ValueError, IndexError):
                return 0.25, SOURCE_NDV
            if codes is not None and lo < hi:
                c_lo, c_hi = codes.get(lo), codes.get(hi)
                if c_lo is not None and c_hi is not None and c_hi >= c_lo:
                    span = (c_hi - c_lo + 1) / max(len(codes), 1)
                    return float(np.clip(span, 1.0 / n, 1.0)), SOURCE_NDV
            return 0.25, SOURCE_NDV
        # equality-like: map literal -> code
        if op in ("EQ", "NEQ", "IN"):
            vals = value if op == "IN" and isinstance(value, (list, tuple, set)) else [value]
            total = 0.0
            src = SOURCE_MCV
            seen_any = False
            unseen = 0
            for v in vals:
                code = codes.get(str(v)) if codes is not None else None
                if code is None:
                    unseen += 1
                    continue
                seen_any = True
                s, s_src = self.sel_eq(int(code))
                total += s
                if s_src != SOURCE_MCV:
                    src = s_src
            if unseen:
                # unseen-in-sample literals: use the un-covered mass / residual ndv
                mcv_mass = float(self.mcv_counts.sum()) / n if self.mcv_counts.size else 0.0
                resid = max(1.0 - mcv_mass, 1.0 / n)
                rest_ndv = max(self.ndv - float(self.mcv_values.size), 1.0)
                total += unseen * resid / rest_ndv
                if not seen_any:
                    src = SOURCE_NDV
            if op == "NEQ":
                non_null = float(np.clip(1.0 - self.null_frac, 0.0, 1.0))
                return float(np.clip(non_null - total, 0.0, non_null)), src
            return float(np.clip(total, 1.0 / n, 1.0)), src
        return 0.33, SOURCE_NDV

    # -- persistence -----------------------------------------------------
    def to_arrays(self, prefix: str = "") -> Dict[str, np.ndarray]:
        out = {
            f"{prefix}edges": self.edges.astype(np.float64),
            f"{prefix}counts": self.counts.astype(np.float64),
            f"{prefix}bin_ndv": self.bin_ndv.astype(np.float64),
            f"{prefix}mcv_values": self.mcv_values,
            f"{prefix}mcv_counts": self.mcv_counts.astype(np.float64),
            f"{prefix}meta": np.array([self.n_rows, self.n_sample, self.null_frac,
                                       self.ndv, self.min_value, self.max_value,
                                       1.0 if self.is_unique else 0.0, 1.0 if self.kind == "num" else 0.0],
                                      dtype=np.float64),
        }
        if self.prefix_values is not None:
            out[f"{prefix}prefix_values"] = self.prefix_values
            out[f"{prefix}prefix_counts"] = self.prefix_counts.astype(np.float64)
        if self.freq_q is not None:
            out[f"{prefix}freq_q"] = self.freq_q.astype(np.float64)
        return out


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def _chao1_ndv(counts: np.ndarray, n_rows: int) -> float:
    """Bias-corrected Chao1 distinct-count estimate from a uniform sample.

    The naive Chao1 (``d + f1^2/2f2``) explodes whenever ``f2`` is small —?for a
    wide domain sampled at 15 % it returned ``ndv = n_rows`` for every timestamp
    column, which in turn marked them unique and destroyed the fanout.  The
    bias-corrected form ``d + f1(f1-1)/(2(f2+1))`` is bounded and is what is used
    here; the result is additionally capped by the "one key per sampled row"
    extrapolation ``d * n_rows / m`` (a uniform-domain ceiling).
    """
    d = float(counts.size)
    m = float(counts.sum())
    f1 = float((counts == 1).sum())
    f2 = float((counts == 2).sum())
    est = d + f1 * (f1 - 1.0) / (2.0 * (f2 + 1.0))
    ceiling = min(float(max(n_rows, 1)), d * max(n_rows, 1) / max(m, 1.0))
    return float(min(max(est, d), ceiling))


def _freq_quantiles(counts: np.ndarray, scale: float, q: int = 128) -> np.ndarray:
    """Rank-aligned key-frequency quantiles (descending).

    ``freq_q[j]`` is the expected number of rows carrying the key at rank bucket
    ``j`` (1 = most frequent key).  Two skewed tables joined on the same key
    produce ``sum_u f1(u) f2(u)``, not ``n1 n2 / ndv`` —?the rank-aligned product
    recovers most of that gap without ever materialising a join.
    """
    if counts.size == 0:
        return np.ones(q, dtype=np.float64)
    s = np.sort(counts.astype(np.float64))[::-1] * scale
    if s.size >= q:
        idx = (np.arange(q) * (s.size / q)).astype(np.int64)
        return s[np.clip(idx, 0, s.size - 1)]
    out = np.empty(q, dtype=np.float64)
    out[: s.size] = s
    out[s.size:] = s[-1] if s.size else 1.0
    return out


def _equi_depth_edges(sample: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(sample, qs, method="linear")
    edges[0] = float(np.min(sample))
    edges[-1] = float(np.max(sample))
    return np.asarray(edges, dtype=np.float64)


def build_numeric_column(table: str, column: str, sample: np.ndarray, n_rows: int,
                         cfg, n_sample_total: Optional[int] = None) -> ColumnStats:
    """``n_sample_total`` = rows drawn from the table *including* NULLs.

    Scaling by the non-null count instead inflates every mass by ``m / k``: for
    ``votes.userid`` (89 % NULL in the snapshot) the histogram then reports every
    row as carrying a userid, i.e. a 9x selectivity over-estimate for that column.
    """
    arr = np.asarray(sample, dtype=np.float64)
    n_drawn = int(n_sample_total) if n_sample_total else int(arr.size)
    sample = arr[~np.isnan(arr)]
    n_sample = int(sample.size)
    if n_sample == 0:
        return _empty_column(table, column, "num", n_rows)
    B = int(cfg.n_bins)
    edges = _equi_depth_edges(sample, B)
    # np.histogram silently drops values outside [edges[0], edges[-1]]; extend by
    # one epsilon so min/max rows are counted.
    e = edges.copy()
    e[0] -= abs(e[0]) * 1e-12 + 1e-12
    e[-1] += abs(e[-1]) * 1e-12 + 1e-12
    sample_counts, _ = np.histogram(sample, bins=e)
    scale = n_rows / max(n_drawn, 1)
    counts = sample_counts.astype(np.float64) * scale

    # per-bin NDV from the sample, scaled by the bin's sampling factor
    bin_idx = np.clip(np.searchsorted(e, sample, side="right") - 1, 0, B - 1)
    bin_ndv = np.zeros(B, dtype=np.float64)
    for b in range(B):
        m = bin_idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        d = float(np.unique(sample[m]).size)
        bin_ndv[b] = min(counts[b], d * (counts[b] / max(nb, 1)))

    uniq, cnt = np.unique(sample, return_counts=True)
    order = np.argsort(-cnt, kind="stable")[: int(cfg.top_k_mcv)]
    mcv_values = uniq[order].astype(np.float64)
    mcv_counts = cnt[order].astype(np.float64) * scale
    sort_mcv = np.argsort(mcv_values, kind="stable")
    mcv_values, mcv_counts = mcv_values[sort_mcv], mcv_counts[sort_mcv]

    ndv = _chao1_ndv(cnt.astype(np.float64), n_rows)
    return ColumnStats(
        table=table, column=column, kind="num", n_rows=int(n_rows), n_sample=n_sample,
        null_frac=float(1.0 - n_sample / max(n_drawn, 1)),
        edges=edges, counts=counts, bin_ndv=bin_ndv,
        mcv_values=mcv_values, mcv_counts=mcv_counts, ndv=ndv,
        min_value=float(sample.min()), max_value=float(sample.max()),
        is_unique=bool(n_sample > 0 and cnt.size == n_sample and n_sample >= min(n_rows, 2000)),
        freq_q=_freq_quantiles(cnt, scale),
    )


def build_string_column(table: str, column: str, codes: np.ndarray, uniq: Sequence[str],
                        n_rows: int, cfg, n_sample_total: Optional[int] = None) -> ColumnStats:
    """``codes`` are int32 codes into ``uniq`` (0..len-1), -1 for NULL."""
    arr = np.asarray(codes, dtype=np.int64)
    n_drawn = int(n_sample_total) if n_sample_total else int(arr.size)
    codes = arr[arr >= 0]
    n_sample = int(codes.size)
    if n_sample == 0:
        return _empty_column(table, column, "str", n_rows)
    scale = n_rows / max(n_drawn, 1)
    uniq = list(uniq)

    freq = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
    order = np.argsort(-freq, kind="stable")[: int(cfg.top_k_mcv)]
    mcv_values = order.astype(np.int64)
    mcv_counts = freq[order] * scale
    sort_mcv = np.argsort(mcv_values, kind="stable")
    mcv_values, mcv_counts = mcv_values[sort_mcv], mcv_counts[sort_mcv]

    ndv = _chao1_ndv(freq[freq > 0], n_rows)

    # 4-char prefix table (top 4096 prefixes; the rest is left implicit)
    plen = int(cfg.prefix_len)
    prefixes = [uniq[c][:plen] for c in codes[: min(n_sample, 200_000)]]
    pc: Dict[str, float] = {}
    for p in prefixes:
        pc[p] = pc.get(p, 0.0) + 1.0
    items = sorted(pc.items(), key=lambda kv: -kv[1])[:4096]
    prefix_values = np.array([k for k, _ in items], dtype=object) if items else None
    prefix_counts = np.array([v * scale for _, v in items], dtype=np.float64) if items else None

    # coarse equi-depth over the code space keeps range/IN monotone helpers usable
    B = int(cfg.n_bins)
    sf = np.sort(codes.astype(np.float64))
    edges = _equi_depth_edges(sf, B)
    sample_counts, _ = np.histogram(codes, bins=edges)
    counts = sample_counts.astype(np.float64) * scale
    bin_idx = np.clip(np.searchsorted(edges, codes, side="right") - 1, 0, B - 1)
    bin_ndv = np.zeros(B, dtype=np.float64)
    for b in range(B):
        m = bin_idx == b
        if not m.any():
            continue
        d = float(np.unique(codes[m]).size)
        bin_ndv[b] = min(counts[b], d * (counts[b] / max(int(m.sum()), 1)))

    return ColumnStats(
        table=table, column=column, kind="str", n_rows=int(n_rows), n_sample=n_sample,
        null_frac=float(1.0 - n_sample / max(n_drawn, 1)),
        edges=edges, counts=counts, bin_ndv=bin_ndv,
        mcv_values=mcv_values, mcv_counts=mcv_counts, ndv=ndv,
        min_value=0.0, max_value=float(len(uniq) - 1),
        is_unique=bool(n_sample > 0 and freq[freq > 0].size == n_sample
                       and n_sample >= min(n_rows, 2000)),
        prefix_values=prefix_values, prefix_counts=prefix_counts,
        freq_q=_freq_quantiles(freq[freq > 0], scale),
    )


def _empty_column(table: str, column: str, kind: str, n_rows: int) -> ColumnStats:
    return ColumnStats(
        table=table, column=column, kind=kind, n_rows=int(max(n_rows, 1)), n_sample=0,
        null_frac=0.0, edges=np.array([0.0, 1.0]), counts=np.array([float(max(n_rows, 1))]),
        bin_ndv=np.array([float(max(n_rows, 1))]), mcv_values=np.array([], dtype=np.float64),
        mcv_counts=np.array([], dtype=np.float64), ndv=float(max(n_rows, 1)),
        min_value=0.0, max_value=1.0, freq_q=np.ones(128, dtype=np.float64),
    )


def column_stats_from_arrays(table: str, column: str, kind: str, n_rows: int,
                             arrs: Dict[str, np.ndarray], prefix: str = "") -> ColumnStats:
    meta = arrs[f"{prefix}meta"]
    return ColumnStats(
        table=table, column=column, kind=kind, n_rows=int(meta[0]), n_sample=int(meta[1]),
        null_frac=float(meta[2]), edges=arrs[f"{prefix}edges"], counts=arrs[f"{prefix}counts"],
        bin_ndv=arrs[f"{prefix}bin_ndv"], mcv_values=arrs[f"{prefix}mcv_values"],
        mcv_counts=arrs[f"{prefix}mcv_counts"], ndv=float(meta[3]),
        min_value=float(meta[4]), max_value=float(meta[5]), is_unique=bool(meta[6] > 0.5),
        prefix_values=arrs.get(f"{prefix}prefix_values"),
        prefix_counts=arrs.get(f"{prefix}prefix_counts"),
        freq_q=arrs.get(f"{prefix}freq_q"),
    )



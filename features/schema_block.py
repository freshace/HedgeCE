"""Schema-topology and anchor-statistics blocks (22 + 22 numbers per query).

Split out of :mod:`featurize` so the two halves can be ablated independently,
and so the topology half can be unit-tested without a catalog.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..catalog.store import Catalog
from ..query.spec import QuerySpec

_PK = {"id", "rowid"}
_RANGE_OPS = {"LT", "LTE", "GT", "GTE", "BETWEEN"}
_SET_OPS = {"IN", "LIKE", "NOTLIKE", "NEQ"}


def _is_pk(col: str) -> bool:
    return col.lower() in _PK


def _is_fk(col: str) -> bool:
    c = col.lower()
    return c.endswith("_id") or (c.endswith("id") and c not in _PK)


def _adjacency(spec: QuerySpec) -> Dict[str, set]:
    aliases = sorted({a.lower() for a, _ in spec.tables})
    adj: Dict[str, set] = {a: set() for a in aliases}
    for (la, _), (ra, _) in spec.joins:
        la, ra = la.lower(), ra.lower()
        if la in adj and ra in adj and la != ra:
            adj[la].add(ra)
            adj[ra].add(la)
    return adj


def _diameter(adj: Dict[str, set]) -> int:
    best = 0
    for src in adj:
        dist = {src: 0}
        queue = [src]
        while queue:
            nxt = []
            for u in queue:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            queue = nxt
        best = max(best, max(dist.values()) if dist else 0)
    return best


def _fk_edge(catalog: Catalog, la: str, lc: str, ra: str, rc: str) -> bool:
    if _is_pk(lc) and _is_fk(rc):
        return True
    if _is_pk(rc) and _is_fk(lc):
        return True
    return False


def schema_block(spec: QuerySpec, catalog: Catalog) -> np.ndarray:
    n_tab = len(spec.tables)
    n_join = len(spec.joins)
    n_filt = len(spec.predicates)
    adj = _adjacency(spec)
    degrees = [len(v) for v in adj.values()] or [0]
    max_deg = max(degrees)

    base = [t.lower() for _, t in spec.tables]
    n_self = n_tab - len(set(base))

    n_fk = sum(1 for (la, lc), (ra, rc) in spec.joins
               if _fk_edge(catalog, spec.table_of(la), lc, spec.table_of(ra), rc))

    ops = [p.op for p in spec.predicates]
    eq = sum(1 for o in ops if o == "EQ")
    rng = sum(1 for o in ops if o in _RANGE_OPS)
    other = max(len(ops) - eq - rng, 0)

    per_table: Dict[str, int] = {}
    for p in spec.predicates:
        per_table[p.table.lower()] = per_table.get(p.table.lower(), 0) + 1
    n_pk = sum(1 for p in spec.predicates if _is_pk(p.column))
    n_fk_f = sum(1 for p in spec.predicates if _is_fk(p.column))

    refs = [f"{p.table}.{p.column}".lower() for p in spec.predicates]
    for (la, lc), (ra, rc) in spec.joins:
        refs += [f"{spec.table_of(la)}.{lc}".lower(), f"{spec.table_of(ra)}.{rc}".lower()]
    reuse = 1.0 - (len(set(refs)) / len(refs)) if refs else 0.0

    return np.array([
        n_tab, n_join, n_filt,
        n_join / max(n_tab, 1),
        float(max(degrees)),
        1.0 if n_join == n_tab - 1 and n_tab > 0 else 0.0,
        1.0 if n_join >= n_tab > 0 else 0.0,
        float(sum(1 for d in degrees if d == 1)),
        float(_diameter(adj)),
        float(n_self),
        float(n_fk),
        n_fk / max(n_join, 1),
        float(max(n_tab - 1 - n_join, 0)),
        eq / max(n_filt, 1),
        rng / max(n_filt, 1),
        other / max(n_filt, 1),
        len(per_table) / max(n_tab, 1),
        float(max(per_table.values()) if per_table else 0),
        float(n_pk),
        float(n_fk_f),
        1.0 if adj and any(spec.table_of(a) in per_table for a, nbrs in adj.items() if len(nbrs) == max_deg) else 0.0,
        float(reuse),
    ], dtype=np.float64)


def _entropy_from_freq_q(freq_q: np.ndarray) -> float:
    if freq_q is None or freq_q.size == 0:
        return 0.0
    p = np.asarray(freq_q, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / max(math.log(max(p.size, 2)), 1e-9))


def stat_block(spec: QuerySpec, catalog: Catalog, res,
               out: Optional[np.ndarray] = None) -> np.ndarray:
    """22 statistics/anchor numbers; pure Python scalar reductions avoid NumPy allocs."""
    sum_log_size = 0.0
    max_log_size = 0.0
    n_tab = len(spec.tables)
    tsizes = getattr(res, "table_sizes", None)
    if n_tab > 0:
        first = True
        for _, t in spec.tables:
            tl = t.lower()
            r = tsizes.get(tl, catalog.rows(tl)) if tsizes is not None else catalog.rows(tl)
            lr = math.log(r if r > 1.0 else 1.0)
            sum_log_size += lr
            if first or lr > max_log_size:
                max_log_size = lr
                first = False
        mean_log_size = sum_log_size / n_tab
        indep_log = sum_log_size
    else:
        mean_log_size = 0.0
        max_log_size = 0.0
        sum_log_size = 0.0
        indep_log = 0.0

    sel_sum = 0.0
    sel_sq_sum = 0.0
    sel_min = 1.0
    sel_max = 0.0
    ndv_ratio_sum = 0.0
    log_non_null_sum = 0.0
    hist_sel = 1.0
    n_preds = 0
    per_table: Dict[str, int] = {}
    for p in spec.predicates:
        pt = p.table.lower()
        pc = p.column.lower()
        cs = catalog.col(pt, pc)
        if cs is None:
            s = 0.33
            ndv_val = 1.0
        else:
            if cs.kind == "str":
                s, _ = cs.selectivity(p.op, p.value, catalog.code_map(pt, pc))
            elif cs.kind == "num":
                s, _ = cs.selectivity(p.op, p.value)
            else:
                s = 0.33
            ndv_val = float(cs.ndv) if cs.ndv > 1.0 else 1.0
            nn = 1.0 - float(cs.null_frac)
            log_non_null_sum += math.log(nn if nn > 1e-6 else 1e-6)
        if s < 1e-9:
            s = 1e-9
        elif s > 1.0:
            s = 1.0
        hist_sel *= s
        sel_sum += s
        sel_sq_sum += s * s
        if n_preds == 0 or s < sel_min:
            sel_min = s
        if n_preds == 0 or s > sel_max:
            sel_max = s
        rows_val = tsizes.get(pt, catalog.rows(pt)) if tsizes is not None else catalog.rows(pt)
        ndv_ratio_sum += math.log(ndv_val / (rows_val if rows_val > 1.0 else 1.0) + 1e-12)
        per_table[pt] = per_table.get(pt, 0) + 1
        n_preds += 1

    if n_preds > 0:
        sel_mean = sel_sum / n_preds
        sel_var = sel_sq_sum / n_preds - sel_mean * sel_mean
        sel_std = math.sqrt(sel_var) if sel_var > 0.0 else 0.0
        ndv_ratio_mean = ndv_ratio_sum / n_preds
    else:
        sel_mean = 0.5
        sel_min = 0.5
        sel_max = 0.5
        sel_std = 0.0
        ndv_ratio_mean = 0.0

    jndv_sum = 0.0
    jndv_min = 0.0
    n_joins = 0
    fan_sum = 0.0
    fan_max = 0.0
    n_fans = 0
    col_use: Dict[str, int] = {}
    for (la, lc), (ra, rc) in spec.joins:
        tl = spec.table_of(la)
        tr = spec.table_of(ra)
        lcl = lc.lower()
        rcl = rc.lower()
        csl = catalog.col(tl, lcl)
        csr = catalog.col(tr, rcl)
        ndv_l = float(csl.ndv) if (csl is not None and csl.ndv > 1.0) else 1.0
        ndv_r = float(csr.ndv) if (csr is not None and csr.ndv > 1.0) else 1.0
        jndv = ndv_l if ndv_l < ndv_r else ndv_r
        jndv_sum += jndv
        if n_joins == 0 or jndv < jndv_min:
            jndv_min = jndv
        n_joins += 1
        fl = 1.0 if (csl is None or csl.is_unique) else float(max(csl.n_rows, 1.0) / ndv_l)
        fr = 1.0 if (csr is None or csr.is_unique) else float(max(csr.n_rows, 1.0) / ndv_r)
        fan_sum += fl + fr
        if n_fans == 0 or fl > fan_max:
            fan_max = fl
        if fr > fan_max:
            fan_max = fr
        n_fans += 2
        col_use[lcl] = col_use.get(lcl, 0) + 1
        col_use[rcl] = col_use.get(rcl, 0) + 1

    sample_sel = 1.0
    for s in res.table_sels.values():
        sv = 1e-9 if s < 1e-9 else (1.0 if s > 1.0 else float(s))
        sample_sel *= sv
    gap = math.log(sample_sel if sample_sel > 1e-12 else 1e-12) - math.log(hist_sel if hist_sel > 1e-12 else 1e-12)

    log_est = res.log_est
    log_lo = math.log(res.lo if res.lo > 1.0 else 1.0)
    log_hi = math.log(res.hi if res.hi > 1.0 else 1.0)

    dst = np.empty(22, dtype=np.float64) if out is None else out
    dst[0] = log_est
    dst[1] = log_lo
    dst[2] = log_hi
    dst[3] = log_hi - log_lo
    dst[4] = sel_mean
    dst[5] = sel_min
    dst[6] = sel_max
    dst[7] = sel_std
    dst[8] = mean_log_size
    dst[9] = max_log_size
    dst[10] = sum_log_size
    dst[11] = math.log(max(jndv_sum / n_joins, 1.0)) if n_joins > 0 else 0.0
    dst[12] = math.log(max(jndv_min, 1.0)) if n_joins > 0 else 0.0
    dst[13] = math.log(max(fan_sum / n_fans, 1.0)) if n_fans > 0 else 0.0
    dst[14] = math.log(max(fan_max, 1.0)) if n_fans > 0 else 0.0
    dst[15] = ndv_ratio_mean
    dst[16] = float(max(col_use.values()) if col_use else 1)
    dst[17] = gap
    dst[18] = len(per_table) / max(n_tab, 1)
    dst[19] = float(max(per_table.values()) if per_table else 0)
    dst[20] = log_est - indep_log
    dst[21] = log_non_null_sum
    return dst


def extract(spec: QuerySpec, catalog: Catalog, res) -> Tuple[np.ndarray, np.ndarray]:
    return schema_block(spec, catalog), stat_block(spec, catalog, res)


def extract_flat(spec: QuerySpec, catalog: Catalog, res,
                 anchor_override: Optional[float] = None,
                 out: Optional[np.ndarray] = None) -> np.ndarray:
    """Fill a contiguous 44-d float64 vector (with optional planner-anchor rebase)."""
    dst = np.empty(44, dtype=np.float64) if out is None else out
    dst[:22] = schema_block(spec, catalog)
    stat_block(spec, catalog, res, out=dst[22:])
    if anchor_override is not None:
        ov = anchor_override if anchor_override > 0.0 else 0.0
        dst[22] = ov
        # drow[20] is (log anchor - log cartesian product); rebase it
        dst[42] = ov - (res.log_est - dst[42])
    return dst

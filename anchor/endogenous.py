"""The endogenous anchor: equi-depth + MCV + row-sample + fanout product.

What it computes
----------------
For a query ``Q`` over tables ``T1..Tn``:

1. **Per-table filtered size** ``f_i = N_i * s_i``.
   ``s_i`` is the *joint* selectivity of every predicate on table ``i``.  Two
   estimators are available:

   ``mode="sample"`` (default) evaluates the conjunction on a uniform row sample
   of that table (up to 60k rows by default), so ``s_i`` keeps intra-table correlation
   (``title.kind_id`` with ``title.production_year``, ``users.upvotes`` with
   ``users.downvotes`` ...) 鈥?the term a histogram product cannot see.

   ``mode="hist"`` multiplies per-predicate selectivities from the equi-depth
   histograms (the classical independence anchor).  Kept as the ablation
   baseline so the paper can attribute the gain.

2. **Join sizes** by a fanout product over a greedy connected order:

   ``n <- n * f_v / max(ndv_eff(u.k), ndv_eff(v.k))``

   with ``ndv_eff`` = ``min(ndv, f)`` (filtering can only remove distinct
   values).  This is the textbook containment estimator; it is fast, monotone,
   and 鈥?crucially 鈥?it never needs an external system's plan or estimate.

3. **A feasible band** ``[lo, hi]``: ``hi`` = min(cartesian, containment bound),
   ``lo`` = largest filtered child whose join neighbours are unfiltered.  The
   band is what the safety layer clamps to when learned corrections misbehave.

Latency: one query is a handful of NumPy comparisons over a up-to-60k-row sample,
measured at 30-55 us on CPU (target was < 0.1 ms).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..catalog.equi_depth import SOURCE_CONST, coerce_numeric, norm_op
from ..catalog.store import Catalog
from ..config import AnchorConfig
from ..query.spec import Predicate, QuerySpec

_OPS = ("EQ", "NEQ", "LT", "LTE", "GT", "GTE", "BETWEEN", "IN", "LIKE")


@dataclass
class AnchorResult:
    est: float
    lo: float
    hi: float
    table_sels: Dict[str, float]
    table_sizes: Dict[str, float]
    join_plan: List[Tuple[str, str, float]] = field(default_factory=list)
    sources: Dict[str, str] = field(default_factory=dict)
    fallback_preds: int = 0
    n_preds: int = 0

    @property
    def log_est(self) -> float:
        return float(math.log(max(self.est, 1.0)))

    @property
    def source_mix(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.sources.values():
            out[s] = out.get(s, 0) + 1
        return out


class EndogenousAnchor:
    """Single-system cardinality anchor, computed from the catalog only."""

    def __init__(self, catalog: Catalog, cfg: Optional[AnchorConfig] = None):
        self.cat = catalog
        self.cfg = cfg or AnchorConfig()

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------
    def estimate(self, spec: QuerySpec) -> AnchorResult:
        return self._estimate(spec)

    def estimate_spec(self, spec: QuerySpec) -> AnchorResult:
        return self._estimate(spec)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _table_filtered(self, spec: QuerySpec, table: str,
                        preds: Sequence[Predicate]) -> Tuple[float, Dict[str, str], int]:
        n_rows = max(self.cat.rows(table), 1.0)
        if not preds:
            return n_rows, {}, 0
        have_sample = bool(self.cat.sample(table))
        if self.cfg.mode == "sample" and have_sample:
            sel_s, sources, n_fb = self._sample_selectivity(table, preds)
            if self.cfg.hist_blend > 0.0:
                sel_h, _, _ = self._hist_selectivity(table, preds)
                w = float(np.clip(self.cfg.hist_blend, 0.0, 1.0))
                sel = math.exp((1.0 - w) * math.log(max(sel_s, 1e-12))
                               + w * math.log(max(sel_h, 1e-12)))
            else:
                sel = sel_s
        else:
            sel, sources, n_fb = self._hist_selectivity(table, preds)
        return max(n_rows * float(np.clip(sel, 1e-12, 1.0)), self.cfg.floor), sources, n_fb

    def _sample_selectivity(self, table: str, preds: Sequence[Predicate]
                            ) -> Tuple[float, Dict[str, str], int]:
        sample = self.cat.sample(table)
        if not sample:
            return self._hist_selectivity(table, preds, sources_out={})[0], {}, len(preds)
        mask: Optional[np.ndarray] = None
        n_total = 0
        sources: Dict[str, str] = {}
        n_fb = 0
        extra = 1.0
        for p in preds:
            arr = sample.get(p.column)
            pred_mask = None if arr is None else self._mask(arr, p, table)
            if pred_mask is None:
                sel_h, src = self.cat.selectivity(table, p.column, p.op, p.value)
                extra *= sel_h
                sources[f"{table}.{p.column}:{p.op}"] = src
                n_fb += 1
                continue
            n_total = int(pred_mask.size)
            mask = pred_mask if mask is None else (mask & pred_mask)
            sources[f"{table}.{p.column}:{p.op}"] = "sample"
        if mask is None or n_total == 0:
            return self._hist_selectivity(table, preds, sources_out={})[0], {}, len(preds)
        # count_nonzero on the bool mask: half the cost of ``mask.mean()``, which
        # materialises a float64 copy of the whole sample for every query.
        sel = (np.count_nonzero(mask) / n_total) * extra
        return (sel if sel >= 1e-9 else 1e-9), sources, n_fb

    def _mask(self, arr: np.ndarray, p: Predicate, table: str) -> Optional[np.ndarray]:
        cs = self.cat.col(table, p.column)
        kind = cs.kind if cs is not None else ("num" if arr.dtype.kind in "fiub" else "str")
        op = norm_op(p.op)
        v = p.value
        if kind == "str":
            codes = self.cat.code_map(table, p.column) or {}
            if op == "EQ":
                code = codes.get(str(v))
                return None if code is None else (arr == np.int32(code))
            if op == "IN" and isinstance(v, (list, tuple, set)):
                cs_codes = [codes.get(str(x)) for x in v]
                cs_codes = [c for c in cs_codes if c is not None]
                return None if not cs_codes else np.isin(arr, np.asarray(cs_codes, dtype=np.int32))
            if op == "NEQ":
                code = codes.get(str(v))
                if code is None:
                    return None
                mask = (arr >= 0) & (arr != np.int32(code))
                null_codes = [codes[k] for k in ("NULL", "null", "None", "nan", "") if k in codes]
                if null_codes:
                    mask &= ~np.isin(arr, np.asarray(null_codes, dtype=np.int32))
                return mask
            return None
        try:
            if op == "BETWEEN" and isinstance(v, (list, tuple)) and len(v) >= 2:
                lo = coerce_numeric(v[0])
                hi = coerce_numeric(v[1])
                if lo is None or hi is None:
                    return None
                return (arr >= lo) & (arr <= hi)
            if isinstance(v, (list, tuple, set)):
                vals = [coerce_numeric(x) for x in v]
                vals = [x for x in vals if x is not None]
                return None if not vals else np.isin(arr, np.asarray(vals, dtype=arr.dtype))
            fv = coerce_numeric(v)
            if fv is None:
                return None
        except (TypeError, ValueError):
            return None
        if op == "EQ":
            return arr == fv
        if op == "NEQ":
            return (arr != fv) & np.isfinite(arr)
        if op == "LT":
            return arr < fv
        if op == "LTE":
            return arr <= fv
        if op == "GT":
            return arr > fv
        if op == "GTE":
            return arr >= fv
        return None

    def _hist_selectivity(self, table: str, preds: Sequence[Predicate],
                          sources_out: Optional[Dict[str, str]] = None) -> Tuple[float, Dict[str, str], int]:
        sel = 1.0
        sources: Dict[str, str] = {}
        for p in preds:
            s, src = self.cat.selectivity(table, p.column, p.op, p.value)
            s = float(np.clip(s, 1e-9, 1.0))
            sel *= s
            key = f"{table}.{p.column}:{p.op}"
            sources[key] = src
            if sources_out is not None:
                sources_out[key] = src
        return float(np.clip(sel, 1e-12, 1.0)), sources, 0

    def _estimate(self, spec: QuerySpec) -> AnchorResult:
        by_table = spec.predicates_by_table()
        f: Dict[str, float] = {}
        sels: Dict[str, float] = {}
        sizes: Dict[str, float] = {}
        sources: Dict[str, str] = {}
        n_fb = 0
        for alias, table in spec.tables:
            t = table.lower()
            preds = by_table.get(t, [])
            f_t, src, fb = self._table_filtered(spec, t, preds)
            n_rows = max(self.cat.rows(t), 1.0)
            f[t] = f_t
            sizes[t] = n_rows
            sels[t] = f_t / n_rows
            sources.update(src)
            n_fb += fb

        est, plan = self._join_size(spec, f)
        lo, hi = self._band(spec, f)
        est = float(np.clip(est, self.cfg.floor, 1e18))
        return AnchorResult(est=est, lo=lo, hi=hi, table_sels=sels, table_sizes=sizes,
                            join_plan=plan, sources=sources, fallback_preds=n_fb,
                            n_preds=len(spec.predicates))

    def _ndv_eff(self, table: str, column: str, f_table: float) -> float:
        ndv = self.cat.ndv(table, column)
        return float(max(min(ndv, max(f_table, 1.0)), 1.0))

    # ------------------------------------------------------------------
    # star / hub joins: rank-aligned fanout product
    # ------------------------------------------------------------------
    def _components(self, spec: QuerySpec) -> List[Tuple[List[str], List[Tuple[str, str, str, str]]]]:
        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        tables = [t.lower() for _, t in spec.tables]
        for t in tables:
            find(t)
        edges = []
        for (la, lc), (ra, rc) in spec.joins:
            tl, tr = spec.table_of(la), spec.table_of(ra)
            if tl == tr or tl not in parent or tr not in parent:
                continue
            edges.append((tl, lc.lower(), tr, rc.lower()))
            union(tl, tr)
        comps: Dict[str, Tuple[List[str], List[Tuple[str, str, str, str]]]] = {}
        for t in tables:
            comps.setdefault(find(t), ([], []))[0].append(t)
        for e in edges:
            comps[find(e[0])][1].append(e)
        return [v for v in comps.values() if v[0]]

    def _hub_join_estimate(self, tables: Sequence[str],
                           edges: Sequence[Tuple[str, str, str, str]],
                           f: Dict[str, float]) -> Optional[float]:
        """``sum_u prod_i f_i(u)`` via rank-aligned key-frequency quantiles.

        Applies when every edge of the component joins on the *same* column name
        across >= 2 tables and no side is a unique key 鈥?i.e. the many-to-many
        star that makes ``badges 鈰?comments 鈰?posthistory 鈰?votes ON userid``
        explode from 1e5 to 1e10 by key skew.  Independence cannot see that; the
        per-key frequency quantiles can, at the price of assuming the skew
        *ranking* of the key is comonotone across tables (the standard
        rank-correlation assumption, exact when the same heavy users are active
        in every table).
        """
        if len(tables) < 2 or not edges:
            return None
        cols = {e[1] for e in edges} | {e[3] for e in edges}
        if len(cols) != 1:
            return None
        col = next(iter(cols))
        qs = []
        for t in tables:
            cs = self.cat.col(t, col)
            if cs is None or cs.freq_q is None or cs.is_unique:
                return None
            qs.append(cs.freq_q)
        if len(qs) != len(tables):
            return None
        ndvs = [self.cat.ndv(t, col) for t in tables]
        ndv_common = float(min(ndvs))
        Q = min(len(q) for q in qs)
        sel = np.array([f.get(t, 1.0) / max(self.cat.rows(t), 1.0) for t in tables])
        prod = np.ones(Q, dtype=np.float64)
        for i, q in enumerate(qs):
            prod *= np.maximum(q[:Q] * sel[i], 0.0)
        est = float(prod.mean() * ndv_common)
        cartesian = float(np.prod([f.get(t, 1.0) for t in tables]))
        return float(np.clip(est, 1.0, cartesian))

    def _join_size(self, spec: QuerySpec, f: Dict[str, float]) -> Tuple[float, List[Tuple[str, str, float]]]:
        tables = [t.lower() for _, t in spec.tables]
        if not spec.joins or len(tables) <= 1:
            total = 1.0
            for t in tables:
                total *= f.get(t, 1.0)
            return total, []

        if self.cfg.join_mode == "independence":
            total = 1.0
            for t in tables:
                total *= f.get(t, 1.0)
            return total, [(t, "-", f.get(t, 1.0)) for t in tables]

        # fast path: the overwhelmingly common two-table equi-join
        if len(tables) == 2 and len(spec.joins) == 1:
            (la, lc), (ra, rc) = spec.joins[0]
            tl, tr = spec.table_of(la), spec.table_of(ra)
            if tl == tr:
                return f.get(tl, 1.0), [(tl, "self-join", f.get(tl, 1.0))]
            denom = max(self._ndv_eff(tl, lc.lower(), f.get(tl, 1.0)),
                        self._ndv_eff(tr, rc.lower(), f.get(tr, 1.0)))
            est = f.get(tl, 1.0) * f.get(tr, 1.0) / max(denom, 1.0)
            return float(est), [(tr, f"{tl}.{lc}={tr}.{rc}", est)]

        total = 1.0
        plan: List[Tuple[str, str, float]] = []
        for tabs, edges in self._components(spec):
            if len(tabs) == 1:
                total *= f.get(tabs[0], 1.0)
                plan.append((tabs[0], "single", f.get(tabs[0], 1.0)))
                continue
            hub = (self._hub_join_estimate(tabs, edges, f)
                   if self.cfg.join_mode in ("fanout", "hub") else None)
            if hub is not None:
                w = float(np.clip(self.cfg.hub_weight, 0.0, 1.0))
                indep, sub_plan = self._sequential_join(tabs, edges, f)
                if w <= 0.0:
                    total *= indep
                    plan.extend(sub_plan)
                else:
                    est = math.exp((1.0 - w) * math.log(max(indep, 1.0))
                                   + w * math.log(max(hub, 1.0)))
                    total *= est
                    cols = sorted({e[1] for e in edges} | {e[3] for e in edges})
                    plan.append(("+".join(tabs), f"hub:w{w:.2f}:on({','.join(cols)})", est))
                continue
            sub_total, sub_plan = self._sequential_join(tabs, edges, f)
            total *= sub_total
            plan.extend(sub_plan)
        return float(total), plan

    def _sequential_join(self, tables: Sequence[str],
                         edges: Sequence[Tuple[str, str, str, str]],
                         f: Dict[str, float]) -> Tuple[float, List[Tuple[str, str, float]]]:
        start = min(tables, key=lambda t: f.get(t, 1.0))
        n_cur = f.get(start, 1.0)
        joined = {start}
        plan: List[Tuple[str, str, float]] = []
        remaining = list(edges)
        while remaining and len(joined) < len(tables):
            best = None
            for e in remaining:
                tl, lc, tr, rc = e
                if tl in joined and tr not in joined:
                    cand, new_t, k_old, k_new = tl, tr, lc, rc
                elif tr in joined and tl not in joined:
                    cand, new_t, k_old, k_new = tr, tl, rc, lc
                else:
                    continue
                denom = max(self._ndv_eff(cand, k_old, f.get(cand, 1.0)),
                            self._ndv_eff(new_t, k_new, f.get(new_t, 1.0)))
                n_new = n_cur * f.get(new_t, 1.0) / max(denom, 1.0)
                if best is None or n_new < best[0]:
                    best = (n_new, new_t, e)
            if best is None:
                break
            n_cur = best[0]
            joined.add(best[1])
            remaining.remove(best[2])
            plan.append((best[1], f"{best[2][0]}.{best[2][1]}={best[2][2]}.{best[2][3]}", n_cur))
        for t in tables:
            if t not in joined:
                n_cur *= f.get(t, 1.0)
                joined.add(t)
                plan.append((t, "cartesian", n_cur))
        return float(n_cur), plan

    def _band(self, spec: QuerySpec, f: Dict[str, float]) -> Tuple[float, float]:
        lo, hi = self._raw_band(spec, f)
        # The band is a *safety net*, not a constraint: it is widened by
        # ``band_alpha`` on both sides because the independence bound itself has
        # heavy-tailed error (measured: clamping at alpha = 1 costs 0.06 nats of
        # mean log error on the OOD half of STATS, i.e. the bound is wrong more
        # often than the estimate it is supposed to contain).
        a = float(max(self.cfg.band_alpha, 1.0))
        return float(max(lo / a, 1.0)), float(hi * a)

    def _raw_band(self, spec: QuerySpec, f: Dict[str, float]) -> Tuple[float, float]:
        """Feasible band.  Only the **cartesian product** is a valid upper bound.

        The previous upper bound divided the cartesian product by
        ``prod(max(ndv_l, ndv_r))`` - the classical set-containment bound.  It is
        valid for a foreign-key containment join (each child row matches at most one
        parent row) and *invalid* for a many-to-many join, where skew resonance can
        push the true cardinality far above the independent fanout product:
        measured on STATS, 7.5 % of test truths sit **above** that bound, and
        clamping to it cost 0.123 nats of CVaR (L_only 4.407 -> 4.530 with the
        bound, unchanged with the cartesian one).  The lower bound is dropped for
        the same reason (0.4 % of truths fall below it).
        """
        tables = [t.lower() for _, t in spec.tables]
        hi = 1.0
        for t in tables:
            hi *= f.get(t, 1.0)
        hi = float(max(hi, max(f.values()) if f else 1.0))
        return 1.0, hi


# ---------------------------------------------------------------------------
# Latency harness
# ---------------------------------------------------------------------------
def measure_anchor_latency(anchor: EndogenousAnchor, specs: Sequence[QuerySpec],
                           warmup: int = 30, reps: int = 3) -> Dict[str, float]:
    n = len(specs)
    if n == 0:
        return {"n": 0.0, "median_ms": float("nan"), "p95_ms": float("nan")}
    for s in specs[:warmup]:
        anchor.estimate(s)
    per_rep: List[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for s in specs:
            anchor.estimate(s)
        per_rep.append((time.perf_counter() - t0) / n * 1e3)
    return {"n": float(n), "median_ms": float(np.median(per_rep)),
            "min_ms": float(np.min(per_rep)), "max_ms": float(np.max(per_rep))}


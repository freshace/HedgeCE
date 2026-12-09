"""v8-style anchor (40 equi-width bins + DEFAULT_SEL fallback) — baseline only.

This class is deliberately kept next to the v9 anchor so the paper can separate
two effects that v8 reported together:

* **coverage**: how often a predicate even *had* statistics (IMDB 36 %, STATS
  67 % in the v8 audit).  A predicate without statistics gets
  ``DEFAULT_SEL[op]`` — a constant, so the "learned" layer was reading a
  constant for two thirds of the workload.
* **shape**: equi-width bins concentrate the mass of a skewed column into one
  bin, so even a present histogram gives a poor equality/range selectivity.

Nothing in v9 imports this class; it exists for ``ablate.py`` and the paper's
Table "anchor quality".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..query.spec import QuerySpec


@dataclass
class LegacyAnchorResult:
    est: float
    fallback_preds: int
    n_preds: int
    missing_cols: int

    @property
    def log_est(self) -> float:
        return float(math.log(max(self.est, 1.0)))


class LegacyEquiWidthAnchor:
    """Wrapper around ``universal.core.schema_features.SchemaStats``."""

    def __init__(self, dataset: str):
        from universal.core.schema_features import SchemaStats

        self.stats = SchemaStats(dataset)
        self.dataset = dataset

    def _sel(self, alias: str, col: str, op: str, value) -> Tuple[float, bool]:
        entry = self.stats.col_entry(alias, col)
        if not entry or "hist" not in entry:
            from universal.core.schema_features import DEFAULT_SEL

            return float(DEFAULT_SEL.get(op, 0.5)), True
        return float(self.stats.selectivity(alias, col, op, value)), False

    def estimate(self, spec: QuerySpec) -> LegacyAnchorResult:
        alias_tab = {a: t for a, t in spec.tables}
        f: Dict[str, float] = {a: max(self.stats.table_size(a), 1.0) for a in alias_tab}
        fallback = missing = 0
        for p in spec.predicates:
            s, fb = self._sel(p.alias, p.column, p.op, p.value)
            f[p.alias] = f.get(p.alias, 1.0) * float(np.clip(s, 1e-9, 1.0))
            fallback += int(fb)
            missing += int(self.stats.col_entry(p.alias, p.column) is None)

        if not spec.joins:
            est = 1.0
            for a in alias_tab:
                est *= f.get(a, 1.0)
            return LegacyAnchorResult(est, fallback, len(spec.predicates), missing)

        # greedy connected fanout product (same form as the v9 anchor)
        edges = [(la.split(".")[0], la.split(".")[1], ra.split(".")[0], ra.split(".")[1])
                 for la, ra in ((f"{a}.{c}", f"{b}.{d}") for (a, c), (b, d) in spec.joins)]
        start = min(alias_tab, key=lambda a: f.get(a, 1.0))
        n_cur = f.get(start, 1.0)
        joined = {start}
        remaining = list(edges)
        while remaining and len(joined) < len(alias_tab):
            best = None
            for e in remaining:
                la, lc, ra, rc = e
                if la in joined and ra not in joined:
                    cand, new, ko, kn = la, ra, lc, rc
                elif ra in joined and la not in joined:
                    cand, new, ko, kn = ra, la, rc, lc
                else:
                    continue
                d = max(min(self.stats.ndv(cand, ko), n_cur),
                        min(self.stats.ndv(new, kn), f.get(new, 1.0)), 1.0)
                val = n_cur * f.get(new, 1.0) / d
                if best is None or val < best[0]:
                    best = (val, new, e)
            if best is None:
                break
            n_cur = best[0]
            joined.add(best[1])
            remaining.remove(best[2])
        for a in alias_tab:
            if a not in joined:
                n_cur *= f.get(a, 1.0)
        return LegacyAnchorResult(float(n_cur), fallback, len(spec.predicates), missing)

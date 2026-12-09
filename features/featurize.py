"""Feature featurisation: schema topology + anchor statistics.

Two blocks, deliberately separated so an ablation can drop either:

``SCHEMA_NAMES`` (22-d)  structure only — table count, join-graph topology,
    predicate mix, PK/FK roles.  No statistics, so it transfers across databases.
``STAT_NAMES`` (22-d)    the statistics/anchor half — log sizes, per-predicate
    selectivities, join NDVs, fanout, the anchor itself, the width of its
    feasible band, and two *reliability* signals:

    ``sel_sample_vs_hist``  log-ratio between the sample and histogram anchor
        selectivity.  When it is 0 the two estimators agree (predicates are
        independent); a large value marks a query where intra-table correlation
        is doing real work — the case the two experts are asked to correct.
    ``hub_reuse``  how many join edges share one column (star amplification).

Everything downstream (memory distance, gate input) is Z-scored on the training
pool, which is the fix for the v8 ``pg_slot`` scale bug.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..anchor.endogenous import AnchorResult, EndogenousAnchor
from ..catalog.store import Catalog
from ..query.spec import QuerySpec
from . import schema_block as sb

SCHEMA_NAMES: List[str] = [
    "n_tables", "n_join_edges", "n_filters", "join_density", "join_max_degree",
    "is_tree", "has_cycle", "n_leaves", "join_diameter", "n_self_join",
    "n_fk_edges", "fk_edge_ratio", "cartesian_gap", "filter_eq_ratio",
    "filter_range_ratio", "filter_set_ratio", "tables_with_filter_ratio",
    "max_filters_per_table", "n_pk_filters", "n_fk_filters", "hub_filtered",
    "col_reuse",
]

STAT_NAMES: List[str] = [
    "log_anchor", "log_lo", "log_hi", "band_log_width",
    "sel_mean", "sel_min", "sel_max", "sel_std",
    "log_size_mean", "log_size_max", "log_size_sum",
    "join_ndv_log_mean", "join_ndv_log_min",
    "fanout_log_mean", "fanout_log_max",
    "ndv_ratio_mean", "hub_reuse", "sel_sample_vs_hist",
    "tbl_filtered_ratio", "preds_per_table_max", "anchor_vs_indep", "pred_log_non_null",
]

FEATURE_NAMES: List[str] = SCHEMA_NAMES + STAT_NAMES


@dataclass
class FeaturePack:
    X: np.ndarray                      # (n, 44)
    anchor_log: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    struct_keys: np.ndarray
    template_keys: List[str]
    n_tables: np.ndarray
    n_preds: np.ndarray
    sources: List[Dict[str, int]] = field(default_factory=list)
    struct_coarse: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    def slice(self, idx: np.ndarray) -> "FeaturePack":
        return FeaturePack(self.X[idx], self.anchor_log[idx], self.lo[idx], self.hi[idx],
                           self.struct_keys[idx], [self.template_keys[i] for i in idx],
                           self.n_tables[idx], self.n_preds[idx],
                           [self.sources[i] for i in idx],
                           struct_coarse=(self.struct_coarse[idx]
                                          if self.struct_coarse is not None else None))

    def schema_block(self) -> np.ndarray:
        return self.X[:, : len(SCHEMA_NAMES)]

    def stat_block(self) -> np.ndarray:
        return self.X[:, len(SCHEMA_NAMES):]


def featurize(specs: Sequence[QuerySpec], catalog: Catalog, anchor: EndogenousAnchor,
              verbose_every: int = 0,
              anchor_log_override: Optional[np.ndarray] = None) -> FeaturePack:
    """Build the feature pack.

    ``anchor_log_override`` swaps the spine without touching anything else: the
    deployment mode inside PostgreSQL passes the planner's own estimate here
    ("— planner"), while the self-contained mode leaves it ``None`` and uses
    the endogenous anchor.  The experts always learn the residual against
    whichever spine is in place, so the two modes are the same model family.
    """
    n = len(specs)
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    anchor_log = np.zeros(n, dtype=np.float64)
    lo = np.ones(n, dtype=np.float64)
    hi = np.ones(n, dtype=np.float64)
    struct = np.zeros(n, dtype=np.int64)
    struct_coarse = np.zeros(n, dtype=np.int64)
    tkeys: List[str] = []
    n_tab = np.zeros(n, dtype=np.int32)
    n_pred = np.zeros(n, dtype=np.int32)
    sources: List[Dict[str, int]] = []

    for i, spec in enumerate(specs):
        res = anchor.estimate(spec)
        srow, drow = sb.extract(spec, catalog, res)
        if anchor_log_override is not None:
            ov = float(max(anchor_log_override[i], 0.0))
            drow[0] = ov
            # drow[20] is (log anchor - log cartesian product); rebase it
            drow[20] = ov - (res.log_est - drow[20])
        X[i, : len(SCHEMA_NAMES)] = srow
        X[i, len(SCHEMA_NAMES):] = drow
        anchor_log[i] = float(anchor_log_override[i]) if anchor_log_override is not None else res.log_est
        lo[i], hi[i] = res.lo, res.hi
        struct[i] = spec.struct_sig()
        struct_coarse[i] = spec.struct_sig(coarse=True)
        tkeys.append(spec.template_key())
        n_tab[i] = len(spec.tables)
        n_pred[i] = len(spec.predicates)
        sources.append(res.source_mix)
        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"    featurise {i + 1}/{n}", flush=True)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return FeaturePack(X, anchor_log, lo, hi, struct, tkeys, n_tab, n_pred, sources,
                       struct_coarse=struct_coarse)

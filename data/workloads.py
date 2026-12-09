"""Workload records: SQL + ground truth, plus the v8 expert caches.

Record format of every ``workloads.sql`` in the repo::

    <SQL>;||<true cardinality>||<reference estimate>||@<id>@

Parsing the *clean* SQL (not the raw record) is what fixes v8's alias loss.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import LEGACY_V8_CACHE, V8_AUDIT, V8_CACHE, WORKLOAD_ROOT
from ..query.spec import QuerySpec, parse_sql

# The test split ends each record with ``||@0-4@``; the finetune split omits the
# trailing id, so the group must be optional (otherwise 50 000 pool queries
# silently parse to zero records).
_REC = re.compile(r";\|\|(\d+)\|\|(\d+)\|\|(?:@([^\n@]*)@)?")


@dataclass
class Workload:
    name: str
    specs: List[QuerySpec]
    truth: np.ndarray
    ref_est: np.ndarray
    record_ids: List[str]

    def __len__(self) -> int:
        return len(self.specs)

    def subset(self, idx: np.ndarray) -> "Workload":
        idx = np.asarray(idx, dtype=np.int64)
        return Workload(self.name, [self.specs[i] for i in idx], self.truth[idx],
                        self.ref_est[idx], [self.record_ids[i] for i in idx])


def parse_records(text: str, name: str = "") -> Workload:
    specs: List[QuerySpec] = []
    truth: List[float] = []
    ref: List[float] = []
    ids: List[str] = []
    pos = 0
    for m in _REC.finditer(text):
        sql = text[pos:m.start()].strip()
        pos = m.end()
        if not sql:
            continue
        specs.append(parse_sql(sql))
        truth.append(float(m.group(1)))
        ref.append(float(m.group(2)))
        ids.append(m.group(3) or "")
    return Workload(name, specs, np.asarray(truth, dtype=np.float64),
                    np.asarray(ref, dtype=np.float64), ids)


def load_workload(dataset: str, split: str = "test",
                  root: str = WORKLOAD_ROOT) -> Workload:
    path = os.path.join(root, split, dataset, "workloads.sql")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return parse_records(fh.read(), name=f"{dataset}/{split}")


def _canon_val(op: str, value) -> str:
    if op == "IN" and isinstance(value, (list, tuple, set)):
        return repr(sorted((str(x) for x in value)))
    return str(value)


def canonical_sql_sig(spec: QuerySpec) -> Tuple[Tuple[str, ...], Tuple[Tuple[str, str, str, str], ...], Tuple[Tuple[str, str, str, str], ...]]:
    """Canonical SQL signature invariant to comments, whitespace, aliases, and conjunct order."""
    preds = tuple(sorted((p.table.lower(), p.column.lower(), p.op, _canon_val(p.op, p.value))
                         for p in spec.predicates))
    return (spec.base_tables, spec.normalised_edges(), preds)


def dedup_against(pool: Workload, forbidden_specs: Sequence[QuerySpec]) -> Tuple[Workload, int]:
    """Remove any pool rows sharing a canonical SQL signature with ``forbidden_specs``."""
    forb = {canonical_sql_sig(s) for s in forbidden_specs}
    keep = np.array([i for i, sp in enumerate(pool.specs) if canonical_sql_sig(sp) not in forb],
                    dtype=np.int64)
    return pool.subset(keep), int(len(pool) - keep.size)


# ---------------------------------------------------------------------------
# v8 caches (baselines only — never an input of v9)
# ---------------------------------------------------------------------------
@dataclass
class ExpertCache:
    """Frozen v8 artifacts for the 12 configurations (baseline comparison)."""

    pool_meta: np.ndarray
    pool_yb: np.ndarray
    pool_yt: np.ndarray
    pool_Y: np.ndarray
    test_meta: np.ndarray
    test_yb: np.ndarray
    test_yt: np.ndarray
    test_Y: np.ndarray
    info: Dict

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in
                ("pool_meta", "pool_yb", "pool_yt", "pool_Y",
                 "test_meta", "test_yb", "test_yt", "test_Y")}


def load_expert_cache(base: str, dataset: str,
                      cache_root: str = V8_CACHE) -> Optional[ExpertCache]:
    rel = os.path.join(base.lower(), dataset, f"expert_cache_{base}_{dataset}.npz")
    path = os.path.join(cache_root, rel)
    if (not os.path.exists(path)) and cache_root == V8_CACHE and os.path.isdir(LEGACY_V8_CACHE):
        legacy_path = os.path.join(LEGACY_V8_CACHE, rel)
        if os.path.exists(legacy_path):
            path = legacy_path
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    info = json.loads(str(z["pool_info"])) if "pool_info" in z.files else {}
    return ExpertCache(z["pool_meta"], z["pool_yb"], z["pool_yt"], z["pool_Y"],
                       z["test_meta"], z["test_yb"], z["test_yt"], z["test_Y"], info)


def load_v8_blocks(dataset: str, base: str = "pg", audit: str = V8_AUDIT
                   ) -> Optional[Dict[str, np.ndarray]]:
    """v8's schema/data feature blocks — used only for the v8-vs-v9 comparison."""
    for cand in (f"schema_feats_{base}_{dataset}.npz", f"schema_feats_{dataset}.npz"):
        p = os.path.join(audit, cand)
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            return {k: z[k] for k in z.files}
    return None


def load_drift_store(tier: str, audit: str = V8_AUDIT) -> Optional[Dict[str, np.ndarray]]:
    p = os.path.join(audit, "drift", "store", f"{tier}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


DRIFT_TIERS = (
    "table__queries_2_tables", "table__queries_3_tables", "table__queries_4_tables",
    "table__queries_5_tables", "table__queries_6_tables",
    "column__queries_1_columns", "column__queries_2_columns", "column__queries_3_columns",
    "column__queries_4_columns", "column__queries_5_columns", "column__queries_6_columns",
    "column__queries_7_columns", "column__queries_8_columns", "column__queries_9_columns",
    "value__value_distribution_1_1", "value__value_distribution_2_2",
    "value__value_distribution_2_3", "value__value_distribution_2_5",
    "value__value_distribution_2_7", "value__value_distribution_3_2",
    "value__value_distribution_5_2", "value__value_distribution_7_2",
    "label__small_label_queries", "label__large_label_queries",
)

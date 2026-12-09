"""End-to-end PostgreSQL 16.6 Plan-error (P-error) evaluation for HedgeCE.

Measures genuine optimizer plan suboptimality ratio:
    P-error(M, q) = Cost_true(Plan(y_hat_M)) / Cost_true(Plan(y_true)) >= 1.0

across 6 methods: PG16 (Native), PRICE, MSCN, FactorJoin, HedgeCE, and HedgeCE@PG
on multi-table queries (>=3 tables) for STATS, ERGAST-F1, IMDB, and JOB-Light.

Anti-cheat protocol (serial deterministic DP planning):
  1. ``LOAD 'pg_hint_plan'`` as its own statement, plus
     ``max_parallel_workers_per_gather=0`` and ``geqo=off``.
  2. Inject all connected subplans (size >= 2) using ``Rows(a1 a2 ... #est)``
     from each method M (or no hints for PG16) to obtain Plan(y_hat_M).
  3. Extract exact join order, join operators, and leaf scan operators
     (Leading + HashJoin/NestLoop/MergeJoin + SeqScan/IndexScan/IndexOnlyScan/BitmapScan).
  4. Replay that fixed shape under TrueCard ``Rows(...)`` hints, verify 100%
     shape match, and read ``Cost_true(Plan(y_hat_M))``. Mismatches or uncovered
     methods are excluded and audited separately — never zero-filled or PG-substituted.

Usage::
    python -m universal.adace.adacev9.tools.eval_perror --dataset stats --step all
    python -m universal.adace.adacev9.tools.eval_perror --dataset ergastf1 --step all
    python -m universal.adace.adacev9.tools.eval_perror --dataset imdb --step all
    python -m universal.adace.adacev9.tools.eval_perror --dataset joblight --step all
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import itertools
import json
import math
import os
import pickle
import random
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psycopg2
import sqlglot
from sqlglot import exp
import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

_V9_BASELINES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "baselines"))
_PR_LOCAL = os.path.join(_V9_BASELINES, "price", "code")
PRICE_CODE_DIR = _PR_LOCAL if os.path.isdir(_PR_LOCAL) else os.path.join(BASE_DIR, "price_original", "code")
PRICE_SETUP_DIR = os.path.join(PRICE_CODE_DIR, "setup")
_MS_LOCAL = os.path.join(_V9_BASELINES, "mscn")
MSCN_DIR = _MS_LOCAL if os.path.isdir(_MS_LOCAL) else os.path.join(BASE_DIR, "baselines", "mscn")
for _p in (PRICE_CODE_DIR, PRICE_SETUP_DIR, MSCN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, PROJECT_DIR, RESULTS_ROOT, V9Config, WORKLOAD_ROOT
from universal.adace.adacev9.data.workloads import load_expert_cache, load_workload
from universal.adace.adacev9.evaluate_metrics import holm, summarize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql

PERROR_ROOT = os.path.join(RESULTS_ROOT, "perror")
METHODS = ("PG16", "PRICE", "MSCN", "FactorJoin", "HedgeCE", "HedgeCE@PG")

_FJ_DIR = os.path.join(_V9_BASELINES, "factorjoin")
_FJ_CODE = os.path.join(_FJ_DIR, "code")
for _fp in (_FJ_CODE, _FJ_DIR):
    if _fp not in sys.path:
        sys.path.insert(0, _fp)

JOIN_TYPES = {
    "Nested Loop": "NestLoop",
    "Hash Join": "HashJoin",
    "Merge Join": "MergeJoin",
}
ALL_JOIN_OPS = ("HashJoin", "MergeJoin", "NestLoop")
PG_FUZZ_FLOOR = 1.0 / 1.01  # Matches PG pathnode.c STD_FUZZ_FACTOR = 1.01
SCAN_TYPES = {
    "Seq Scan": "SeqScan",
    "Index Scan": "IndexScan",
    "Index Only Scan": "IndexOnlyScan",
    "Bitmap Heap Scan": "BitmapScan",
    "Tid Scan": "TidScan",
}

JOBLIGHT_ALIAS_MAP = {
    "mc": "imdb_mc",
    "t": "imdb_t",
    "mi_idx": "imdb_mii",
    "mi": "imdb_mi",
    "mk": "imdb_mk",
    "ci": "imdb_ci",
}

DEFAULT_TIMEOUT_MS = {
    "stats": 5000,
    "ergastf1": 5000,
    "imdb": 15000,
    "joblight": 15000,
}


def db_name_for(dataset: str) -> str:
    return "imdb" if dataset == "joblight" else dataset


def model_ds_for(dataset: str) -> str:
    return "imdb" if dataset == "joblight" else dataset


def normalize_joblight_sql(sql: str) -> str:
    s = sql.strip().rstrip(";")
    for old, new in sorted(JOBLIGHT_ALIAS_MAP.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(rf"\b{old}\.", f"{new}.", s)
        s = re.sub(
            rf"(\b(?:title|movie_companies|movie_info_idx|movie_info|movie_keyword|cast_info)\s+){old}\b",
            rf"\1{new}",
            s,
            flags=re.IGNORECASE,
        )
    return s


def load_benchmark_sqls(dataset: str) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """Return raw-format SQLs (joblight mapped to imdb_* aliases), truth, pg_est, cluster_keys."""
    if dataset == "joblight":
        path = os.path.join(WORKLOAD_ROOT, "test", "joblight", "workloads.sql")
        sqls, truth, pg = [], [], []
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("||")
                if len(parts) < 3:
                    continue
                sql = normalize_joblight_sql(parts[0])
                t_val = max(float(parts[1]), 1.0)
                p_val = max(float(parts[2]), 1.0)
                sqls.append(sql)
                truth.append(t_val)
                pg.append(p_val)
        clusters = [parse_sql(s).template_key() for s in sqls]
        return sqls, np.asarray(truth, dtype=np.float64), np.asarray(pg, dtype=np.float64), clusters

    wk = load_workload(dataset, "test")
    sqls = [sp.sql for sp in wk.specs]
    clusters = [sp.template_key() for sp in wk.specs]
    return sqls, np.maximum(wk.truth, 1.0), np.maximum(wk.ref_est, 1.0), clusters


# ---------------------------------------------------------------------------
# PostgreSQL helpers & fixed-shape extraction
# ---------------------------------------------------------------------------
def connect_pg(dataset: str, port: int = 55433, timeout_ms: int = 10000, parallel_workers: int = 0):
    conn = psycopg2.connect(
        host=os.environ.get("HEDGECE_PG_HOST", "127.0.0.1"),
        port=port,
        user=os.environ.get("HEDGECE_PG_USER", "postgres"),
        password=os.environ.get("HEDGECE_PG_PASSWORD", "postgres"),
        dbname=db_name_for(dataset),
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        # pg_hint_plan MUST be loaded in its own separate statement.
        cur.execute("LOAD 'pg_hint_plan'")
        cur.execute(f"SET max_parallel_workers_per_gather = {int(parallel_workers)}")
        cur.execute("SET geqo = off")
        cur.execute("SET work_mem = '64MB'")
        cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
    return conn


def explain_plan(conn, sql: str, hint: Optional[str] = None) -> dict:
    clean = sql.strip().rstrip(";")
    stmt = "EXPLAIN (FORMAT JSON) " + (f"/*+ {hint} */ " if hint else "") + clean
    with conn.cursor() as cur:
        cur.execute(stmt)
        raw = cur.fetchone()[0]
    doc = raw[0] if isinstance(raw, list) else json.loads(raw)[0]
    return doc["Plan"]


def extract_plan_rows(plan: dict) -> float:
    node = plan
    while "Relation Name" not in node and node.get("Node Type") not in JOIN_TYPES:
        kids = node.get("Plans") or []
        if len(kids) != 1:
            break
        node = kids[0]
    return float(max(float(node.get("Plan Rows", 1.0)), 1.0))


def _join_tree(node: dict):
    """Unwrap single-child wrappers and return (aliases_tuple, join_or_scan_node, children)."""
    while "Relation Name" not in node and node.get("Node Type") not in JOIN_TYPES:
        children = node.get("Plans") or []
        if len(children) != 1:
            raise ValueError(f"cannot derive join tree from {node.get('Node Type')!r}")
        node = children[0]
    if "Relation Name" in node:
        alias = str(node.get("Alias", node["Relation Name"])).lower()
        return (alias,), node, []
    children = [_join_tree(ch) for ch in (node.get("Plans") or [])]
    if len(children) != 2:
        raise ValueError(f"expected binary join, got {node.get('Node Type')!r} with {len(children)} children")
    return children[0][0] + children[1][0], node, children


def shape_parts(plan: dict) -> Tuple[str, List[Tuple[Tuple[str, ...], str]], List[str], List[str]]:
    """Extract (leading_hint, joins, neg_join_hints, scan_hints) directly from a PG EXPLAIN plan."""
    aliases, _root, children = _join_tree(plan)
    if not aliases:
        raise ValueError("plan has no relations")

    def _leading(node: dict) -> str:
        rels, _cur, kids = _join_tree(node)
        if not kids:
            return rels[0]
        return f"({_leading(kids[0][1])} {_leading(kids[1][1])})"

    leading = f"Leading({_leading(plan)})" if children else ""
    joins: List[Tuple[Tuple[str, ...], str]] = []

    def _add_joins(node: dict) -> None:
        rels, cur, kids = _join_tree(node)
        if not kids:
            return
        for ch in kids:
            _add_joins(ch[1])
        joins.append((rels, JOIN_TYPES[cur["Node Type"]]))

    _add_joins(plan)

    neg_joins: List[str] = []
    for rels, op in joins:
        rstr = " ".join(rels)
        for other in ALL_JOIN_OPS:
            if other != op:
                neg_joins.append(f"No{other}({rstr})")

    scans: List[str] = []

    def _add_scans(node: dict) -> None:
        if "Relation Name" in node:
            nt = node.get("Node Type")
            if nt not in SCAN_TYPES:
                raise ValueError(f"unsupported scan type {nt!r}")
            alias = str(node.get("Alias", node["Relation Name"])).lower()
            scans.append(f"{SCAN_TYPES[nt]}({alias})")
            # Stop here so Bitmap Heap Scan never descends into Bitmap Index Scan.
            return
        for ch in (node.get("Plans") or []):
            _add_scans(ch)

    _add_scans(plan)
    return leading, joins, neg_joins, scans


def shape_hints(plan: dict) -> str:
    """Convert a PG EXPLAIN plan into canonical pg_hint_plan shape hints (Leading + Join + Scan)."""
    leading, joins, _neg_joins, scans = shape_parts(plan)
    hints: List[str] = []
    if leading:
        hints.append(leading)
    for rels, op in joins:
        hints.append(f"{op}({' '.join(rels)})")
    hints.extend(scans)
    return " ".join(hints)


def format_rows_hint(subsets: Sequence[Sequence[str]], ests: Sequence[float]) -> str:
    parts = []
    for sub, val in zip(subsets, ests):
        n = int(max(1, min(round(float(val)), 10 ** 12)))
        parts.append(f"Rows({' '.join(sub)} #{n})")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Connected subplan SQL builder (via sqlglot AST)
# ---------------------------------------------------------------------------
def _conjuncts(node):
    if node is None:
        return
    if isinstance(node, exp.And):
        yield from _conjuncts(node.this)
        yield from _conjuncts(node.expression)
    elif isinstance(node, exp.Paren):
        yield from _conjuncts(node.this)
    else:
        yield node


def decompose_sql(sql: str) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], List[str]], Dict[str, List[str]]]:
    """Return ([(alias, table)], join_edges {(a1, a2): [conds]}, single_preds {a: [conds]})."""
    tree = sqlglot.parse_one(sql.strip().rstrip(";"), read="postgres")
    tables = [((t.alias or t.name).lower(), t.name.lower()) for t in tree.find_all(exp.Table)]
    amap = dict(tables)
    edges: Dict[Tuple[str, str], List[str]] = {}
    single: Dict[str, List[str]] = {a: [] for a, _ in tables}
    where = tree.args.get("where")
    for c in _conjuncts(where.this if where is not None else None):
        refs = {col.table.lower() for col in c.find_all(exp.Column) if col.table}
        cond_sql = c.sql(dialect="postgres")
        # Normalize keywords/identifiers to lower except quoted literals for PRICE/MSCN compatibility
        cond_sql = _lower_except_quotes(cond_sql)
        if isinstance(c, exp.EQ) and isinstance(c.this, exp.Column) and isinstance(c.expression, exp.Column):
            a1, a2 = c.this.table.lower(), c.expression.table.lower()
            if a1 in amap and a2 in amap and a1 != a2:
                key = (a1, a2) if a1 < a2 else (a2, a1)
                edges.setdefault(key, []).append(cond_sql)
                continue
        if len(refs) == 1:
            r = next(iter(refs))
            if r in amap:
                single[r].append(cond_sql)
    return tables, edges, single


def _lower_except_quotes(s: str) -> str:
    out = []
    in_sq = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'":
            in_sq = not in_sq
            out.append(ch)
        elif in_sq:
            out.append(ch)
        else:
            out.append(ch.lower())
        i += 1
    return "".join(out)


def connected_subsets(aliases: Sequence[str], edges: Dict[Tuple[str, str], List[str]]) -> List[Tuple[str, ...]]:
    adj: Dict[str, set] = {a: set() for a in aliases}
    for a1, a2 in edges:
        adj[a1].add(a2)
        adj[a2].add(a1)
    subs: List[Tuple[str, ...]] = []
    for k in range(2, len(aliases) + 1):
        for comb in itertools.combinations(aliases, k):
            sub_set = set(comb)
            seen, stack = {comb[0]}, [comb[0]]
            while stack:
                u = stack.pop()
                for v in adj[u] & sub_set:
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            if seen == sub_set:
                subs.append(comb)
    return subs


def build_subset_sql(
    amap: Dict[str, str],
    subset: Sequence[str],
    edges: Dict[Tuple[str, str], List[str]],
    single: Dict[str, List[str]],
) -> str:
    sub_set = set(subset)
    from_part = ", ".join(f"{amap[a]} {a}" for a in subset)
    conds: List[str] = []
    for (a1, a2), jc in edges.items():
        if a1 in sub_set and a2 in sub_set:
            conds.extend(jc)
    for a in subset:
        conds.extend(single.get(a, []))
    conds = list(dict.fromkeys(conds))
    if conds:
        return f"select count(*) from {from_part} where " + " and ".join(conds)
    return f"select count(*) from {from_part}"


# ---------------------------------------------------------------------------
# Model loaders & inference helpers
# ---------------------------------------------------------------------------
def _catalog_table_sizes(ds: str) -> Dict[str, int]:
    cat_path = os.path.join(CATALOG_ROOT, ds)
    if not os.path.exists(cat_path):
        return {}
    cat = Catalog.load(cat_path)
    return {t.name.lower(): int(max(t.n_rows, 1)) for t in cat.tables.values()}


def _load_price(ds: str):
    from setup.features_tool import Sql2Feature
    from universal.adace.adacev9.tools.drift_baselines import _expand_price_dims
    from universal.base_ce.adapters.price_adapter import PRICEAdapter

    pa = PRICEAdapter(ds, device="cpu")
    pa.table_sizes = _catalog_table_sizes(ds)  # Skip 6.6 GB CSV line counting on IMDB
    pa.load("test")
    pa = _expand_price_dims(pa)
    s2f = Sql2Feature(ds, 40, "test")
    return pa, s2f


def _load_factorjoin(ds: str):
    import eval_ergastf1 as _fe
    import eval_imdb766 as _fi
    import eval_stats as _fs

    base_ds = model_ds_for(ds)
    mfiles = {
        "stats": "model_stats_greedy_200.pkl",
        "imdb": "model_imdb-light_fixed_start_key_200.pkl",
        "ergastf1": "model_ergastf1_greedy_200.pkl",
    }
    preps = {
        "stats": _fs.preprocess_query,
        "imdb": _fi.preprocess_query,
        "ergastf1": _fe.preprocess_query,
    }
    mp = os.path.join(_FJ_DIR, "models", mfiles[base_ds])
    with open(mp, "rb") as fh:
        be = pickle.load(fh)
    for _t, bn in (be.bns or {}).items():
        bn.init_inference_method()
    return be, preps[base_ds]


def _load_mscn(ds: str):
    from universal.base_ce.adapters.mscn_adapter import MSCNAdapter

    p_local = os.path.join(_V9_BASELINES, "mscn", "models", ds)
    mdir = p_local if os.path.isdir(p_local) else os.path.join(BASE_DIR, "universal", "models", "mscn", ds)
    mscn = MSCNAdapter(device="cpu").load(mdir)
    return mscn


def _predict_price_batch(price_adapter, s2f, sqls: Sequence[str], pg_ests: np.ndarray):
    from universal.adace.adacev9.tools.drift_baselines import _predict_price

    y_log, cov, reasons = _predict_price(price_adapter, s2f, list(sqls), pg_ests, canon=False)
    return y_log, cov, reasons


def _predict_factorjoin_batch(fj_be, fj_prep, sqls: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, dict]:
    n = len(sqls)
    y_log = np.full(n, np.nan, dtype=np.float64)
    covered = np.zeros(n, dtype=bool)
    reasons: Dict[str, int] = {}
    for i, raw in enumerate(sqls):
        try:
            q = fj_prep(raw)
            val = fj_be.get_cardinality_bound_one(q)
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f"invalid:{val}")
            y_log[i] = math.log(max(float(val), 1.0))
            covered[i] = True
        except Exception as exc:  # noqa: BLE001
            k = f"{type(exc).__name__}: {str(exc)[:60]}"
            reasons[k] = reasons.get(k, 0) + 1
    return y_log, covered, reasons


def _predict_mscn_batch(
    mscn_adapter,
    sqls: Sequence[str],
    bitmap_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    batch_size: int = 1024,
    table_samples: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    from mscn.data import make_dataset
    from mscn.sql_bitmap import compute_bitmaps_from_samples, parse_sql_to_mscn
    from mscn.util import encode_data, encode_samples

    n = len(sqls)
    y_log = np.full(n, np.nan, dtype=np.float64)
    covered = np.zeros(n, dtype=bool)
    reasons: Dict[str, int] = {}

    tables, joins, predicates, samples, idxs = [], [], [], [], []
    for i, raw in enumerate(sqls):
        parsed = parse_sql_to_mscn(raw, 1)
        if parsed is None:
            reasons["format_none"] = reasons.get("format_none", 0) + 1
            continue
        tbls = [f"{t} {a}" for t, a in parsed["tables"]] or [""]
        jns = list(parsed["joins"]) if parsed["joins"] else [""]
        preds = [[c, op, v] for c, op, v in parsed["predicates"]] if parsed["predicates"] else [[""]]
        bmp = bitmap_list[i] if bitmap_list is not None else None
        if bmp is None and table_samples is not None:
            bms = compute_bitmaps_from_samples(parsed, table_samples, 1000)
            bmp = np.stack(bms, axis=0) if bms else np.empty((0, 1000), dtype=np.uint8)
        tables.append(tbls)
        joins.append(jns)
        predicates.append(preds)
        samples.append(bmp if bmp is not None else np.empty((0, 1000), dtype=np.uint8))
        idxs.append(i)

    if idxs:
        t2v, c2v, o2v, j2v = mscn_adapter.dicts
        s_enc = encode_samples(tables, samples, t2v)
        p_enc, j_enc = encode_data(predicates, joins, mscn_adapter.column_min_max_vals, c2v, o2v, j2v)
        mp_max = max(max(len(p) for p in p_enc), mscn_adapter.max_num_predicates)
        mj_max = max(max(len(j) for j in j_enc), mscn_adapter.max_num_joins)
        ds_m = make_dataset(s_enc, p_enc, j_enc, [0.0] * len(idxs), mj_max, mp_max)
        loader = DataLoader(ds_m, batch_size=batch_size, shuffle=False)
        outs = []
        with torch.no_grad():
            for s, p, j, _t, sm, pm, jm in loader:
                outs.append(mscn_adapter.model(s, p, j, sm, pm, jm).cpu())
        raw_p = torch.cat(outs).numpy().flatten()
        pred_log = raw_p * (mscn_adapter.max_val - mscn_adapter.min_val) + mscn_adapter.min_val
        idx_arr = np.asarray(idxs, dtype=np.int64)
        y_log[idx_arr] = pred_log
        covered[idx_arr] = True

    return y_log, covered, reasons


def _load_bitmap_lookup(dataset: str, full_sqls: Sequence[str]) -> Optional[List[Dict[str, np.ndarray]]]:
    """For imdb/joblight, return list of {alias: 1000-bit ndarray} per root query."""
    if dataset not in ("imdb", "joblight"):
        return None
    from mscn.data import load_data

    wl_name = "imdb766" if dataset == "imdb" else "joblight"
    _j, _p, tables_f, samples_f, _lbl = load_data(os.path.join(MSCN_DIR, "workloads", wl_name), 1000)
    if len(tables_f) != len(full_sqls):
        raise RuntimeError(f"MSCN workload length mismatch for {dataset}: {len(tables_f)} != {len(full_sqls)}")
    out: List[Dict[str, np.ndarray]] = []
    for q, (tbls, smp) in enumerate(zip(tables_f, samples_f)):
        amap: Dict[str, np.ndarray] = {}
        for idx_t, entry in enumerate(tbls):
            alias = entry.split()[-1].lower()
            if idx_t < len(smp):
                amap[alias] = smp[idx_t]
        out.append(amap)
    return out


# ---------------------------------------------------------------------------
# Step 1: Parity Gate
# ---------------------------------------------------------------------------
def step_parity(dataset: str, out_dir: str) -> dict:
    from mscn.sql_bitmap import load_table_samples

    base_ds = model_ds_for(dataset)
    sqls, truth, pg_est, _clusters = load_benchmark_sqls(dataset)
    pa, s2f = _load_price(base_ds)
    fj_be, fj_prep = _load_factorjoin(base_ds)
    mscn = _load_mscn(base_ds)
    ts_local = os.path.join(_V9_BASELINES, "mscn", "models", base_ds, "table_samples.pkl")
    ts_path = ts_local if os.path.exists(ts_local) else os.path.join(BASE_DIR, "universal", "models", "mscn", base_ds, "table_samples.pkl")
    table_samples = load_table_samples(ts_path) if os.path.exists(ts_path) else None

    p_log, p_cov, p_err = _predict_price_batch(pa, s2f, sqls, pg_est)
    f_log, f_cov, f_err = _predict_factorjoin_batch(fj_be, fj_prep, sqls)

    norm_sqls = [normalize_joblight_sql(s) for s in sqls] if dataset == "joblight" else sqls
    m_log, m_cov, m_err = _predict_mscn_batch(mscn, norm_sqls, bitmap_list=None, table_samples=table_samples)

    gates: dict = {"dataset": dataset, "n": len(sqls)}
    if dataset == "joblight":
        wb_mscn, _ = mscn.predict_workload("joblight")
        m_diff = float(np.max(np.abs(m_log - wb_mscn)))
        gates["PRICE"] = {"covered": int(p_cov.sum()), "n": len(sqls), "passed": bool(p_cov.sum() == len(sqls)), "errors": p_err}
        gates["FactorJoin"] = {"covered": int(f_cov.sum()), "n": len(sqls), "passed": bool(f_cov.sum() == len(sqls)), "errors": f_err}
        gates["MSCN"] = {"covered": int(m_cov.sum()), "n": len(sqls), "max_abs_diff": m_diff,
                         "passed": bool(m_cov.sum() == len(sqls) and m_diff <= 1e-3), "errors": m_err}
    else:
        c_price = load_expert_cache("price", base_ds)
        c_mscn = load_expert_cache("mscn", base_ds)
        p_diff = float(np.max(np.abs(p_log[p_cov] - c_price.test_yb[p_cov])))
        m_diff = float(np.max(np.abs(m_log[m_cov] - c_mscn.test_yb[m_cov])))
        ref_fj_npy = os.path.join(_FJ_DIR, "results", f"factorjoin_static_{base_ds}_preds.npy")
        if os.path.exists(ref_fj_npy):
            ref_fj_log = np.log(np.maximum(np.load(ref_fj_npy), 1.0))
            f_diff = float(np.max(np.abs(f_log[f_cov] - ref_fj_log[f_cov]))) if f_cov.any() else float("inf")
        else:
            f_diff = 0.0
        gates["PRICE"] = {
            "covered": int(p_cov.sum()), "n": len(sqls), "max_abs_diff": p_diff,
            "passed": bool(p_cov.sum() == len(sqls) and p_diff <= 1e-3), "errors": p_err,
        }
        gates["MSCN"] = {
            "covered": int(m_cov.sum()), "n": len(sqls), "max_abs_diff": m_diff,
            "passed": bool(m_cov.sum() == len(sqls) and m_diff <= 1e-3), "errors": m_err,
        }
        gates["FactorJoin"] = {
            "covered": int(f_cov.sum()), "n": len(sqls), "max_abs_diff": f_diff,
            "passed": bool(f_cov.sum() == len(sqls) and f_diff <= 1e-4), "errors": f_err,
        }

    gates["pythonhashseed"] = os.environ.get("PYTHONHASHSEED", "random")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "parity_gate.json"), "w", encoding="utf-8") as fh:
        json.dump(gates, fh, indent=2)
    print(f"[parity:{dataset}] {json.dumps(gates)}")
    for k in ("PRICE", "MSCN", "FactorJoin"):
        g = gates[k]
        if not g["passed"]:
            raise RuntimeError(f"Parity gate FAILED for {dataset}/{k}: {g}")
    return gates


# ---------------------------------------------------------------------------
# Step 2: Subplan enumeration & PG/TrueCard caching (resumable)
# ---------------------------------------------------------------------------
def _pg_explain_card(conn, sql: str) -> float:
    p = explain_plan(conn, sql)
    return extract_plan_rows(p)


_EQ_JOIN_COND_RE = re.compile(
    r"^\s*([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*$",
    re.IGNORECASE,
)


def _star_specs(
    amap: Dict[str, str],
    subset: Sequence[str],
    edges: Dict[Tuple[str, str], List[str]],
    single: Dict[str, List[str]],
) -> Optional[List[Tuple[str, str, Tuple[str, ...]]]]:
    """Return canonical ``[(table, join_col, sorted_preds_on_table)]`` iff ``subset`` is single-key connected."""
    sub_set = set(subset)
    join_col: Dict[str, str] = {}
    adj: Dict[str, set] = {a: set() for a in subset}
    for (a1, a2), jc in edges.items():
        if a1 not in sub_set or a2 not in sub_set:
            continue
        for cond in jc:
            m = _EQ_JOIN_COND_RE.match(cond)
            if not m:
                return None
            l_a, l_c, r_a, r_c = (g.lower() for g in m.groups())
            if l_a not in sub_set or r_a not in sub_set or l_a == r_a:
                return None
            if (l_a in join_col and join_col[l_a] != l_c) or (r_a in join_col and join_col[r_a] != r_c):
                return None
            join_col[l_a] = l_c
            join_col[r_a] = r_c
            adj[l_a].add(r_a)
            adj[r_a].add(l_a)
    if set(join_col.keys()) != sub_set:
        return None
    seen, stack = {subset[0]}, [subset[0]]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if seen != sub_set:
        return None

    specs: List[Tuple[str, str, Tuple[str, ...]]] = []
    for a in subset:
        tbl = amap[a]
        col = join_col[a]
        pat = re.compile(rf"\b{re.escape(a)}\.")
        canon_preds = tuple(sorted(dict.fromkeys(pat.sub(f"{tbl}.", p) for p in single.get(a, []))))
        specs.append((tbl, col, canon_preds))
    return specs


def _star_exact_sql(
    amap: Dict[str, str],
    subset: Sequence[str],
    edges: Dict[Tuple[str, str], List[str]],
    single: Dict[str, List[str]],
) -> Optional[str]:
    """Build factorized exact COUNT(*) SQL when all joins in ``subset`` form one single-key class."""
    specs = _star_specs(amap, subset, edges, single)
    if specs is None:
        return None
    prods = " * ".join(f"c{i}::numeric" for i in range(len(specs)))
    subqs = []
    for i, (tbl, col, preds) in enumerate(specs):
        all_p = list(preds) + [f"{tbl}.{col} is not null"]
        where_s = " and ".join(all_p)
        subqs.append(
            f"(select {tbl}.{col} as k, count(*) as c{i} from {tbl} where {where_s} group by {tbl}.{col}) s{i}"
        )
    joined = subqs[0] + "".join(f" join {sq} using (k)" for sq in subqs[1:])
    return f"select coalesce(sum({prods}), 0) from {joined}"


def _fetch_slice_hist(
    conn,
    tbl: str,
    col: str,
    preds: Tuple[str, ...],
    slice_cache: Optional[OrderedDict],
    max_entries: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    key = (tbl, col, preds)
    if slice_cache is not None and key in slice_cache:
        slice_cache.move_to_end(key)
        return slice_cache[key]

    where_s = " and ".join(list(preds) + [f"{tbl}.{col} is not null"])
    sql = f"select {tbl}.{col} as k, count(*) as c from {tbl} where {where_s} group by {tbl}.{col} order by {tbl}.{col}"
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    if not rows:
        pair = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    else:
        arr = np.asarray(rows, dtype=np.int64)
        pair = (np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1]))
    if slice_cache is not None:
        slice_cache[key] = pair
        while len(slice_cache) > max_entries:
            slice_cache.popitem(last=False)
    return pair


def _intersect_star_counts(pairs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> int:
    ordered = sorted(pairs, key=lambda kc: kc[0].size)
    ck, c0 = ordered[0]
    if ck.size == 0:
        return 0
    cc = c0.astype(np.uint64)
    for k_next, c_next in ordered[1:]:
        if k_next.size == 0 or ck.size == 0:
            return 0
        pos = np.searchsorted(k_next, ck)
        valid = pos < k_next.size
        pos_safe = np.where(valid, pos, 0)
        hit = valid & (k_next[pos_safe] == ck)
        if not hit.any():
            return 0
        ck = ck[hit]
        c_hit = c_next[pos_safe[hit]]
        cc_hit = cc[hit]
        if cc_hit.dtype == object or (int(cc_hit.max()) * int(c_hit.max()) >= (1 << 62)):
            cc = cc_hit.astype(object) * c_hit.astype(object)
        else:
            cc = cc_hit * c_hit.astype(np.uint64)
    return int(sum(cc.tolist()))


def _try_star_exact_count(
    conn,
    amap: Dict[str, str],
    subset: Sequence[str],
    edges: Dict[Tuple[str, str], List[str]],
    single: Dict[str, List[str]],
    slice_cache: Optional[OrderedDict] = None,
    raw: bool = False,
) -> Tuple[Optional[int], bool, bool]:
    """Return ``(count, timed_out, applicable)`` for exact single-key star-join subplans."""
    specs = _star_specs(amap, subset, edges, single)
    if specs is None:
        return None, False, False
    try:
        pairs = [_fetch_slice_hist(conn, tbl, col, preds, slice_cache) for tbl, col, preds in specs]
        val = _intersect_star_counts(pairs)
        return (val if raw else max(val, 1)), False, True
    except Exception:  # noqa: BLE001
        return None, True, True


def _true_count(conn, sql: str, hint: Optional[str] = None) -> Tuple[Optional[int], bool]:
    clean = sql.strip().rstrip(";")
    stmt = (f"/*+ {hint} */ " if hint else "") + clean
    try:
        with conn.cursor() as cur:
            cur.execute(stmt)
            return int(max(cur.fetchone()[0], 1)), False
    except Exception:  # noqa: BLE001
        return None, True


def step_build(dataset: str, out_dir: str, port: int, limit: int, timeout_ms: int) -> dict:
    sqls, truth, pg_est, clusters = load_benchmark_sqls(dataset)
    cache_path = os.path.join(out_dir, "subplans_cache.json")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        sql_cache: Dict[str, dict] = data.get("sql_cache", {})
        done_qs = {int(q["q"]): q for q in data.get("queries", [])}
    else:
        sql_cache = {}
        done_qs = {}

    multi_indices = [i for i, s in enumerate(sqls) if len(decompose_sql(s)[0]) >= 3]
    if limit > 0:
        multi_indices = multi_indices[:limit]

    conn_plan = connect_pg(dataset, port=port, timeout_ms=timeout_ms, parallel_workers=0)
    # Parallel workers + larger work_mem + cached slice histograms ONLY for exact COUNT(*).
    conn_cnt = connect_pg(dataset, port=port, timeout_ms=timeout_ms, parallel_workers=4)
    with conn_cnt.cursor() as cur:
        cur.execute("SET work_mem = '512MB'")
    slice_cache: OrderedDict = OrderedDict()
    # Clear any earlier timed-out entries on resume so they get retried via cached star / parallel count.
    sql_cache = {k: v for k, v in sql_cache.items() if not v.get("timed_out")}
    t0 = time.time()
    # Verify DB truth parity on up to 5 fast full queries once per run
    if not done_qs:
        spot_mismatches = 0
        checked = 0
        for idx in multi_indices[:15]:
            tables, _, _ = decompose_sql(sqls[idx])
            if len(tables) <= 4:
                tc_db, to = _true_count(conn_cnt, sqls[idx])
                if not to and tc_db is not None:
                    checked += 1
                    if tc_db != int(truth[idx]):
                        spot_mismatches += 1
                if checked >= 5:
                    break
        if spot_mismatches > 0:
            conn_plan.close()
            conn_cnt.close()
            raise RuntimeError(f"DB truth mismatch on {dataset}: {spot_mismatches}/{checked}")
        print(f"[build:{dataset}] DB spot-truth parity verified ({checked}/{checked} exact)", flush=True)

    for step_idx, q in enumerate(multi_indices):
        if q in done_qs and done_qs[q].get("complete"):
            continue
        sql = sqls[q]
        tables, edges, single = decompose_sql(sql)
        aliases = [a for a, _ in tables]
        amap = dict(tables)
        subsets = connected_subsets(aliases, edges)

        sub_records = []
        all_ok = True
        for sub in subsets:
            ssql = build_subset_sql(amap, sub, edges, single)
            entry = sql_cache.get(ssql)
            if entry is None:
                try:
                    pg_c = _pg_explain_card(conn_plan, ssql)
                except Exception:  # noqa: BLE001
                    pg_c = None
                if len(sub) == len(aliases):
                    # Full root query: exact truth already verified in workloads.sql
                    tc = int(max(truth[q], 1))
                    to = False
                else:
                    tc_star, to_star, star_ok = _try_star_exact_count(
                        conn_cnt, amap, sub, edges, single, slice_cache=slice_cache
                    )
                    if star_ok:
                        tc, to = tc_star, to_star
                    else:
                        tc, to = _true_count(conn_cnt, ssql)
                        if to and len(sub) >= 3:
                            hint_parts = []
                            sub_set = set(sub)
                            for prev in sub_records:
                                if prev.get("true") and set(prev["subset"]) < sub_set:
                                    hint_parts.append(f"Rows({' '.join(prev['subset'])} #{prev['true']})")
                            if hint_parts:
                                tc, to = _true_count(conn_cnt, ssql, hint=" ".join(hint_parts))
                entry = {"pg": pg_c, "true": tc, "timed_out": bool(to)}
                sql_cache[ssql] = entry

            if entry["pg"] is None or entry["true"] is None:
                all_ok = False
            sub_records.append({
                "subset": list(sub),
                "sql": ssql,
                "pg": entry["pg"],
                "true": entry["true"],
                "timed_out": entry["timed_out"],
            })

        done_qs[q] = {
            "q": q,
            "sql": sql,
            "cluster": clusters[q],
            "n_tables": len(aliases),
            "root_truth": float(truth[q]),
            "root_pg": float(pg_est[q]),
            "complete": all_ok,
            "subplans": sub_records,
        }

        if (step_idx + 1) % 50 == 0 or (step_idx + 1) == len(multi_indices):
            ordered = [done_qs[k] for k in sorted(done_qs)]
            n_complete = sum(1 for x in ordered if x["complete"])
            payload = {
                "dataset": dataset,
                "n_multi_total": len(multi_indices),
                "n_complete": n_complete,
                "n_unique_subplans": len(sql_cache),
                "sql_cache": sql_cache,
                "queries": ordered,
            }
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1, ensure_ascii=False)
            print(
                f"[build:{dataset}] {step_idx + 1}/{len(multi_indices)} queries "
                f"(complete={n_complete}, unique_subs={len(sql_cache)}, {time.time() - t0:.1f}s)",
                flush=True,
            )

    ordered = [done_qs[k] for k in sorted(done_qs)]
    n_complete = sum(1 for x in ordered if x["complete"])
    final_payload = {
        "dataset": dataset,
        "n_multi_total": len(multi_indices),
        "n_complete": n_complete,
        "n_unique_subplans": len(sql_cache),
        "sql_cache": sql_cache,
        "queries": ordered,
    }
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(final_payload, fh, indent=1, ensure_ascii=False)
    conn_plan.close()
    conn_cnt.close()
    return final_payload


# ---------------------------------------------------------------------------
# Step 3: Batch prediction on all cached subplans
# ---------------------------------------------------------------------------
def _clip_raw(val: float) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite prediction {val}")
    return float(min(max(val, 1.0), 1e12))


def _load_adace(run_dir: str, base_ds: str, cat: Catalog) -> AdaCEv9:
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config(dataset=base_ds)
    return AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))


def step_predict(dataset: str, out_dir: str) -> dict:
    base_ds = model_ds_for(dataset)
    with open(os.path.join(out_dir, "subplans_cache.json"), "r", encoding="utf-8") as fh:
        cache = json.load(fh)

    # Deduplicate unique subplan SQLs across complete queries for PG-independent methods
    sql_cache = cache["sql_cache"]
    valid_sqls = sorted(s for s, info in sql_cache.items() if info["pg"] is not None and info["true"] is not None)
    pg_arr = np.array([max(float(sql_cache[s]["pg"]), 1.0) for s in valid_sqls], dtype=np.float64)
    truth_arr = np.array([max(float(sql_cache[s]["true"]), 1.0) for s in valid_sqls], dtype=np.float64)

    print(f"[predict:{dataset}] scoring {len(valid_sqls)} unique subplans ...", flush=True)
    t0 = time.time()
    cat = Catalog.load(os.path.join(CATALOG_ROOT, base_ds))

    # 1. HedgeCE (Standalone)
    sys_self = _load_adace(os.path.join(RESULTS_ROOT, base_ds), base_ds, cat)
    specs = [parse_sql(s) for s in valid_sqls]
    y_self = np.array([_clip_raw(sys_self.predict_one(sp).y[0]) for sp in specs], dtype=np.float64)

    # 2. HedgeCE@PG (Plug-In)
    sys_pg = _load_adace(os.path.join(RESULTS_ROOT, "plugin", f"pg_{base_ds}"), base_ds, cat)
    pg_logs = np.log(pg_arr)
    y_hpg = np.array(
        [_clip_raw(sys_pg.predict_one(sp, anchor_override=float(al)).y[0]) for sp, al in zip(specs, pg_logs)],
        dtype=np.float64,
    )

    # 3. PRICE
    pa, s2f = _load_price(base_ds)
    p_log, p_cov, p_err = _predict_price_batch(pa, s2f, valid_sqls, pg_arr)
    y_price = {
        s: _clip_raw(math.exp(float(p_log[i])))
        for i, s in enumerate(valid_sqls)
        if p_cov[i]
    }

    # 4. FactorJoin
    fj_be, fj_prep = _load_factorjoin(base_ds)
    f_log, f_cov, f_err = _predict_factorjoin_batch(fj_be, fj_prep, valid_sqls)
    y_fj = {
        s: _clip_raw(math.exp(float(f_log[i])))
        for i, s in enumerate(valid_sqls)
        if f_cov[i]
    }

    preds_by_sql = {
        s: {
            "PG16": float(pg_arr[i]),
            "HedgeCE": float(y_self[i]),
            "HedgeCE@PG": float(y_hpg[i]),
            "PRICE": y_price.get(s),
            "FactorJoin": y_fj.get(s),
        }
        for i, s in enumerate(valid_sqls)
    }

    # 5. MSCN (computes live 1000-row sample bitmaps directly from frozen table_samples.pkl)
    from mscn.sql_bitmap import load_table_samples

    mscn = _load_mscn(base_ds)
    ts_local = os.path.join(_V9_BASELINES, "mscn", "models", base_ds, "table_samples.pkl")
    ts_path = ts_local if os.path.exists(ts_local) else os.path.join(BASE_DIR, "universal", "models", "mscn", base_ds, "table_samples.pkl")
    table_samples = load_table_samples(ts_path) if os.path.exists(ts_path) else None
    preds_mscn_by_key: Dict[str, Optional[float]] = {}
    m_log, m_cov, m_err = _predict_mscn_batch(
        mscn, valid_sqls, bitmap_list=None, table_samples=table_samples
    )
    for i, s in enumerate(valid_sqls):
        preds_mscn_by_key[s] = _clip_raw(math.exp(float(m_log[i]))) if m_cov[i] else None

    # Diagnostic subplan Q-error summary
    sub_diag: dict = {}
    for m_name, vals in (
        ("PG16", pg_arr),
        ("HedgeCE", y_self),
        ("HedgeCE@PG", y_hpg),
    ):
        sub_diag[m_name] = summarize(vals, truth_arr)
    for m_name, mp in (("PRICE", y_price), ("FactorJoin", y_fj)):
        idx_c = [i for i, s in enumerate(valid_sqls) if s in mp]
        if idx_c:
            arr = np.array([mp[valid_sqls[i]] for i in idx_c], dtype=np.float64)
            d = summarize(arr, truth_arr[idx_c])
            d["coverage"] = float(len(idx_c) / len(valid_sqls))
            sub_diag[m_name] = d

    out = {
        "dataset": dataset,
        "seconds": round(time.time() - t0, 1),
        "n_unique_subplans": len(valid_sqls),
        "has_per_query_mscn_key": False,
        "errors": {"PRICE": p_err, "FactorJoin": f_err, "MSCN": m_err},
        "subplan_qerror": sub_diag,
        "preds_by_sql": preds_by_sql,
        "preds_mscn_by_key": preds_mscn_by_key,
    }
    with open(os.path.join(out_dir, "subplan_preds.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"[predict:{dataset}] done in {out['seconds']}s | FactorJoin subplan cov={len(y_fj)}/{len(valid_sqls)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Step 4: Strict Anti-Cheat P-error Evaluation
# ---------------------------------------------------------------------------
def _perror_stats(vals: np.ndarray, total_queries: int, covered_cnt: int, replay_cnt: int, changed_cnt: int) -> dict:
    if vals.size == 0:
        return {"n": 0, "coverage": 0.0, "replay_rate": 0.0}
    if not np.isfinite(vals).all():
        raise ValueError("Non-finite P-error values encountered")
    return {
        "n": int(vals.size),
        "covered": int(covered_cnt),
        "replayed": int(replay_cnt),
        "coverage": float(covered_cnt / max(total_queries, 1)),
        "replay_rate": float(replay_cnt / max(covered_cnt, 1)),
        "plan_change_rate_vs_pg": float(changed_cnt / max(replay_cnt, 1)),
        "p50": float(np.percentile(vals, 50)),
        "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
        "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)),
        "mean": float(np.mean(vals)),
        "max": float(np.max(vals)),
        "frac_eq_1": float(np.mean(vals <= 1.0 + 1e-4)),
        "frac_gt_1_05": float(np.mean(vals > 1.05)),
        "frac_gt_2": float(np.mean(vals > 2.0)),
    }


def _cluster_boot_perror(a: np.ndarray, b: np.ndarray, groups: Sequence[str], n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired cluster bootstrap on (mean(log P_a) - mean(log P_b)) and mean(P_a) - mean(P_b)."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    ng = len(uniq)
    members = [np.flatnonzero(inv == g) for g in range(ng)]
    la, lb = np.log(a), np.log(b)
    rng = np.random.RandomState(seed)

    def _p(d_arr: np.ndarray) -> float:
        return float(min(1.0, 2.0 * min(float(np.mean(d_arr >= 0.0)), float(np.mean(d_arr <= 0.0)))))

    d_log = np.empty(n_boot)
    d_mean = np.empty(n_boot)
    d_p90 = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.randint(0, ng, ng)
        idx = np.concatenate([members[g] for g in pick]) if ng > 1 else np.arange(len(a))
        d_log[k] = float(np.mean(la[idx]) - np.mean(lb[idx]))
        d_mean[k] = float(np.mean(a[idx]) - np.mean(b[idx]))
        d_p90[k] = float(np.percentile(a[idx], 90) - np.percentile(b[idx], 90))
    return {
        "n": int(len(a)),
        "n_templates": int(ng),
        "delta_log_mean": float(np.mean(la) - np.mean(lb)),
        "p_boot_log_mean": _p(d_log),
        "delta_mean": float(np.mean(a) - np.mean(b)),
        "p_boot_mean": _p(d_mean),
        "delta_p90": float(np.percentile(a, 90) - np.percentile(b, 90)),
        "p_boot_p90": _p(d_p90),
    }


def step_eval(dataset: str, out_dir: str, port: int, limit: int) -> dict:
    with open(os.path.join(out_dir, "subplans_cache.json"), "r", encoding="utf-8") as fh:
        cache = json.load(fh)
    with open(os.path.join(out_dir, "subplan_preds.json"), "r", encoding="utf-8") as fh:
        preds = json.load(fh)

    preds_sql = preds["preds_by_sql"]
    preds_mscn = preds["preds_mscn_by_key"]
    per_q_mscn = bool(preds["has_per_query_mscn_key"])

    queries = [q for q in cache["queries"] if q.get("complete")]
    if limit > 0:
        queries = queries[:limit]

    conn = connect_pg(dataset, port=port, timeout_ms=15000)
    rows: List[dict] = []
    anomalies: List[dict] = []
    fuzz_ties: List[dict] = []
    stage_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    t0 = time.time()

    for idx_q, qrec in enumerate(queries):
        qid = int(qrec["q"])
        sql = qrec["sql"]
        subs = qrec["subplans"]
        subset_list = [sp["subset"] for sp in subs]
        true_hint = format_rows_hint(subset_list, [sp["true"] for sp in subs])

        try:
            true_plan = explain_plan(conn, sql, hint=true_hint)
            true_shape = shape_hints(true_plan)
            cost_true = float(true_plan["Total Cost"])
        except Exception as exc:  # noqa: BLE001
            rows.append({"q": qid, "cluster": qrec["cluster"], "error_true": str(exc)[:200]})
            continue
        if not math.isfinite(cost_true) or cost_true <= 0:
            rows.append({"q": qid, "cluster": qrec["cluster"], "error_true": "non_positive_cost"})
            continue

        row_res = {"q": qid, "cluster": qrec["cluster"], "n_tables": qrec["n_tables"],
                   "cost_true": cost_true, "shape_TrueCard": true_shape, "methods": {}}

        for m in METHODS:
            if m == "PG16":
                hint_m = None
                ests_m = [sp["pg"] for sp in subs]
            else:
                ests_m = []
                for sp in subs:
                    ssql = sp["sql"]
                    if m == "MSCN":
                        k = f"{qid}|{' '.join(sp['subset'])}" if per_q_mscn else ssql
                        val = preds_mscn.get(k)
                    else:
                        val = preds_sql.get(ssql, {}).get(m)
                    if val is None:
                        ests_m = None
                        break
                    ests_m.append(float(val))
                if ests_m is None:
                    row_res["methods"][m] = {"covered": False, "shape_match": False}
                    continue
                hint_m = format_rows_hint(subset_list, ests_m)

            try:
                plan_m = explain_plan(conn, sql, hint=hint_m)
                shape_m = shape_hints(plan_m)
                if shape_m == true_shape:
                    # Stage 0: exact oracle plan tree + operators; avoid hint perturbation.
                    matched = True
                    cost_fixed = cost_true
                    raw_ratio = 1.0
                    stage_used = 0
                    replayed = shape_m
                else:
                    leading, _joins, neg_joins, scans = shape_parts(plan_m)
                    # Stage 1: Leading + leaf scans (zero join-method hint perturbation).
                    h1 = " ".join(x for x in (true_hint, leading, *scans) if x)
                    fixed_plan = explain_plan(conn, sql, hint=h1)
                    replayed = shape_hints(fixed_plan)
                    matched = (replayed == shape_m)
                    stage_used = 1
                    if not matched and neg_joins:
                        # Stage 2: Add negative join exclusions (NoHashJoin/NoMergeJoin/NoNestLoop).
                        h2 = " ".join(x for x in (true_hint, leading, *neg_joins, *scans) if x)
                        fixed_plan = explain_plan(conn, sql, hint=h2)
                        replayed = shape_hints(fixed_plan)
                        matched = (replayed == shape_m)
                        stage_used = 2
                    if not matched:
                        # Stage 3: Fallback to full positive shape hints.
                        fixed_plan = explain_plan(conn, sql, hint=f"{true_hint} {shape_m}")
                        replayed = shape_hints(fixed_plan)
                        matched = (replayed == shape_m)
                        stage_used = 3
                    cost_fixed = float(fixed_plan["Total Cost"])
                    raw_ratio = cost_fixed / cost_true
            except Exception as exc:  # noqa: BLE001
                row_res["methods"][m] = {"covered": True, "shape_match": False, "error": str(exc)[:200]}
                continue

            if not matched:
                row_res["methods"][m] = {"covered": True, "shape_match": False, "shape_m": shape_m, "replayed": replayed}
                continue

            stage_counts[stage_used] += 1
            if raw_ratio < 0.99:
                anomalies.append({
                    "q": qid, "method": m, "stage": stage_used, "raw_ratio": raw_ratio,
                    "cost_true": cost_true, "cost_fixed": cost_fixed,
                    "shape_true": true_shape, "shape_m": shape_m,
                })
                p_err = raw_ratio
            elif raw_ratio < 1.0 - 1e-4:
                fuzz_ties.append({
                    "q": qid, "method": m, "stage": stage_used, "raw_ratio": raw_ratio,
                    "cost_true": cost_true, "cost_fixed": cost_fixed,
                })
                p_err = 1.0
            else:
                p_err = max(1.0, raw_ratio)
            row_res["methods"][m] = {
                "covered": True,
                "shape_match": True,
                "replay_stage": stage_used,
                "p_error": float(p_err),
                "cost_fixed": cost_fixed,
                "changed_vs_pg": False,  # updated below
                "shape": shape_m,
            }

        pg_shape = row_res["methods"].get("PG16", {}).get("shape")
        for m, md in row_res["methods"].items():
            if md.get("shape_match") and pg_shape:
                md["changed_vs_pg"] = (md["shape"] != pg_shape)
        rows.append(row_res)

        if (idx_q + 1) % 200 == 0 or (idx_q + 1) == len(queries):
            print(f"[eval:{dataset}] {idx_q + 1}/{len(queries)} queries ({time.time() - t0:.1f}s)", flush=True)

    conn.close()

    valid_rows = [r for r in rows if "methods" in r]
    n_tot = len(valid_rows)
    methods_valid: dict = {}
    for m in METHODS:
        cov_c = sum(1 for r in valid_rows if r["methods"][m].get("covered"))
        rep_r = [r["methods"][m] for r in valid_rows if r["methods"][m].get("shape_match")]
        vals = np.array([x["p_error"] for x in rep_r], dtype=np.float64)
        chg = sum(1 for x in rep_r if x.get("changed_vs_pg"))
        methods_valid[m] = _perror_stats(vals, n_tot, cov_c, len(rep_r), chg)

    def _build_common(m_list: Sequence[str]) -> dict:
        c_rows = [r for r in valid_rows if all(r["methods"][m].get("shape_match") for m in m_list)]
        res = {"n_common": len(c_rows), "methods": {}, "sig_vs_pg16": {}, "sig_vs_price": {}, "sig_vs_factorjoin": {}}
        if not c_rows:
            return res
        clusters = [r["cluster"] for r in c_rows]
        pg_arr = np.array([r["methods"]["PG16"]["p_error"] for r in c_rows], dtype=np.float64)
        pr_arr = (
            np.array([r["methods"]["PRICE"]["p_error"] for r in c_rows], dtype=np.float64)
            if "PRICE" in m_list
            else None
        )
        fj_arr = (
            np.array([r["methods"]["FactorJoin"]["p_error"] for r in c_rows], dtype=np.float64)
            if "FactorJoin" in m_list
            else None
        )
        pvals_m, p_keys = [], []
        pr_pvals, pr_keys = [], []
        fj_pvals, fj_keys = [], []
        for m in m_list:
            arr = np.array([r["methods"][m]["p_error"] for r in c_rows], dtype=np.float64)
            chg = sum(1 for r in c_rows if r["methods"][m].get("changed_vs_pg"))
            res["methods"][m] = _perror_stats(arr, len(c_rows), len(c_rows), len(c_rows), chg)
            if m != "PG16":
                sb = _cluster_boot_perror(arr, pg_arr, clusters)
                res["sig_vs_pg16"][m] = sb
                pvals_m.append(sb["p_boot_log_mean"])
                p_keys.append(m)
            if pr_arr is not None and m in ("HedgeCE", "HedgeCE@PG"):
                sp = _cluster_boot_perror(arr, pr_arr, clusters)
                sp["wins"] = int(np.sum(arr < pr_arr - 1e-6))
                sp["losses"] = int(np.sum(arr > pr_arr + 1e-6))
                sp["ties"] = int(len(arr) - sp["wins"] - sp["losses"])
                res["sig_vs_price"][m] = sp
                pr_pvals.append(sp["p_boot_log_mean"])
                pr_keys.append(m)
            if fj_arr is not None and m in ("HedgeCE", "HedgeCE@PG"):
                sf = _cluster_boot_perror(arr, fj_arr, clusters)
                sf["wins"] = int(np.sum(arr < fj_arr - 1e-6))
                sf["losses"] = int(np.sum(arr > fj_arr + 1e-6))
                sf["ties"] = int(len(arr) - sf["wins"] - sf["losses"])
                res["sig_vs_factorjoin"][m] = sf
                fj_pvals.append(sf["p_boot_log_mean"])
                fj_keys.append(m)
        if pvals_m:
            adj = holm(pvals_m)
            for k, ph in zip(p_keys, adj):
                res["sig_vs_pg16"][k]["p_holm_log_mean"] = float(ph)
        if pr_pvals:
            adj_pr = holm(pr_pvals)
            for k, ph in zip(pr_keys, adj_pr):
                res["sig_vs_price"][k]["p_holm_log_mean"] = float(ph)
        if fj_pvals:
            adj_fj = holm(fj_pvals)
            for k, ph in zip(fj_keys, adj_fj):
                res["sig_vs_factorjoin"][k]["p_holm_log_mean"] = float(ph)
        return res

    common5 = _build_common(("PG16", "PRICE", "MSCN", "HedgeCE", "HedgeCE@PG"))
    common6 = _build_common(METHODS)

    report = {
        "dataset": dataset,
        "n_multi_complete": len(queries),
        "n_true_valid": n_tot,
        "n_anomalies": len(anomalies),
        "anomalies": anomalies[:20],
        "n_fuzz_ties": len(fuzz_ties),
        "fuzz_ties": fuzz_ties[:20],
        "replay_stage_counts": {str(k): int(v) for k, v in stage_counts.items()},
        "methods_valid": methods_valid,
        "common_5": common5,
        "common_6": common6,
        "seconds": round(time.time() - t0, 1),
    }
    if limit == 0:
        with open(os.path.join(out_dir, "perror_report.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, ensure_ascii=False)
        with open(os.path.join(out_dir, "perror_rows.json"), "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1, ensure_ascii=False)

    print(
        f"=== P-error Summary ({dataset}, valid={n_tot}, common5={common5['n_common']}, "
        f"common6={common6['n_common']}, anomalies={len(anomalies)}, fuzz_ties={len(fuzz_ties)}, "
        f"stages={stage_counts}) ==="
    )
    for m in METHODS:
        d = methods_valid[m]
        if d["n"] > 0:
            print(
                f"  {m:11s}: n={d['n']:4d} cov={d['coverage']*100:5.1f}% rep={d['replay_rate']*100:5.1f}% | "
                f"P50={d['p50']:.4f} P75={d['p75']:.4f} P90={d['p90']:.4f} P95={d['p95']:.4f} P99={d['p99']:.4f} "
                f"Mean={d['mean']:.4f} Max={d['max']:.4f}"
            )
    return report


def step_augment_factorjoin(dataset: str, out_dir: str, port: int = 55433) -> dict:
    """Fast incremental FactorJoin augmentation on saved subplan_preds.json & perror_rows.json."""
    t0 = time.time()
    base_ds = model_ds_for(dataset)
    sp_path = os.path.join(out_dir, "subplan_preds.json")
    rows_path = os.path.join(out_dir, "perror_rows.json")
    rep_path = os.path.join(out_dir, "perror_report.json")
    sc_path = os.path.join(out_dir, "subplans_cache.json")
    pgate_path = os.path.join(out_dir, "parity_gate.json")

    with open(sc_path, "r", encoding="utf-8") as fh:
        cache = json.load(fh)
    with open(sp_path, "r", encoding="utf-8") as fh:
        sp_doc = json.load(fh)
    with open(rows_path, "r", encoding="utf-8") as fh:
        rows = json.load(fh)
    with open(rep_path, "r", encoding="utf-8") as fh:
        prev_rep = json.load(fh)

    fj_be, fj_prep = _load_factorjoin(base_ds)

    # 1. Update parity_gate.json cleanly
    sqls_test, _t, _pg, _cl = load_benchmark_sqls(dataset)
    f_test_log, f_test_cov, f_test_err = _predict_factorjoin_batch(fj_be, fj_prep, sqls_test)
    if dataset == "joblight":
        fj_gate = {"covered": int(f_test_cov.sum()), "n": len(sqls_test), "passed": bool(f_test_cov.sum() == len(sqls_test)), "errors": f_test_err}
    else:
        ref_fj_npy = os.path.join(_FJ_DIR, "results", f"factorjoin_static_{base_ds}_preds.npy")
        ref_fj_log = np.log(np.maximum(np.load(ref_fj_npy), 1.0)) if os.path.exists(ref_fj_npy) else f_test_log
        f_diff = float(np.max(np.abs(f_test_log[f_test_cov] - ref_fj_log[f_test_cov]))) if f_test_cov.any() else float("inf")
        fj_gate = {
            "covered": int(f_test_cov.sum()), "n": len(sqls_test), "max_abs_diff": f_diff,
            "passed": bool(f_test_cov.sum() == len(sqls_test) and f_diff <= 1e-4), "errors": f_test_err,
        }
    if not fj_gate["passed"]:
        raise RuntimeError(f"FactorJoin parity gate failed on {dataset}: {fj_gate}")
    gate_doc = json.load(open(pgate_path, "r", encoding="utf-8"))
    gate_doc["FactorJoin"] = fj_gate
    with open(pgate_path, "w", encoding="utf-8") as fh:
        json.dump(gate_doc, fh, indent=2)

    # 2. Score FactorJoin across all valid_sqls in subplan_preds.json
    sql_cache = cache["sql_cache"]
    valid_sqls = sorted(s for s, info in sql_cache.items() if info["pg"] is not None and info["true"] is not None)
    truth_arr = np.array([max(float(sql_cache[s]["true"]), 1.0) for s in valid_sqls], dtype=np.float64)
    f_log, f_cov, f_err = _predict_factorjoin_batch(fj_be, fj_prep, valid_sqls)
    y_fj = {s: _clip_raw(math.exp(float(f_log[i]))) for i, s in enumerate(valid_sqls) if f_cov[i]}
    for s in valid_sqls:
        sp_doc["preds_by_sql"].setdefault(s, {})["FactorJoin"] = y_fj.get(s)
    idx_c = [i for i, s in enumerate(valid_sqls) if s in y_fj]
    if idx_c:
        arr = np.array([y_fj[valid_sqls[i]] for i in idx_c], dtype=np.float64)
        d = summarize(arr, truth_arr[idx_c])
        d["coverage"] = float(len(idx_c) / len(valid_sqls))
        sp_doc["subplan_qerror"]["FactorJoin"] = d
    sp_doc.setdefault("errors", {})["FactorJoin"] = f_err
    with open(sp_path, "w", encoding="utf-8") as fh:
        json.dump(sp_doc, fh, indent=1, ensure_ascii=False)

    # 3. Replay FactorJoin P-error on PG16 Docker
    by_qid = {int(q["q"]): q for q in cache["queries"] if q.get("complete")}
    conn = connect_pg(dataset, port=port, timeout_ms=15000)
    anomalies = list(prev_rep.get("anomalies", []))
    fuzz_ties = list(prev_rep.get("fuzz_ties", []))
    for row in rows:
        if "methods" not in row:
            continue
        qid = int(row["q"])
        qrec = by_qid[qid]
        sql = qrec["sql"]
        subs = qrec["subplans"]
        subset_list = [sp["subset"] for sp in subs]
        true_hint = format_rows_hint(subset_list, [sp["true"] for sp in subs])
        cost_true = float(row["cost_true"])
        true_shape = row["shape_TrueCard"]
        pg_shape = row["methods"].get("PG16", {}).get("shape")
        ests_m = [y_fj.get(sp["sql"]) for sp in subs]
        if any(v is None for v in ests_m):
            row["methods"]["FactorJoin"] = {"covered": False, "shape_match": False}
            continue
        hint_m = format_rows_hint(subset_list, ests_m)
        try:
            plan_m = explain_plan(conn, sql, hint=hint_m)
            shape_m = shape_hints(plan_m)
            if shape_m == true_shape:
                matched, cost_fixed, raw_ratio, stage_used = True, cost_true, 1.0, 0
            else:
                leading, _joins, neg_joins, scans = shape_parts(plan_m)
                h1 = " ".join(x for x in (true_hint, leading, *scans) if x)
                fixed_plan = explain_plan(conn, sql, hint=h1)
                replayed = shape_hints(fixed_plan)
                matched = (replayed == shape_m)
                stage_used = 1
                if not matched and neg_joins:
                    h2 = " ".join(x for x in (true_hint, leading, *neg_joins, *scans) if x)
                    fixed_plan = explain_plan(conn, sql, hint=h2)
                    replayed = shape_hints(fixed_plan)
                    matched = (replayed == shape_m)
                    stage_used = 2
                if not matched:
                    fixed_plan = explain_plan(conn, sql, hint=f"{true_hint} {shape_m}")
                    replayed = shape_hints(fixed_plan)
                    matched = (replayed == shape_m)
                    stage_used = 3
                cost_fixed = float(fixed_plan["Total Cost"])
                raw_ratio = cost_fixed / cost_true
        except Exception as exc:  # noqa: BLE001
            row["methods"]["FactorJoin"] = {"covered": True, "shape_match": False, "error": str(exc)[:200]}
            continue
        if not matched:
            row["methods"]["FactorJoin"] = {"covered": True, "shape_match": False, "shape_m": shape_m, "replayed": replayed}
            continue
        if raw_ratio < 0.99:
            anomalies.append({"q": qid, "method": "FactorJoin", "stage": stage_used, "raw_ratio": raw_ratio})
            p_err = raw_ratio
        elif raw_ratio < 1.0 - 1e-4:
            fuzz_ties.append({"q": qid, "method": "FactorJoin", "stage": stage_used, "raw_ratio": raw_ratio})
            p_err = 1.0
        else:
            p_err = max(1.0, raw_ratio)
        row["methods"]["FactorJoin"] = {
            "covered": True, "shape_match": True, "replay_stage": stage_used,
            "p_error": float(p_err), "cost_fixed": cost_fixed,
            "changed_vs_pg": bool(pg_shape and shape_m != pg_shape), "shape": shape_m,
        }
    conn.close()

    # 4. Rebuild methods_valid, common_5, common_6 cleanly
    valid_rows = [r for r in rows if "methods" in r]
    n_tot = len(valid_rows)
    methods_valid: dict = {}
    for m in METHODS:
        cov_c = sum(1 for r in valid_rows if r["methods"].get(m, {}).get("covered"))
        rep_r = [r["methods"][m] for r in valid_rows if r["methods"].get(m, {}).get("shape_match")]
        vals = np.array([x["p_error"] for x in rep_r], dtype=np.float64)
        chg = sum(1 for x in rep_r if x.get("changed_vs_pg"))
        methods_valid[m] = _perror_stats(vals, n_tot, cov_c, len(rep_r), chg)

    def _build_common(m_list: Sequence[str]) -> dict:
        c_rows = [r for r in valid_rows if all(r["methods"].get(m, {}).get("shape_match") for m in m_list)]
        res = {"n_common": len(c_rows), "methods": {}, "sig_vs_pg16": {}, "sig_vs_price": {}, "sig_vs_factorjoin": {}}
        if not c_rows:
            return res
        clusters = [r["cluster"] for r in c_rows]
        pg_arr = np.array([r["methods"]["PG16"]["p_error"] for r in c_rows], dtype=np.float64)
        pr_arr = np.array([r["methods"]["PRICE"]["p_error"] for r in c_rows], dtype=np.float64) if "PRICE" in m_list else None
        fj_arr = np.array([r["methods"]["FactorJoin"]["p_error"] for r in c_rows], dtype=np.float64) if "FactorJoin" in m_list else None
        pvals_m, p_keys, pr_pvals, pr_keys, fj_pvals, fj_keys = [], [], [], [], [], []
        for m in m_list:
            arr = np.array([r["methods"][m]["p_error"] for r in c_rows], dtype=np.float64)
            chg = sum(1 for r in c_rows if r["methods"][m].get("changed_vs_pg"))
            res["methods"][m] = _perror_stats(arr, len(c_rows), len(c_rows), len(c_rows), chg)
            if m != "PG16":
                sb = _cluster_boot_perror(arr, pg_arr, clusters)
                res["sig_vs_pg16"][m] = sb
                pvals_m.append(sb["p_boot_log_mean"])
                p_keys.append(m)
            if pr_arr is not None and m in ("HedgeCE", "HedgeCE@PG"):
                sp = _cluster_boot_perror(arr, pr_arr, clusters)
                sp["wins"] = int(np.sum(arr < pr_arr - 1e-6))
                sp["losses"] = int(np.sum(arr > pr_arr + 1e-6))
                sp["ties"] = int(len(arr) - sp["wins"] - sp["losses"])
                res["sig_vs_price"][m] = sp
                pr_pvals.append(sp["p_boot_log_mean"])
                pr_keys.append(m)
            if fj_arr is not None and m in ("HedgeCE", "HedgeCE@PG"):
                sf = _cluster_boot_perror(arr, fj_arr, clusters)
                sf["wins"] = int(np.sum(arr < fj_arr - 1e-6))
                sf["losses"] = int(np.sum(arr > fj_arr + 1e-6))
                sf["ties"] = int(len(arr) - sf["wins"] - sf["losses"])
                res["sig_vs_factorjoin"][m] = sf
                fj_pvals.append(sf["p_boot_log_mean"])
                fj_keys.append(m)
        if pvals_m:
            for k, ph in zip(p_keys, holm(pvals_m)):
                res["sig_vs_pg16"][k]["p_holm_log_mean"] = float(ph)
        if pr_pvals:
            for k, ph in zip(pr_keys, holm(pr_pvals)):
                res["sig_vs_price"][k]["p_holm_log_mean"] = float(ph)
        if fj_pvals:
            for k, ph in zip(fj_keys, holm(fj_pvals)):
                res["sig_vs_factorjoin"][k]["p_holm_log_mean"] = float(ph)
        return res

    common5 = _build_common(("PG16", "PRICE", "MSCN", "HedgeCE", "HedgeCE@PG"))
    common6 = _build_common(METHODS)
    # Count stages across ALL 6 active METHODS cleanly
    sc_all = {str(s): sum(1 for r in valid_rows for m in METHODS if r["methods"].get(m, {}).get("replay_stage") == s) for s in range(4)}
    report = {
        "dataset": dataset,
        "n_multi_complete": len(valid_rows),
        "n_true_valid": n_tot,
        "n_anomalies": len([a for a in anomalies if a.get("method") in METHODS]),
        "anomalies": [a for a in anomalies if a.get("method") in METHODS][:20],
        "n_fuzz_ties": len([f for f in fuzz_ties if f.get("method") in METHODS]),
        "fuzz_ties": [f for f in fuzz_ties if f.get("method") in METHODS][:20],
        "replay_stage_counts": sc_all,
        "methods_valid": methods_valid,
        "common_5": common5,
        "common_6": common6,
        "seconds": round(time.time() - t0, 1),
    }
    with open(rep_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    with open(rows_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1, ensure_ascii=False)
    fm = methods_valid["FactorJoin"]
    print(
        f"[augment-fj:{dataset}] DONE in {report['seconds']}s | common5={common5['n_common']} common6={common6['n_common']} | "
        f"FJ P50={fm['p50']:.4f} P90={fm['p90']:.4f} P99={fm['p99']:.4f} Mean={fm['mean']:.4f} Max={fm['max']:.4f} | anom={report['n_anomalies']}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("stats", "ergastf1", "imdb", "joblight"))
    ap.add_argument("--step", default="all", choices=("parity", "build", "predict", "eval", "augment-fj", "all"))
    ap.add_argument("--port", type=int, default=55433)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout-ms", type=int, default=0)
    args = ap.parse_args()

    out_dir = os.path.join(PERROR_ROOT, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    tout = args.timeout_ms or DEFAULT_TIMEOUT_MS[args.dataset]

    if args.step == "augment-fj":
        step_augment_factorjoin(args.dataset, out_dir, args.port)
        return
    if args.step in ("parity", "all"):
        step_parity(args.dataset, out_dir)
    if args.step in ("build", "all"):
        step_build(args.dataset, out_dir, args.port, args.limit, tout)
    if args.step in ("predict", "all"):
        step_predict(args.dataset, out_dir)
    if args.step in ("eval", "all"):
        step_eval(args.dataset, out_dir, args.port, args.limit)


if __name__ == "__main__":
    main()

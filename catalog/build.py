"""Build the equi-depth catalog from the CSV snapshot.

Two passes per table:
  1. a raw byte scan that counts rows (``~5 s`` for the 1.6 GB IMDB table), used
     only to fix the sampling stride;
  2. one chunked ``pandas`` pass restricted to the columns the workload touches,
     keeping a uniform stride sample (same rows for every column, so intra-table
     correlations survive into the anchor).

Sampling, not full aggregation, is what keeps the build cheap: up to 60 k rows per
table gives a selectivity standard error of ~0.2 % at s=0.5, an order of
magnitude below the errors the anchor is asked to explain.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ..config import CSV_ROOT, CatalogConfig
from .equi_depth import build_numeric_column, build_string_column
from .store import Catalog


def count_rows_fast(path: str, block: int = 1 << 23) -> int:
    n = 0
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(block)
            if not buf:
                break
            n += buf.count(b"\n")
    # header line is not a tuple unless the file does not end with a newline
    with open(path, "rb") as fh:
        fh.seek(max(0, os.path.getsize(path) - 1))
        last = fh.read(1)
    if last not in (b"\n", b""):
        n += 1
    return max(n - 1, 0)


_NULL_TOKENS = {"", "\\n", "null", "none", "nan"}


def _to_kind(chunk: pd.DataFrame, cols: Sequence[str]) -> Dict[str, str]:
    """Numeric iff >=98 % of the *non-null* values parse as numbers.

    Counting nulls in the denominator was a real bug: ``title.production_year``
    is 5 % null in the IMDB snapshot, so it fell below the 98 % line, got
    code-mapped as a categorical, and ``production_year > 2005`` then compared
    *codes* to 2005 —?selectivity 4e-7 instead of 0.4.  Three of the ten worst
    IMDB test queries were that one bug.
    """
    kinds: Dict[str, str] = {}
    for c in cols:
        s = chunk[c].astype("string").str.strip()
        # the IMDB snapshot writes the literal token ``NULL`` (upper case) for a
        # missing value, so the null test has to be case-insensitive
        present = ~s.str.lower().isin(list(_NULL_TOKENS)) & s.notna()
        n_present = int(present.sum())
        if n_present == 0:
            kinds[c] = "str"
            continue
        num = pd.to_numeric(s.where(present), errors="coerce")
        ok = float(num.notna().sum()) / n_present
        kinds[c] = "num" if ok >= 0.98 else "str"
    return kinds


def _sniff_sep(path: str) -> str:
    """The snapshots are pipe-delimited (``id|reputation|...``), not comma."""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        head = fh.readline()
    best, best_n = ",", -1
    for sep in ("|", ",", "\t", ";"):
        n = head.count(sep)
        if n > best_n:
            best, best_n = sep, n
    return best


def sample_table(path: str, columns: Sequence[str], cfg: CatalogConfig,
                 verbose: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, str], int]:
    """Return (sample arrays per column, kinds, n_rows)."""
    columns = [c for c in columns]
    n_rows = count_rows_fast(path)
    stride = max(1, int(math.ceil(n_rows / max(cfg.sample_rows, 1))))
    sep = _sniff_sep(path)
    if verbose:
        print(f"    scan {os.path.basename(path)}: {n_rows:,} rows, stride {stride}, sep {sep!r}",
              flush=True)

    buckets: Dict[str, List[np.ndarray]] = {c: [] for c in columns}
    kinds: Optional[Dict[str, str]] = None
    seen = 0
    rng = np.random.RandomState(0)
    p = min(1.0, float(cfg.sample_rows) / max(n_rows, 1))
    wanted = {c.lower() for c in columns}
    reader = pd.read_csv(path, sep=sep, usecols=lambda x: str(x).lower() in wanted,
                         chunksize=cfg.chunk_rows, dtype=str, keep_default_na=False,
                         engine="c", on_bad_lines="skip")
    for chunk in reader:
        chunk.columns = [str(c).lower() for c in chunk.columns]
        present = [c for c in columns if c in chunk.columns]
        if kinds is None:
            kinds = _to_kind(chunk, present)
            kinds.update({c: "str" for c in columns if c not in chunk.columns})
        n = len(chunk)
        # i.i.d. Bernoulli sampling —?stride sampling is *not* unbiased here:
        # the CSV snapshots are physically sorted by the join key, so every k-th
        # row collapses the distinct-count of that column (measured: votes.userid
        # 4 693 vs. 40 325 true, i.e. a 8.6x NDV error that poisoned the fanout).
        idx = np.ones(n, dtype=bool) if p >= 1.0 else (rng.random_sample(n) < p)
        seen += n
        if idx.any():
            for c in present:
                col = chunk[c].to_numpy()[idx]
                if kinds[c] == "num":
                    buckets[c].append(pd.to_numeric(pd.Series(col), errors="coerce").to_numpy(dtype=np.float64))
                else:
                    buckets[c].append(col.astype(str))
    kinds = kinds or {c: "str" for c in columns}

    out: Dict[str, np.ndarray] = {}
    for c in columns:
        if not buckets[c]:
            out[c] = np.array([], dtype=np.float64 if kinds[c] == "num" else object)
            continue
        if kinds[c] == "num":
            arr = np.concatenate(buckets[c]).astype(np.float32)
        else:
            arr = np.concatenate(buckets[c]).astype(object)
        out[c] = arr
    return out, kinds, max(seen, n_rows)


def build_table(cat: Catalog, table: str, csv_path: str, columns: Sequence[str],
                cfg: CatalogConfig, verbose: bool = True) -> None:
    raw, kinds, n_rows = sample_table(csv_path, columns, cfg, verbose=verbose)
    cat.add_table(table, n_rows, os.path.basename(csv_path))
    for c in columns:
        arr = raw.get(c)
        if arr is None or arr.size == 0:
            if verbose:
                print(f"    [miss] {table}.{c}: not in CSV", flush=True)
            continue
        m = int(arr.size)          # sampled rows including NULLs (denominator for scaling)
        if kinds.get(c) == "num":
            valid = arr[~np.isnan(arr)]
            cs = build_numeric_column(table, c, valid.astype(np.float64), n_rows, cfg,
                                      n_sample_total=m)
            cat.add_column(table, c, cs, sample=arr.astype(np.float32))
        else:
            uniq, codes = np.unique(arr.astype(str), return_inverse=True)
            cs = build_string_column(table, c, codes.astype(np.int64), uniq.tolist(), n_rows,
                                     cfg, n_sample_total=m)
            code_map = {str(v): int(i) for i, v in enumerate(uniq)}
            cat.add_column(table, c, cs, sample=codes.astype(np.int32), code_map=code_map)


def build_catalog(dataset: str, need: Dict[str, Set[str]], cfg: CatalogConfig,
                  csv_root: str = CSV_ROOT, out_dir: Optional[str] = None,
                  verbose: bool = True) -> Catalog:
    """Build (and persist) the catalog for ``dataset``.

    ``need`` maps base table -> set of columns that any predicate/join touches.
    """
    csv_dir = os.path.join(csv_root, dataset)
    cat = Catalog(dataset)
    for table in sorted(need):
        cols = sorted({c.lower() for c in need[table]})
        path = os.path.join(csv_dir, f"{table}.csv")
        if not os.path.exists(path):
            if verbose:
                print(f"  [skip] {table}: {path} not found", flush=True)
            continue
        build_table(cat, table, path, cols, cfg, verbose=verbose)
    if out_dir:
        cat.save(out_dir)
        if verbose:
            print(f"  [saved] {out_dir}", flush=True)
    return cat


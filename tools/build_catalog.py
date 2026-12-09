"""CLI: build the equi-depth catalog for a dataset.

    python -m universal.adace.adacev9.tools.build_catalog --dataset imdb

Default ``--mode schema`` inspects base-table CSV snapshots directly (keeping all
numeric attributes and short categorical/string attributes with p90 length <= 64,
excluding wide free-text blobs) without reading any workload or test split.
``--mode workload`` restricts columns to those touched by ``--splits`` (default
``finetune`` only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Set

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.catalog.build import _NULL_TOKENS, _sniff_sep, _to_kind, build_catalog
from universal.adace.adacev9.config import CATALOG_ROOT, CSV_ROOT, CatalogConfig
from universal.adace.adacev9.data.workloads import load_workload
from universal.adace.adacev9.query.spec import columns_needed


def discover_schema_columns(
    dataset: str,
    csv_root: str = CSV_ROOT,
    max_str_p90_len: int = 64,
    sample_rows: int = 1000,
) -> Dict[str, Set[str]]:
    """Derive queryable schema columns purely from base-table CSV snapshots."""
    ds_dir = os.path.join(csv_root, dataset)
    if not os.path.isdir(ds_dir):
        raise FileNotFoundError(f"Missing CSV directory: {ds_dir}")
    need: Dict[str, Set[str]] = {}
    null_tokens = list(_NULL_TOKENS)
    for fn in sorted(os.listdir(ds_dir)):
        if not fn.endswith(".csv"):
            continue
        tbl = fn[:-4].lower()
        path = os.path.join(ds_dir, fn)
        sep = _sniff_sep(path)
        df = pd.read_csv(
            path, sep=sep, nrows=sample_rows, dtype=str,
            keep_default_na=False, engine="c", on_bad_lines="skip",
        )
        df.columns = [str(c).lower() for c in df.columns]
        cols = list(df.columns)
        kinds = _to_kind(df, cols)
        keep: Set[str] = set()
        for c in cols:
            if kinds[c] == "num":
                keep.add(c)
            else:
                s = df[c].astype("string").str.strip()
                present = ~s.str.lower().isin(null_tokens) & s.notna()
                vals = s[present]
                if len(vals) == 0 or float(vals.str.len().quantile(0.90)) <= max_str_p90_len:
                    keep.add(c)
        if keep:
            need[tbl] = keep
    return need


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mode", choices=("schema", "workload"), default="schema")
    ap.add_argument("--splits", default="finetune")
    ap.add_argument("--max-str-p90-len", type=int, default=64)
    ap.add_argument("--sample-rows", type=int, default=60_000)
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    need: Dict[str, Set[str]] = {}
    n_queries = 0
    if args.mode == "schema":
        need = discover_schema_columns(
            args.dataset, max_str_p90_len=args.max_str_p90_len
        )
    else:
        specs = []
        for split in args.splits.split(","):
            split = split.strip()
            if not split:
                continue
            wl = load_workload(args.dataset, split)
            specs.extend(wl.specs)
            for t, cols in columns_needed(wl.specs).items():
                need.setdefault(t, set()).update(cols)
        n_queries = len(specs)

    out = args.out or os.path.join(CATALOG_ROOT, args.dataset)
    print(
        f"[catalog] {args.dataset} (mode={args.mode}): {n_queries} queries, "
        f"{len(need)} tables, {sum(len(v) for v in need.values())} columns",
        flush=True,
    )
    t0 = time.time()
    cat = build_catalog(
        args.dataset,
        need,
        CatalogConfig(sample_rows=args.sample_rows, n_bins=args.bins),
        out_dir=out,
        verbose=True,
    )
    summary = cat.summary()
    summary["mode"] = args.mode
    summary["seconds"] = round(time.time() - t0, 1)
    summary["n_queries"] = int(n_queries)
    with open(os.path.join(out, "build.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

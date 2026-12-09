"""Catalog container: tables, equi-depth column statistics, row samples.

The catalog is the *only* data dependency of AdaCE-v9.  It is built once from
the CSV snapshot (``build.py``) and then shipped with the model, which is what
makes the system self-contained: no MSCN checkpoint, no DeepDB ensemble, no
PRICE parameters, no PostgreSQL connection are needed at inference time.

Layout on disk (``catalog/data/<dataset>/``)::

    meta.json      tables, row counts, column kinds, string code maps
    stats.npz      one block of arrays per column  ("<table>|<column>|<field>")
    samples.npz    one matrix per table  ("<table>|<column>")
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .equi_depth import ColumnStats, column_stats_from_arrays, norm_op


@dataclass
class TableInfo:
    name: str
    n_rows: int
    csv: str = ""


class Catalog:
    """Lookup surface used by the anchor and the featuriser."""

    def __init__(self, dataset: str):
        self.dataset = dataset
        self.tables: Dict[str, TableInfo] = {}
        self.columns: Dict[str, Dict[str, ColumnStats]] = {}
        self.samples: Dict[str, Dict[str, np.ndarray]] = {}
        self.code_maps: Dict[str, Dict[str, Dict[str, int]]] = {}
        self.kinds: Dict[str, Dict[str, str]] = {}

    # -- construction ----------------------------------------------------
    def add_table(self, name: str, n_rows: int, csv: str = "") -> None:
        self.tables[name.lower()] = TableInfo(name.lower(), int(n_rows), csv)
        self.columns.setdefault(name.lower(), {})

    def add_column(self, table: str, column: str, stats: ColumnStats,
                   sample: Optional[np.ndarray] = None,
                   code_map: Optional[Dict[str, int]] = None) -> None:
        t, c = table.lower(), column.lower()
        self.columns.setdefault(t, {})[c] = stats
        self.kinds.setdefault(t, {})[c] = stats.kind
        if sample is not None:
            self.samples.setdefault(t, {})[c] = np.asarray(sample)
        if code_map:
            self.code_maps.setdefault(t, {})[c] = dict(code_map)

    # -- lookups ---------------------------------------------------------
    def table(self, name: str) -> Optional[TableInfo]:
        return self.tables.get(str(name).lower())

    def rows(self, table: str) -> float:
        t = self.table(table)
        return float(t.n_rows) if t else 1.0

    def has(self, table: str, column: str) -> bool:
        return str(column).lower() in self.columns.get(str(table).lower(), {})

    def col(self, table: str, column: str) -> Optional[ColumnStats]:
        return self.columns.get(str(table).lower(), {}).get(str(column).lower())

    def code_map(self, table: str, column: str) -> Optional[Dict[str, int]]:
        return self.code_maps.get(str(table).lower(), {}).get(str(column).lower())

    def sample(self, table: str) -> Dict[str, np.ndarray]:
        return self.samples.get(str(table).lower(), {})

    def ndv(self, table: str, column: str) -> float:
        cs = self.col(table, column)
        if cs is None:
            return 1.0
        return float(max(cs.ndv, 1.0))

    def fanout(self, table: str, column: str) -> float:
        """Average rows per distinct value (1.0 for a unique key)."""
        cs = self.col(table, column)
        if cs is None:
            return 1.0
        if cs.is_unique:
            return 1.0
        return float(max(cs.n_rows, 1.0) / max(cs.ndv, 1.0))

    def selectivity(self, table: str, column: str, op: str, value) -> Tuple[float, str]:
        cs = self.col(table, column)
        if cs is None:
            return 0.33, "missing"
        if cs.kind == "str":
            codes = self.code_map(table, column)
            return cs.selectivity(op, value, codes)
        if cs.kind == "num":
            return cs.selectivity(op, value)
        return 0.33, "missing"

    def histogram_coverage(self) -> Dict[str, float]:
        """Share of columns whose statistics are equi-depth (vs. absent)."""
        total = present = 0
        for t, cols in self.columns.items():
            for c, cs in cols.items():
                total += 1
                present += 1 if cs.n_sample > 0 else 0
        return {"columns": float(total), "with_stats": float(present),
                "coverage": float(present / total) if total else 0.0}

    # -- persistence -----------------------------------------------------
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {}
        for t, cols in self.columns.items():
            for c, cs in cols.items():
                key = f"{t}|{c}"
                for field_name, arr in cs.to_arrays().items():
                    arrays[f"{key}|{field_name}"] = arr
        np.savez_compressed(os.path.join(directory, "stats.npz"), **arrays)

        sample_arrays: Dict[str, np.ndarray] = {}
        for t, cols in self.samples.items():
            for c, arr in cols.items():
                sample_arrays[f"{t}|{c}"] = arr
        np.savez_compressed(os.path.join(directory, "samples.npz"), **sample_arrays)

        meta = {
            "dataset": self.dataset,
            "tables": {t: {"n_rows": info.n_rows, "csv": info.csv}
                       for t, info in self.tables.items()},
            "kinds": self.kinds,
            "code_maps": self.code_maps,
            "columns": {t: sorted(cols.keys()) for t, cols in self.columns.items()},
        }
        with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False)

    @staticmethod
    def load(directory: str) -> "Catalog":
        with open(os.path.join(directory, "meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        cat = Catalog(meta.get("dataset", os.path.basename(directory)))
        for t, info in meta["tables"].items():
            cat.add_table(t, info["n_rows"], info.get("csv", ""))
        cat.code_maps = meta.get("code_maps", {})
        cat.kinds = meta.get("kinds", {})

        z = np.load(os.path.join(directory, "stats.npz"), allow_pickle=True)
        grouped: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
        for key in z.files:
            parts = key.split("|")
            if len(parts) != 3:
                continue
            t, c, fld = parts
            grouped.setdefault((t, c), {})[fld] = z[key]
        for (t, c), arrs in grouped.items():
            kind = cat.kinds.get(t, {}).get(c, "num")
            cat.columns.setdefault(t, {})[c] = column_stats_from_arrays(t, c, kind, int(arrs["meta"][0]), arrs)

        sp = os.path.join(directory, "samples.npz")
        if os.path.exists(sp):
            sz = np.load(sp, allow_pickle=True)
            for key in sz.files:
                t, c = key.split("|")
                cat.samples.setdefault(t, {})[c] = sz[key]
        return cat

    # -- introspection ---------------------------------------------------
    def summary(self) -> Dict[str, object]:
        return {
            "dataset": self.dataset,
            "tables": len(self.tables),
            "rows_total": float(sum(t.n_rows for t in self.tables.values())),
            "columns_with_stats": int(sum(len(c) for c in self.columns.values())),
            "sample_tables": {t: int(next(iter(v.values())).shape[0]) if v else 0
                              for t, v in self.samples.items()},
            "coverage": self.histogram_coverage(),
        }

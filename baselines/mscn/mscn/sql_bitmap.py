"""Shared SQL -> MSCN parser, vectorized 1000-row sample bitmaps, and clean prep helpers."""
from __future__ import annotations

import csv
import os
import pickle
import random
import re
import struct
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NUM_SAMPLES = 1000

_BETWEEN_RE = re.compile(
    r"(\w+\.\w+)\s+between\s+('[^']*'|\S+)\s+and\s+('[^']*'|\S+)",
    flags=re.IGNORECASE,
)
_JOIN_RE = re.compile(r"^(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)$")
_FILTER_RE = re.compile(r"^(\w+)\.(\w+)\s*(>=|<=|!=|<>|=|>|<)\s*(.+)$")


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _balance_trim_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.count("(") > s.count(")"):
        s = s[1:].strip()
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].strip()
    return _strip_outer_parens(s)


def parse_sql_to_mscn(sql: str, true_card: int | float = 1) -> Optional[dict]:
    """Parse SELECT COUNT(*) SQL into MSCN line components and typed filters.

    Returns dict with keys:
      tables: [(table_name, alias), ...]
      joins: [str, ...]
      predicates: [(col_ref, op, val_str), ...]  (numeric predicates for MSCN)
      all_filters: [(alias, col, op, val_raw, is_num), ...] (for sample bitmaps)
      mscn_line: str
    """
    clean = re.sub(r"/\*.*?\*/", " ", sql).strip().rstrip(";")
    m_from = re.search(
        r"\bfrom\s+(.*?)(?:\s+where\b|\s+group\b|\s+order\b|\s+limit\b|$)",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m_from:
        return None

    tables_str = m_from.group(1)
    table_entries: List[Tuple[str, str]] = []
    for part in re.split(r"\s*,\s*", tables_str):
        part = part.strip()
        if not part:
            continue
        toks = re.split(r"\s+", part)
        if len(toks) >= 3 and toks[-2].lower() == "as":
            table_entries.append((toks[0].lower(), toks[-1].lower()))
        elif len(toks) >= 2 and toks[1].lower() != "as":
            table_entries.append((toks[0].lower(), toks[-1].lower()))
        else:
            tname = toks[0].lower()
            table_entries.append((tname, tname))

    if not table_entries:
        return None

    m_where = re.search(
        r"\bwhere\b(.*?)(?:\s+group\s+by\b|\s+order\s+by\b|\s+limit\b|$)",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )

    joins: List[str] = []
    predicates: List[Tuple[str, str, str]] = []
    all_filters: List[Tuple[str, str, str, str, bool]] = []

    if m_where:
        where_clause = _strip_outer_parens(m_where.group(1))
        where_clause = _BETWEEN_RE.sub(r"\1 >= \2 AND \1 <= \3", where_clause)
        for raw_cond in re.split(r"\s+and\s+", where_clause, flags=re.IGNORECASE):
            cond = _balance_trim_parens(raw_cond)
            if not cond:
                continue
            jm = _JOIN_RE.match(cond)
            if jm:
                joins.append(
                    f"{jm.group(1).lower()}.{jm.group(2).lower()}="
                    f"{jm.group(3).lower()}.{jm.group(4).lower()}"
                )
                continue
            fm = _FILTER_RE.match(cond)
            if fm:
                alias = fm.group(1).lower()
                col = fm.group(2).lower()
                op = "<>" if fm.group(3) == "<>" else fm.group(3)
                if op == "<>":
                    op = "!="
                val = fm.group(4).strip()
                if (val.startswith("'") and val.endswith("'")) or (
                    val.startswith('"') and val.endswith('"')
                ):
                    val_unq = val[1:-1]
                else:
                    val_unq = val
                is_num = False
                try:
                    float(val_unq)
                    is_num = True
                except ValueError:
                    is_num = False
                all_filters.append((alias, col, op, val_unq, is_num))
                if is_num:
                    predicates.append((f"{alias}.{col}", op, val_unq))

    tables_str_mscn = ",".join(f"{t} {a}" for t, a in table_entries)
    joins_str_mscn = ",".join(joins)
    preds_str_mscn = ",".join(f"{c},{op},{v}" for c, op, v in predicates)
    card_int = max(int(round(float(true_card))), 1)
    mscn_line = f"{tables_str_mscn}#{joins_str_mscn}#{preds_str_mscn}#{card_int}"

    return {
        "tables": table_entries,
        "joins": joins,
        "predicates": predicates,
        "all_filters": all_filters,
        "mscn_line": mscn_line,
    }


def reservoir_sample_table_csv(
    csv_path: str,
    num_samples: int = NUM_SAMPLES,
    seed: int = 42,
    delimiter: str = "|",
) -> dict:
    """Stream CSV once with Algorithm R reservoir sampling and typed column arrays."""
    rng = random.Random(seed)
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline()
        if not header_line:
            return {"n": 0, "columns": [], "num": {}, "str": {}}
        columns = [c.strip().lower() for c in next(csv.reader([header_line], delimiter=delimiter))]
        reservoir: List[str] = []
        for idx, line in enumerate(f):
            if idx < num_samples:
                reservoir.append(line)
            else:
                j = rng.randint(0, idx)
                if j < num_samples:
                    reservoir[j] = line

    parsed_rows = list(csv.reader(reservoir, delimiter=delimiter))
    parsed_rows = [r for r in parsed_rows if len(r) == len(columns)]
    n = len(parsed_rows)
    num_cols: Dict[str, np.ndarray] = {}
    str_cols: Dict[str, np.ndarray] = {}

    for ci, col in enumerate(columns):
        num_arr = np.full(n, np.nan, dtype=np.float64)
        str_arr = np.empty(n, dtype=object)
        n_valid_num = 0
        for ri, row in enumerate(parsed_rows):
            raw = row[ci].strip()
            low = raw.lower()
            if low == "" or low == "null":
                str_arr[ri] = ""
                continue
            str_arr[ri] = low
            try:
                num_arr[ri] = float(raw)
                n_valid_num += 1
            except ValueError:
                pass
        if n_valid_num > 0:
            num_cols[col] = num_arr
        str_cols[col] = str_arr

    return {"n": n, "columns": columns, "num": num_cols, "str": str_cols}


def build_table_samples(
    dataset_name: str,
    csv_dir: str,
    tables: Sequence[str],
    num_samples: int = NUM_SAMPLES,
    seed: int = 42,
) -> dict:
    """Materialize fixed-seed 1000-row sample structure for all tables in a dataset."""
    out = {}
    for idx, tbl in enumerate(sorted(tables)):
        path = os.path.join(csv_dir, f"{tbl}.csv")
        if os.path.exists(path):
            out[tbl] = reservoir_sample_table_csv(
                path, num_samples=num_samples, seed=seed + idx * 17
            )
    return out


def compute_bitmaps_from_samples(
    parsed: dict,
    table_samples: dict,
    num_samples: int = NUM_SAMPLES,
) -> List[np.ndarray]:
    """Compute exact padded (num_samples,) uint8 bitmaps for each table in parsed query."""
    alias_filters = defaultdict(list)
    for alias, col, op, val_unq, is_num in parsed["all_filters"]:
        alias_filters[alias].append((col, op, val_unq, is_num))

    bitmaps: List[np.ndarray] = []
    for table_name, alias in parsed["tables"]:
        ts = table_samples.get(table_name)
        if not ts or ts["n"] == 0:
            bitmaps.append(np.zeros(num_samples, dtype=np.uint8))
            continue

        n = int(ts["n"])
        mask = np.ones(n, dtype=bool)
        for col, op, val_unq, is_num in alias_filters.get(alias, ()):
            if not mask.any():
                break
            num_arr = ts["num"].get(col)
            if is_num and num_arr is not None:
                v = float(val_unq)
                valid = ~np.isnan(num_arr)
                if op == "=":
                    cond = valid & (num_arr == v)
                elif op == ">":
                    cond = valid & (num_arr > v)
                elif op == "<":
                    cond = valid & (num_arr < v)
                elif op == ">=":
                    cond = valid & (num_arr >= v)
                elif op == "<=":
                    cond = valid & (num_arr <= v)
                elif op == "!=":
                    cond = valid & (num_arr != v)
                else:
                    continue
                mask &= cond
            else:
                str_arr = ts["str"].get(col)
                if str_arr is None:
                    continue
                vlow = val_unq.strip().lower()
                non_null = str_arr != ""
                if op == "=":
                    mask &= non_null & (str_arr == vlow)
                elif op == "!=":
                    mask &= non_null & (str_arr != vlow)
                else:
                    # Fallback lexical/unhandled string inequality -> zero out cleanly if unmatched
                    mask &= False

        bm = np.zeros(num_samples, dtype=np.uint8)
        bm[: min(n, num_samples)] = mask[: min(n, num_samples)].astype(np.uint8)
        bitmaps.append(bm)
    return bitmaps


def write_mscn_csv_and_bitmaps(
    mscn_lines: Sequence[str],
    bitmaps: Sequence[List[np.ndarray]],
    csv_path: str,
    bitmap_path: str,
    num_samples: int = NUM_SAMPLES,
) -> None:
    """Write MSCN .csv and exact byte-aligned .bitmaps files."""
    num_bytes = (num_samples + 7) >> 3
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8") as f:
        for line in mscn_lines:
            f.write(line + "\n")

    with open(bitmap_path, "wb") as f:
        for bms in bitmaps:
            f.write(struct.pack("<I", len(bms)))
            for bm in bms:
                arr = np.asarray(bm, dtype=np.uint8)
                if len(arr) < num_samples:
                    arr = np.pad(arr, (0, num_samples - len(arr)), "constant")
                elif len(arr) > num_samples:
                    arr = arr[:num_samples]
                packed = np.packbits(arr).tobytes()
                if len(packed) != num_bytes:
                    raise ValueError(f"Expected {num_bytes} bytes, got {len(packed)}")
                f.write(packed)


def save_table_samples(table_samples: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(table_samples, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_table_samples(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)

"""Query representation: alias-resolved spec, structural signature, templates.

v8 parsed SQL with ``_parse_sql`` on top of the *raw* workload record, whose
prefix (``||715||61||@0-0@``) breaks the parser: aliases were lost, every join
edge collapsed to the base-table name, and the join graph used by the schema
features came out empty (max degree 0 on 199/200 IMDB test queries — see
``tests/test_query_spec.py``).  v9 parses the clean statement instead, so the
join graph, the predicate columns and the structural signature are all exact.

Three keys are derived from one spec, and each has exactly one job:

``template_key``   literal-free exact query shape (tables + join columns +
                   predicate (column, op)); used for leak-free splits and for
                   "exact template hit" in the memory index.
``struct_sig``     coarser, value-free join-subgraph fingerprint (base tables,
                   normalised edges, degree multiset, filtered-table mask);
                   level-1 bucket of the schema-RAG index.
``base_tables``    the table multiset, for cross-database portability checks.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..catalog.equi_depth import norm_op

_JOIN_OPS = {"EQ"}


@dataclass(frozen=True)
class Predicate:
    alias: str
    table: str
    column: str
    op: str
    value: Any = None

    def key(self) -> Tuple[str, str, str]:
        return (self.table.lower(), self.column.lower(), self.op)


@dataclass
class QuerySpec:
    tables: Tuple[Tuple[str, str], ...]                  # (alias, base table)
    joins: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...]   # ((alias, col), (alias, col))
    predicates: Tuple[Predicate, ...] = ()
    sql: str = ""

    def __post_init__(self) -> None:
        self._alias_map = {a.lower(): t.lower() for a, t in self.tables}
        self._pred_by_table = None
        self._cache: Dict[str, object] = {}

    # -- basics ----------------------------------------------------------
    @property
    def aliases(self) -> List[str]:
        return [a for a, _ in self.tables]

    @property
    def base_tables(self) -> Tuple[str, ...]:
        return tuple(sorted(t.lower() for _, t in self.tables))

    def alias_to_table(self) -> Dict[str, str]:
        return dict(self._alias_map)

    def table_of(self, alias: str) -> str:
        return self._alias_map.get(alias.lower(), alias.lower())

    def predicates_by_table(self) -> Dict[str, List[Predicate]]:
        if self._pred_by_table is None:
            out: Dict[str, List[Predicate]] = {}
            for p in self.predicates:
                out.setdefault(p.table.lower(), []).append(p)
            self._pred_by_table = out
        return self._pred_by_table

    # -- keys ------------------------------------------------------------
    def normalised_edges(self) -> Tuple[Tuple[str, str, str, str], ...]:
        if "edges" not in self._cache:
            edges = []
            for (la, lc), (ra, rc) in self.joins:
                a = (self.table_of(la), lc.lower())
                b = (self.table_of(ra), rc.lower())
                edges.append((*a, *b) if a <= b else (*b, *a))
            self._cache["edges"] = tuple(sorted(edges))
        return self._cache["edges"]  # type: ignore[return-value]

    def template_key(self) -> str:
        if "template_key" not in self._cache:
            tabs = self.base_tables
            preds = tuple(sorted((p.table.lower(), p.column.lower(), p.op) for p in self.predicates))
            self._cache["template_key"] = f"{tabs}|{self.normalised_edges()}|{preds}"
        return self._cache["template_key"]  # type: ignore[return-value]

    def struct_sig(self, coarse: bool = False) -> int:
        """Level-1 bucket key.

        ``coarse=False`` (default) is the exact join-subgraph fingerprint
        including which tables carry predicates.  ``coarse=True`` drops the
        filter mask: it is the *near-structure* bucket the index degrades to
        when no exact template exists, still far more selective than a global
        kNN pool.
        """
        key = f"struct_{coarse}"
        if key not in self._cache:
            if coarse:
                payload = f"{self.base_tables}|{self.normalised_edges()}|{self.degree_multiset()}"
            else:
                filt = tuple(sorted({p.table.lower() for p in self.predicates}))
                payload = (f"{self.base_tables}|{self.normalised_edges()}|"
                           f"{self.degree_multiset()}|{filt}")
            self._cache[key] = int(zlib.crc32(payload.encode()) & 0x7FFFFFFF)
        return self._cache[key]  # type: ignore[return-value]

    def degree_multiset(self) -> Tuple[int, ...]:
        if "degree" not in self._cache:
            deg = {t.lower(): 0 for t in self.base_tables}
            for (la, _), (ra, _) in self.joins:
                tl, tr = self.table_of(la), self.table_of(ra)
                deg[tl] = deg.get(tl, 0) + 1
                deg[tr] = deg.get(tr, 0) + 1
            self._cache["degree"] = tuple(sorted(deg.values(), reverse=True))
        return self._cache["degree"]  # type: ignore[return-value]

    def struct_text(self) -> str:
        return f"{self.base_tables}|{self.normalised_edges()}|{self.degree_multiset()}"

    # -- introspection ---------------------------------------------------
    def n_columns(self) -> int:
        cols = {f"{p.table}.{p.column}" for p in self.predicates}
        cols |= {f"{self.table_of(a)}.{c}" for (a, c), _ in self.joins}
        cols |= {f"{self.table_of(a)}.{c}" for _, (a, c) in self.joins}
        return len(cols)

    def columns_needed(self) -> Dict[str, set]:
        need: Dict[str, set] = {t.lower(): set() for t in self.base_tables}
        for p in self.predicates:
            need.setdefault(p.table.lower(), set()).add(p.column.lower())
        for (la, lc), (ra, rc) in self.joins:
            need.setdefault(self.table_of(la), set()).add(lc.lower())
            need.setdefault(self.table_of(ra), set()).add(rc.lower())
        return need


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _literal(node) -> Any:
    if node is None or isinstance(node, (int, float, bool, str, list, tuple)):
        return node
    from sqlglot import exp

    while isinstance(node, (exp.Cast, exp.Paren)):
        node = node.this
    if node is None:
        return None
    if isinstance(node, exp.Literal):
        if node.is_string:
            return str(node.this)
        txt = str(node.this)
        try:
            return int(txt)
        except ValueError:
            return float(txt)
    if isinstance(node, exp.Neg):
        inner = _literal(node.this)
        return -inner if isinstance(inner, (int, float)) else inner
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Column):
        return ("col", str(node))
    return str(node)


def _conjuncts(expr, exp):
    if expr is None:
        return
    if isinstance(expr, exp.And):
        yield from _conjuncts(expr.this, exp)
        yield from _conjuncts(expr.expression, exp)
    elif isinstance(expr, exp.Paren):
        yield from _conjuncts(expr.this, exp)
    else:
        yield expr


_OPMAP = {"EQ": "EQ", "NEQ": "NEQ", "LT": "LT", "LTE": "LTE", "GT": "GT", "GTE": "GTE",
          "BETWEEN": "BETWEEN", "IN": "IN", "LIKE": "LIKE"}


def parse_sql(sql: str) -> QuerySpec:
    """Parse one conjunctive SELECT into a :class:`QuerySpec`."""
    sql = sql.strip().rstrip(";")
    try:
        import sqlglot
        from sqlglot import exp

        tree = sqlglot.parse_one(sql, read="postgres")
    except Exception:  # noqa: BLE001 - regex fallback below
        return _parse_regex(sql)

    tables: List[Tuple[str, str]] = []
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        alias = (t.alias or name).lower()
        tables.append((alias, name))
    if not tables:
        return _parse_regex(sql)

    joins: List[Tuple[Tuple[str, str], Tuple[str, str]]] = []
    preds: List[Predicate] = []
    cond_roots = []
    for jn in tree.find_all(exp.Join):
        on_expr = jn.args.get("on")
        if on_expr is not None:
            cond_roots.append(on_expr)
    where = tree.args.get("where")
    if where is not None and where.this is not None:
        cond_roots.append(where.this)
    for root_expr in cond_roots:
        for node in _conjuncts(root_expr, exp):
            kind = type(node).__name__.upper()
            if kind == "EQ":
                left, right = node.this, node.expression
                if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                    la, lc = left.table.lower(), left.name.lower()
                    ra, rc = right.table.lower(), right.name.lower()
                    if la and ra and la != ra:
                        joins.append(((la, lc), (ra, rc)))
                        continue
                if isinstance(left, exp.Column):
                    preds.append(_pred(left, node.expression, "EQ"))
                    continue
                if isinstance(right, exp.Column):
                    preds.append(_pred(right, node.this, "EQ"))
                    continue
                continue
            if kind in ("LT", "LTE", "GT", "GTE", "NEQ"):
                if isinstance(node.this, exp.Column):
                    preds.append(_pred(node.this, node.expression, _OPMAP.get(kind, kind)))
                continue
            if kind == "BETWEEN":
                if isinstance(node.this, exp.Column):
                    low, high = _literal(node.args.get("low")), _literal(node.args.get("high"))
                    preds.append(_pred(node.this, (low, high), "BETWEEN"))
                continue
            if kind == "IN":
                if isinstance(node.this, exp.Column):
                    vals = [_literal(v) for v in node.expressions]
                    preds.append(_pred(node.this, vals, "IN"))
                continue
            if kind in ("LIKE", "ILIKE"):
                if isinstance(node.this, exp.Column):
                    preds.append(_pred(node.this, _literal(node.expression), "LIKE"))
                continue

    # de-duplicate join edges (self-joins keep distinct alias pairs)
    seen, uniq_joins = set(), []
    for e in joins:
        if e not in seen:
            seen.add(e)
            uniq_joins.append(e)
    return QuerySpec(tables=tuple(tables), joins=tuple(uniq_joins),
                     predicates=_resolve(preds, tables), sql=sql)


def _resolve(preds: Sequence[Predicate], tables: Sequence[Tuple[str, str]]) -> Tuple[Predicate, ...]:
    """Map predicate aliases to base table names (the anchor keys on tables)."""
    amap = {a.lower(): t.lower() for a, t in tables}
    return tuple(Predicate(p.alias, amap.get(p.alias.lower(), p.table.lower()),
                           p.column, p.op, p.value) for p in preds)


def _pred(col_node, value_node, op: str) -> Predicate:
    alias = col_node.table.lower()
    column = col_node.name.lower()
    return Predicate(alias=alias, table=alias, column=column, op=norm_op(op),
                     value=_literal(value_node))


_LIT_PAT = r"(?:'(?:[^']|'')*'|\"[^\"]*\"|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
_FROM_RE = re.compile(r"\bfrom\b(.*?)(?:\bwhere\b|\bgroup\b|\border\b|\blimit\b|$)", re.I | re.S)
_JOIN_KW_RE = re.compile(r"\b(?:(?:inner|left|right|full|cross|natural)(?:\s+outer)?\s+)?join\b", re.I)
_PRED_RE = re.compile(
    rf"([\w\"]+)\.([\w\"]+)\s*(=|<>|!=|<=|>=|<|>)\s*({_LIT_PAT})", re.I)
_BETWEEN_RE = re.compile(
    rf"([\w\"]+)\.([\w\"]+)\s+between\s+({_LIT_PAT})\s+and\s+({_LIT_PAT})", re.I)
_IN_RE = re.compile(
    rf"([\w\"]+)\.([\w\"]+)\s+in\s*\(\s*({_LIT_PAT}(?:\s*,\s*{_LIT_PAT})*)\s*\)", re.I)
_LIKE_RE = re.compile(
    rf"([\w\"]+)\.([\w\"]+)\s+(?:i?like)\s+('(?:[^']|'')*')", re.I)
_JOIN_RE = re.compile(r"([\w\"]+)\.([\w\"]+)\s*=\s*([\w\"]+)\.([\w\"]+)", re.I)


def _lit(txt: str):
    txt = txt.strip()
    if txt.startswith("'") and txt.endswith("'"):
        return txt[1:-1].replace("''", "'")
    if txt.startswith('"') and txt.endswith('"'):
        return txt[1:-1]
    try:
        return int(txt)
    except ValueError:
        return float(txt)


def _split_in_list(txt: str) -> List[Any]:
    return [_lit(m.group(0)) for m in re.finditer(_LIT_PAT, txt)]


def _parse_regex(sql: str) -> QuerySpec:
    """Fallback for statements sqlglot rejects."""
    m = _FROM_RE.search(sql)
    tables: List[Tuple[str, str]] = []
    if m:
        from_body = _JOIN_KW_RE.sub(",", m.group(1).strip())
        for part in re.split(r"\s*,\s*", from_body):
            part = re.split(r"\bon\b", part, maxsplit=1, flags=re.I)[0].strip()
            toks = part.replace('"', "").split()
            if not toks:
                continue
            name = toks[0].lower()
            alias = toks[-1].lower() if len(toks) > 1 and toks[-1].lower() != "as" else name
            if alias == "as":
                alias = name
            tables.append((alias, name))
    aliases = {a for a, _ in tables}
    joins, preds = [], []
    for jm in _JOIN_RE.finditer(sql):
        la, lc, ra, rc = (x.lower() for x in jm.groups())
        if la in aliases and ra in aliases and la != ra:
            joins.append(((la, lc), (ra, rc)))
    for bm in _BETWEEN_RE.finditer(sql):
        a, c, lo, hi = bm.groups()
        preds.append(Predicate(a.lower(), a.lower(), c.lower(), "BETWEEN",
                               (_lit(lo), _lit(hi))))
    for im in _IN_RE.finditer(sql):
        a, c, vals = im.groups()
        preds.append(Predicate(a.lower(), a.lower(), c.lower(), "IN", _split_in_list(vals)))
    for lm in _LIKE_RE.finditer(sql):
        a, c, val = lm.groups()
        preds.append(Predicate(a.lower(), a.lower(), c.lower(), "LIKE", _lit(val)))
    for pm in _PRED_RE.finditer(sql):
        a, c, op, val = pm.groups()
        preds.append(Predicate(a.lower(), a.lower(), c.lower(), norm_op(op), _lit(val)))
    dedup = {(p.alias, p.column, p.op, str(p.value)): p for p in preds}
    return QuerySpec(tables=tuple(tables), joins=tuple(joins),
                     predicates=_resolve(list(dedup.values()), tables), sql=sql)


def columns_needed(specs: Iterable[QuerySpec]) -> Dict[str, set]:
    need: Dict[str, set] = {}
    for s in specs:
        for t, cols in s.columns_needed().items():
            need.setdefault(t.lower(), set()).update(cols)
    return need

"""Unit & protocol-invariant tests for PostgreSQL 16.6 P-error evaluation."""
from __future__ import annotations

import json
import math
import os

import pytest

from universal.adace.adacev9.config import RESULTS_ROOT
from universal.adace.adacev9.tools.eval_perror import (
    METHODS,
    PERROR_ROOT,
    _star_exact_sql,
    build_subset_sql,
    connected_subsets,
    decompose_sql,
    format_rows_hint,
    normalize_joblight_sql,
    shape_hints,
    shape_parts,
)


def test_shape_hints_handles_wrappers_and_bitmap_heap_scan():
    """Aggregate / Memoize / Hash / Bitmap Heap Scan (+ Bitmap Index Scan child) replay cleanly."""
    plan = {
        "Node Type": "Aggregate",
        "Plans": [
            {
                "Node Type": "Hash Join",
                "Plans": [
                    {
                        "Node Type": "Nested Loop",
                        "Plans": [
                            {
                                "Node Type": "Bitmap Heap Scan",
                                "Relation Name": "posts",
                                "Alias": "st_p",
                                "Plans": [
                                    {"Node Type": "Bitmap Index Scan", "Index Name": "idx_posts_uid"},
                                ],
                            },
                            {
                                "Node Type": "Memoize",
                                "Plans": [
                                    {
                                        "Node Type": "Index Only Scan",
                                        "Relation Name": "users",
                                        "Alias": "st_u",
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "Node Type": "Hash",
                        "Plans": [
                            {
                                "Node Type": "Seq Scan",
                                "Relation Name": "badges",
                                "Alias": "st_b",
                            }
                        ],
                    },
                ],
            }
        ],
    }
    hint = shape_hints(plan)
    assert hint == (
        "Leading(((st_p st_u) st_b)) "
        "NestLoop(st_p st_u) "
        "HashJoin(st_p st_u st_b) "
        "BitmapScan(st_p) "
        "IndexOnlyScan(st_u) "
        "SeqScan(st_b)"
    )


def test_shape_parts_emits_structured_leading_scans_and_neg_joins():
    plan = {
        "Node Type": "Hash Join",
        "Plans": [
            {
                "Node Type": "Nested Loop",
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "posts", "Alias": "st_p"},
                    {"Node Type": "Index Only Scan", "Relation Name": "users", "Alias": "st_u"},
                ],
            },
            {"Node Type": "Seq Scan", "Relation Name": "badges", "Alias": "st_b"},
        ],
    }
    leading, joins, neg_joins, scans = shape_parts(plan)
    assert leading == "Leading(((st_p st_u) st_b))"
    assert joins == [(("st_p", "st_u"), "NestLoop"), (("st_p", "st_u", "st_b"), "HashJoin")]
    assert neg_joins == [
        "NoHashJoin(st_p st_u)",
        "NoMergeJoin(st_p st_u)",
        "NoMergeJoin(st_p st_u st_b)",
        "NoNestLoop(st_p st_u st_b)",
    ]
    assert scans == ["SeqScan(st_p)", "IndexOnlyScan(st_u)", "SeqScan(st_b)"]


def test_decompose_and_connected_subsets():
    sql = (
        "SELECT COUNT(*) FROM movie_companies mc, title t, movie_info_idx mi_idx "
        "WHERE t.id = mc.movie_id AND t.id = mi_idx.movie_id "
        "AND mi_idx.info_type_id = 112 AND mc.company_type_id = 2 AND t.production_year > 2005"
    )
    mapped = normalize_joblight_sql(sql)
    tables, edges, single = decompose_sql(mapped)
    aliases = [a for a, _ in tables]
    amap = dict(tables)
    assert aliases == ["imdb_mc", "imdb_t", "imdb_mii"]
    subs = connected_subsets(aliases, edges)
    # 2 connected pairs (mc-t, t-mii; NOT mc-mii directly) + 1 triple = 3 subsets
    assert [tuple(s) for s in subs] == [
        ("imdb_mc", "imdb_t"),
        ("imdb_t", "imdb_mii"),
        ("imdb_mc", "imdb_t", "imdb_mii"),
    ]
    sub_sql = build_subset_sql(amap, ("imdb_mc", "imdb_t"), edges, single)
    assert "imdb_mii" not in sub_sql
    assert "imdb_t.production_year > 2005" in sub_sql
    assert "imdb_mc.company_type_id = 2" in sub_sql


def test_format_rows_hint_clamps_minimum_one():
    h = format_rows_hint([("a", "b"), ("a", "b", "c")], [0.2, 42.6])
    assert h == "Rows(a b #1) Rows(a b c #43)"


def test_star_exact_sql_detects_single_key_and_rejects_multi_key():
    # Single-key star join across 3 IMDB tables -> factorized GROUP BY COUNT(*)
    sql_star = (
        "SELECT count(*) FROM title imdb_t, movie_companies imdb_mc, cast_info imdb_ci "
        "WHERE imdb_t.id = imdb_mc.movie_id AND imdb_t.id = imdb_ci.movie_id AND imdb_t.production_year > 2000"
    )
    t1, e1, s1 = decompose_sql(sql_star)
    q_star = _star_exact_sql(dict(t1), [a for a, _ in t1], e1, s1)
    assert q_star is not None and "c0::numeric * c1::numeric * c2::numeric" in q_star

    # Non-star STATS chain where st_p joins on both id and owneruserid -> must return None
    sql_chain = (
        "SELECT count(*) FROM comments st_c, posts st_p, users st_u "
        "WHERE st_c.postid = st_p.id AND st_p.owneruserid = st_u.id"
    )
    t2, e2, s2 = decompose_sql(sql_chain)
    assert _star_exact_sql(dict(t2), [a for a, _ in t2], e2, s2) is None


@pytest.mark.parametrize("ds", ("stats", "ergastf1", "imdb", "joblight"))
def test_saved_perror_reports_meet_protocol_invariants(ds: str):
    gate_path = os.path.join(PERROR_ROOT, ds, "parity_gate.json")
    rep_path = os.path.join(PERROR_ROOT, ds, "perror_report.json")
    if not os.path.exists(rep_path):
        pytest.skip(f"{rep_path} not generated yet")

    with open(gate_path, "r", encoding="utf-8") as fh:
        gate = json.load(fh)
    for m in ("PRICE", "MSCN", "FactorJoin"):
        assert gate[m]["passed"] is True, f"{ds}/{m} parity gate failed"
    assert gate["MSCN"]["max_abs_diff"] <= 1e-3
    if "max_abs_diff" in gate["PRICE"]:
        assert gate["PRICE"]["max_abs_diff"] <= 1e-3

    with open(rep_path, "r", encoding="utf-8") as fh:
        rep = json.load(fh)
    assert rep["n_anomalies"] == 0, f"{ds} had negative-regret anomalies: {rep['anomalies']}"
    assert rep.get("n_fuzz_ties", 0) >= 0
    for ft in rep.get("fuzz_ties", []):
        assert 0.99 <= ft["raw_ratio"] < 1.0
    for m in METHODS:
        d = rep["methods_valid"][m]
        if d["n"] == 0:
            continue
        assert d["p50"] >= 1.0
        assert d["p50"] <= d["p75"] <= d["p90"] <= d["p95"] <= d["p99"] <= d["max"] + 1e-12
        for k, v in d.items():
            if isinstance(v, (int, float)):
                assert math.isfinite(v), f"Non-finite {k}={v} in {ds}/{m}"

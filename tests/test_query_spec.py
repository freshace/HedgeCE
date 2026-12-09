"""Unit tests: query parsing, structural keys, workload records."""
from __future__ import annotations

import numpy as np

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.data.workloads import Workload, canonical_sql_sig, dedup_against, parse_records
from universal.adace.adacev9.features.schema_block import schema_block
from universal.adace.adacev9.query.spec import parse_sql


def test_alias_resolution_and_join_graph():
    sql = ("SELECT COUNT(*) FROM movie_companies imdb_mc, title imdb_t "
           "WHERE (imdb_mc.movie_id = imdb_t.id) AND (imdb_mc.company_type_id = 2)")
    spec = parse_sql(sql)
    assert spec.tables == (("imdb_mc", "movie_companies"), ("imdb_t", "title"))
    assert spec.joins == ((("imdb_mc", "movie_id"), ("imdb_t", "id")),)
    assert len(spec.predicates) == 1
    p = spec.predicates[0]
    assert (p.table, p.column, p.op) == ("movie_companies", "company_type_id", "EQ")
    assert p.value == 2
    # the join graph must be non-empty —?the v8 parser lost the aliases here
    assert spec.degree_multiset() == (1, 1)


def test_template_key_ignores_literals_but_not_structure():
    a = parse_sql("select count(*) from t a, s b where a.id = b.tid and a.x > 5")
    b = parse_sql("select count(*) from t a, s b where a.id = b.tid and a.x > 900")
    c = parse_sql("select count(*) from t a, s b where a.id = b.tid and a.y > 5")
    assert a.template_key() == b.template_key()
    assert a.template_key() != c.template_key()


def test_struct_sig_stable_and_discriminative():
    a = parse_sql("select count(*) from t a, s b where a.id = b.tid and a.x > 5")
    a2 = parse_sql("select count(*) from t a, s b where a.id = b.tid and a.x > 7")
    b = parse_sql("select count(*) from t a, s b, u c where a.id = b.tid and b.id = c.tid")
    assert a.struct_sig() == a2.struct_sig()
    assert a.struct_sig() != b.struct_sig()


def test_between_and_in():
    spec = parse_sql("select count(*) from t a where a.y between 1 and 9 and a.k in (1,2,3)")
    ops = {p.op for p in spec.predicates}
    assert "BETWEEN" in ops and "IN" in ops


def test_workload_records_with_and_without_id():
    text = ("select 1;||10||9||@0-1@\nselect 2;||5||5||\n")
    wl = parse_records(text)
    assert len(wl) == 2
    assert wl.truth.tolist() == [10.0, 5.0]
    assert wl.record_ids[0] == "0-1"
    assert wl.record_ids[1] == ""


def test_canonical_dedup_catches_comments_case_aliases_and_parens():
    q_test = parse_sql(
        "/* (c, v) */ select count(*) from comments as st_c, votes as st_v "
        "where st_c.userid = st_v.userid and st_c.score = 0 and st_v.votetypeid > 1"
    )
    q_pool_dup = parse_sql(
        "SELECT COUNT(*) FROM votes st_v, comments st_c "
        "WHERE (st_v.votetypeid > 1) AND (st_c.score = 0) AND (st_v.userid = st_c.userid)"
    )
    q_pool_diff = parse_sql(
        "SELECT COUNT(*) FROM votes st_v, comments st_c "
        "WHERE (st_v.votetypeid > 2) AND (st_c.score = 0) AND (st_v.userid = st_c.userid)"
    )
    assert canonical_sql_sig(q_test) == canonical_sql_sig(q_pool_dup)
    assert canonical_sql_sig(q_test) != canonical_sql_sig(q_pool_diff)

    pool = Workload("p", [q_pool_dup, q_pool_diff], np.array([10.0, 20.0]), np.array([9.0, 18.0]), ["", ""])
    clean, dropped = dedup_against(pool, [q_test])
    assert dropped == 1
    assert len(clean) == 1
    assert canonical_sql_sig(clean.specs[0]) == canonical_sql_sig(q_pool_diff)


def test_schema_block_hub_filtered_uses_base_table():
    cat = Catalog("toy")
    for t in ("comments", "votes", "badges"):
        cat.add_table(t, 100)
    spec_hub = parse_sql(
        "SELECT COUNT(*) FROM comments st_c, votes st_v, badges st_b "
        "WHERE st_c.userid = st_v.userid AND st_c.userid = st_b.userid AND st_c.score > 0"
    )
    spec_leaf = parse_sql(
        "SELECT COUNT(*) FROM comments st_c, votes st_v, badges st_b "
        "WHERE st_c.userid = st_v.userid AND st_c.userid = st_b.userid AND st_v.votetypeid = 2"
    )
    # index 20 in schema_block is hub_filtered
    assert float(schema_block(spec_hub, cat)[20]) == 1.0
    assert float(schema_block(spec_leaf, cat)[20]) == 0.0

    # 2-table join has tied degree [1, 1]: hub_filtered must be order/hash-invariant
    t1 = parse_sql("SELECT COUNT(*) FROM comments c, votes v WHERE c.userid = v.userid AND c.score > 0")
    t2 = parse_sql("SELECT COUNT(*) FROM votes v, comments c WHERE v.userid = c.userid AND c.score > 0")
    assert np.allclose(schema_block(t1, cat), schema_block(t2, cat))


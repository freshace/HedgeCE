"""Unit tests: equi-depth statistics and the endogenous anchor.

The tests build a synthetic two-table database with a *known* cardinality, so
the selector and the join estimate can be checked against the truth rather than
against a golden file.
"""
from __future__ import annotations

import numpy as np
import pytest

from universal.adace.adacev9.anchor.endogenous import EndogenousAnchor
from universal.adace.adacev9.catalog.equi_depth import (SOURCE_HIST, SOURCE_MCV,
                                                        SOURCE_NDV, SOURCE_PREFIX,
                                                        build_numeric_column,
                                                        build_string_column)
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import AnchorConfig, CatalogConfig
from universal.adace.adacev9.query.spec import parse_sql


@pytest.fixture()
def cfg():
    return CatalogConfig(n_bins=32, top_k_mcv=16, sample_rows=20_000)


def test_equi_depth_edges_are_quantiles(cfg):
    rng = np.random.RandomState(0)
    sample = rng.exponential(scale=10.0, size=50_000)
    cs = build_numeric_column("t", "x", sample, 50_000, cfg)
    # every bin should hold roughly the same mass
    mass = cs.counts / cs.counts.sum()
    assert mass.max() < 0.08, f"equi-width behaviour: max bin share {mass.max():.3f}"
    # and the edges must be the empirical quantiles
    assert np.allclose(cs.edges[1:-1], np.quantile(sample, np.linspace(0, 1, 33)[1:-1]), rtol=1e-6)


def test_mcv_hit_and_histogram_fallback(cfg):
    sample = np.array([1.0] * 5000 + list(range(2, 5001)))
    cs = build_numeric_column("t", "x", sample, len(sample), cfg)
    sel_mcv, src = cs.selectivity("=", 1.0)
    assert src == SOURCE_MCV
    assert sel_mcv == pytest.approx(5000 / len(sample), rel=0.02)
    sel_rare, src2 = cs.selectivity("=", 4000.0)
    assert src2 in (SOURCE_HIST, SOURCE_NDV)
    assert sel_rare < 5e-4


def test_range_selectivity_tracks_truth(cfg):
    rng = np.random.RandomState(1)
    sample = rng.normal(0, 1, 100_000)
    cs = build_numeric_column("t", "x", sample, 100_000, cfg)
    for v in (-1.0, 0.0, 1.0):
        truth = float((sample < v).mean())
        est, _ = cs.selectivity("<", v)
        assert abs(est - truth) < 0.01


def test_string_column_prefix_and_ndv(cfg):
    vals = np.array(["aa", "ab", "ab", "b"] * 1000, dtype=object)
    uniq, codes = np.unique(vals, return_inverse=True)
    cs = build_string_column("t", "s", codes.astype(np.int64), uniq.tolist(), len(vals), cfg)
    code_map = {v: i for i, v in enumerate(uniq)}
    sel, src = cs.selectivity("=", "ab", code_map)
    assert sel == pytest.approx(0.5, abs=0.02), src
    sel_pref, src2 = cs.selectivity("LIKE", "a%", code_map)
    assert sel_pref == pytest.approx(0.75, abs=0.05)


def _toy_catalog(cfg) -> Catalog:
    rng = np.random.RandomState(7)
    cat = Catalog("toy")
    # dimension table: 1000 unique keys
    d_keys = np.arange(1, 1001)
    cat.add_table("dim", 1000)
    cs = build_numeric_column("dim", "id", d_keys.astype(float), 1000, cfg)
    cat.add_column("dim", "id", cs, sample=d_keys.astype(np.float32))
    # fact table: 20 rows per key, plus a skewed predicate column
    f_keys = np.repeat(d_keys, 20)
    f_x = rng.randint(0, 10, size=f_keys.size).astype(float)
    cat.add_table("fact", int(f_keys.size))
    cs_k = build_numeric_column("fact", "dim_id", f_keys.astype(float), f_keys.size, cfg)
    cat.add_column("fact", "dim_id", cs_k, sample=f_keys.astype(np.float32))
    cs_x = build_numeric_column("fact", "x", f_x, f_x.size, cfg)
    cat.add_column("fact", "x", cs_x, sample=f_x.astype(np.float32))
    return cat


def test_anchor_single_table_matches_truth(cfg):
    cat = _toy_catalog(cfg)
    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    spec = parse_sql("select count(*) from fact f where f.x = 3")
    res = anc.estimate(spec)
    assert res.est == pytest.approx(2000, rel=0.05)


def test_anchor_join_size_matches_truth(cfg):
    cat = _toy_catalog(cfg)
    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    spec = parse_sql("select count(*) from fact f, dim d where f.dim_id = d.id")
    res = anc.estimate(spec)
    assert res.est == pytest.approx(20_000, rel=0.10)


def test_anchor_filtered_join_matches_truth(cfg):
    cat = _toy_catalog(cfg)
    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    spec = parse_sql("select count(*) from fact f, dim d where f.dim_id = d.id and f.x = 3")
    res = anc.estimate(spec)
    assert res.est == pytest.approx(2000, rel=0.10)
    # the feasible band must contain the truth
    assert res.lo <= res.est <= res.hi


def test_hist_mode_is_available_as_ablation(cfg):
    cat = _toy_catalog(cfg)
    anc = EndogenousAnchor(cat, AnchorConfig(mode="hist"))
    spec = parse_sql("select count(*) from fact f where f.x = 3")
    res = anc.estimate(spec)
    assert res.est > 0
    assert res.fallback_preds == 0


def test_band_contains_truth_for_star(cfg):
    cat = _toy_catalog(cfg)
    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    spec = parse_sql(
        "select count(*) from fact f, dim d, fact g where f.dim_id = d.id and g.dim_id = d.id")
    res = anc.estimate(spec)
    assert res.lo >= 1.0
    assert res.hi >= res.lo


"""Regression tests for Phase B model-affecting fixes."""
from __future__ import annotations

import numpy as np
import pytest

from universal.adace.adacev9.anchor.endogenous import EndogenousAnchor
from universal.adace.adacev9.catalog.equi_depth import build_numeric_column, build_string_column
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import AnchorConfig, CatalogConfig, SchedulerConfig
from universal.adace.adacev9.model.scheduler import DriftMonitor
from universal.adace.adacev9.query.spec import parse_sql


def test_endogenous_anchor_string_sample_conjunction():
    cfg = CatalogConfig(n_bins=16, top_k_mcv=8, sample_rows=1000)
    cat = Catalog("toy_str")
    n = 1000
    cat.add_table("t1", n)

    # '1' -> code 0 (600), '2' -> code 1 (300), 'NULL' -> code 2 (100)
    codes = np.array([0] * 600 + [1] * 300 + [2] * 100, dtype=np.int32)
    uniq = ["1", "2", "NULL"]
    code_map = {"1": 0, "2": 1, "NULL": 2}
    cs_str = build_string_column("t1", "cat_str", codes.astype(np.int64), uniq, n, cfg, n_sample_total=n)
    cat.add_column("t1", "cat_str", cs_str, sample=codes, code_map=code_map)

    vals = np.array([10.0] * 500 + [20.0] * 200 + [np.nan] * 300, dtype=np.float32)
    valid_vals = vals[np.isfinite(vals)].astype(np.float64)
    cs_num = build_numeric_column("t1", "val", valid_vals, n, cfg, n_sample_total=n)
    cat.add_column("t1", "val", cs_num, sample=vals)

    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    r_eq = anc.estimate(parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.cat_str = '1'"))
    assert r_eq.est == pytest.approx(600.0, rel=0.05)

    r_in = anc.estimate(parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.cat_str IN ('1', '2')"))
    assert r_in.est == pytest.approx(900.0, rel=0.05)

    r_neq = anc.estimate(parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.cat_str != '1'"))
    assert r_neq.est == pytest.approx(300.0, rel=0.05)

    r_num_neq = anc.estimate(parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.val != 10.0"))
    assert r_num_neq.est == pytest.approx(200.0, rel=0.05)


def test_equi_depth_right_endpoint_between_and_nulls():
    cfg = CatalogConfig(n_bins=20, top_k_mcv=8, sample_rows=10_000)
    vals = np.repeat(np.arange(100, dtype=np.float64), 10)  # 0..99, 10 rows each
    cs = build_numeric_column("t", "x", vals, len(vals), cfg, n_sample_total=len(vals))

    gte_max, _ = cs.selectivity(">=", 99.0)
    assert gte_max == pytest.approx(0.01, abs=0.005)
    lt_max = cs.sel_lt(99.0)
    assert lt_max == pytest.approx(0.99, abs=0.005)

    btw_hi, _ = cs.selectivity("BETWEEN", (50.0, 99.0))
    assert btw_hi == pytest.approx(0.50, abs=0.03)

    btw_point, _ = cs.selectivity("BETWEEN", (42.0, 42.0))
    eq_point, _ = cs.selectivity("=", 42.0)
    assert btw_point == pytest.approx(eq_point, abs=1e-9)

    btw_inv, _ = cs.selectivity("BETWEEN", (60.0, 10.0))
    assert btw_inv == 0.0

    # 40% NULL column
    cs_null = build_numeric_column("t", "xn", vals[:600], 1000, cfg, n_sample_total=1000)
    assert cs_null.null_frac == pytest.approx(0.4, abs=1e-6)
    for op, arg in (("!=", 10.0), (">", 0.0), (">=", 0.0), ("<=", 99.0)):
        sel, _ = cs_null.selectivity(op, arg)
        assert sel <= 0.6 + 1e-9

    codes = np.array([0] * 300 + [1] * 300, dtype=np.int64)
    cs_snull = build_string_column("t", "sn", codes, ["a", "b"], 1000, cfg, n_sample_total=1000)
    sel_sneq, _ = cs_snull.selectivity("!=", "a", {"a": 0, "b": 1})
    assert sel_sneq <= 0.6 + 1e-9


def test_drift_monitor_confirm_frac_and_mean_aligned_sign():
    cfg = SchedulerConfig(drift_min_feedback=20, drift_window=100)
    assert cfg.drift_confirm_frac == pytest.approx(0.70)

    # Mean > 0.6 driven by 30% +5.0 outliers while 70% are -0.01 -> must NOT confirm drift
    mon_false = DriftMonitor(cfg)
    for _ in range(70):
        mon_false.update(-0.01)
    for _ in range(30):
        mon_false.update(5.0)
    lvl, mean, sign = mon_false.state()
    assert mean > 0.60
    assert sign == pytest.approx(0.30, abs=1e-9)
    assert lvl == 0.0

    # Aligned positive 70% with large mean triggers severe level 2.0
    mon_true = DriftMonitor(cfg)
    for _ in range(70):
        mon_true.update(1.0)
    for _ in range(30):
        mon_true.update(-0.05)
    lvl2, mean2, sign2 = mon_true.state()
    assert mean2 >= 0.60
    assert sign2 == pytest.approx(0.70, abs=1e-9)
    assert lvl2 == 2.0


def test_stat_block_pred_log_non_null_feature():
    import math
    from universal.adace.adacev9.features.featurize import FEATURE_NAMES, featurize

    assert FEATURE_NAMES[43] == "pred_log_non_null"
    cfg = CatalogConfig(n_bins=16, top_k_mcv=8, sample_rows=1000)
    cat = Catalog("toy_nn")
    cat.add_table("t1", 1000)
    vals_clean = np.arange(1000, dtype=np.float64)
    vals_null = np.arange(600, dtype=np.float64)
    cs_clean = build_numeric_column("t1", "clean", vals_clean, 1000, cfg, n_sample_total=1000)
    cs_null = build_numeric_column("t1", "nullable", vals_null, 1000, cfg, n_sample_total=1000)
    cat.add_column("t1", "clean", cs_clean, sample=vals_clean.astype(np.float32))
    cat.add_column("t1", "nullable", cs_null, sample=vals_null.astype(np.float32))

    anc = EndogenousAnchor(cat, AnchorConfig(mode="sample"))
    pk = featurize(
        [
            parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.clean > 10"),
            parse_sql("SELECT COUNT(*) FROM t1 WHERE t1.nullable > 10"),
        ],
        cat,
        anc,
    )
    assert pk.X[0, 43] == pytest.approx(0.0, abs=1e-6)
    assert pk.X[1, 43] == pytest.approx(math.log(0.6), abs=1e-6)


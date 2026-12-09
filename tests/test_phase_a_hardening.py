"""Regression tests for Phase A zero-risk hardening fixes."""
from __future__ import annotations

import numpy as np
import pytest

from universal.adace.adacev9.anchor.endogenous import EndogenousAnchor
from universal.adace.adacev9.catalog.equi_depth import build_numeric_column
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CatalogConfig, MemoryConfig, SchedulerConfig, V9Config
from universal.adace.adacev9.data.workloads import canonical_sql_sig
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.memory.schema_rag import SchemaRAG
from universal.adace.adacev9.model.scheduler import Q1_FAST, MetaScheduler
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import _parse_regex, parse_sql


def test_schema_rag_query_already_scaled_parity():
    rng = np.random.RandomState(42)
    X = np.column_stack([rng.normal(100.0, 50.0, 40), rng.normal(-20.0, 0.5, 40), rng.uniform(0, 1, 40)])
    struct = np.ones(40, dtype=np.int64)
    templ = [f"t{i % 4}" for i in range(40)]
    resid = rng.normal(0.0, 1.0, 40)
    rag = SchemaRAG(MemoryConfig(k=5, min_support=2)).fit(X, struct, templ, resid)

    for i in (0, 7, 19):
        h_raw = rag.query(X[i], struct_key=1, template_key=templ[i], exclude=i)
        h_scaled = rag.query(rag.Z[i], struct_key=1, template_key=templ[i], exclude=i, already_scaled=True)
        assert h_raw.d_knn == pytest.approx(h_scaled.d_knn, abs=1e-5)
        assert h_raw.w_mem == pytest.approx(h_scaled.w_mem, abs=1e-5)
        assert h_raw.sigma == pytest.approx(h_scaled.sigma, abs=1e-5)
        assert h_raw.coverage == h_scaled.coverage
        assert h_raw.template_hit == h_scaled.template_hit


def test_parser_between_in_join_cast_and_regex_parity():
    sql = (
        "SELECT COUNT(*) FROM posts p JOIN users u ON p.owneruserid = u.id "
        "WHERE p.score BETWEEN 10 AND 20 AND p.views = 5::int AND (u.reputation IN (3, 1, 2))"
    )
    sp_ast = parse_sql(sql)
    sp_re = _parse_regex(sql)
    for sp in (sp_ast, sp_re):
        assert {tbl for _, tbl in sp.tables} == {"posts", "users"}
        assert len(sp.joins) == 1
        ops = {(pr.column, pr.op.upper()) for pr in sp.predicates}
        assert ("score", "BETWEEN") in ops
        assert ("views", "EQ") in ops
        assert ("reputation", "IN") in ops

    sql_reordered = (
        "SELECT COUNT(*) FROM posts p JOIN users u ON p.owneruserid = u.id "
        "WHERE p.score BETWEEN 10 AND 20 AND p.views = 5::int AND (u.reputation IN (1, 2, 3))"
    )
    assert canonical_sql_sig(parse_sql(sql)) == canonical_sql_sig(parse_sql(sql_reordered))


def test_scheduler_signals_nonfinite_dkNN_and_zero_threshold():
    sch = MetaScheduler(SchedulerConfig())
    sch.calibrate(np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    ood_inf, _, _ = sch.signals(zmax=0.0, d_knn=np.inf, coverage=True, disagree=0.0, sigma=0.0)
    assert ood_inf is True
    ood_nan, _, _ = sch.signals(zmax=0.0, d_knn=np.nan, coverage=True, disagree=0.0, sigma=0.0)
    assert ood_nan is True
    _, dis_zero_tau, _ = sch.signals(zmax=0.0, d_knn=0.2, coverage=True, disagree=0.01, sigma=0.0)
    assert dis_zero_tau is True


def test_adace_load_restores_cfg_and_predict_one_copies_cached_weights(tmp_path):
    rng = np.random.RandomState(23)
    n_tbl = 600
    a_vals = rng.uniform(0, 100, n_tbl)
    ccfg = CatalogConfig(n_bins=12, top_k_mcv=6, sample_rows=n_tbl)
    col_a = build_numeric_column("t1", "a", a_vals, n_tbl, ccfg)
    cat = Catalog(dataset="tiny")
    cat.add_table("t1", n_tbl)
    cat.add_column("t1", "a", col_a, sample=a_vals)
    specs = [parse_sql(f"SELECT * FROM t1 WHERE t1.a > {v:.2f}") for v in rng.uniform(0, 80, 140)]
    truth = rng.uniform(5.0, 400.0, len(specs))

    cfg = V9Config(dataset="tiny")
    cfg.gate.epochs = 10
    cfg.gate.batch_size = 64
    cfg.scheduler.veto_tau = 0.456
    cfg.scheduler.disagree_tau = 0.123
    sysm = AdaCEv9(cfg, cat)
    sysm.fit(specs, truth, verbose=False, n_folds=3)
    sysm.save(str(tmp_path))

    loaded = AdaCEv9(V9Config(dataset="tiny"), cat).load(str(tmp_path))
    assert loaded.cfg.scheduler.veto_tau == pytest.approx(0.456)
    assert loaded.scheduler.cfg.veto_tau == pytest.approx(0.456)
    assert loaded.cfg.scheduler.disagree_tau == pytest.approx(0.123)

    p1 = loaded.predict_one(specs[0])
    p1.weights[0, 0] = -999.0
    p2 = loaded.predict_one(specs[0])
    assert p2.weights[0, 0] != -999.0
    assert float(p2.weights.sum()) == pytest.approx(1.0, abs=1e-5)


def test_evaluate_metrics_q_gmean_and_cluster_bootstrap_metrics():
    est = np.array([10.0, 40.0, 20.0, 5.0])
    tru = np.array([10.0, 10.0, 10.0, 10.0])
    s = summarize(est, tru)
    expected_log_mae = float(np.mean(np.log(np.array([1.0, 4.0, 2.0, 2.0]))))
    assert s["log_mae"] == pytest.approx(expected_log_mae)
    assert s["q_gmean"] == pytest.approx(np.exp(expected_log_mae))

    base = np.array([20.0, 30.0, 40.0, 50.0, 20.0, 30.0, 40.0, 50.0])
    tr = np.array([10.0] * 8)
    cl = ["c0", "c0", "c1", "c1", "c2", "c2", "c3", "c3"]
    for m in ("log_mae", "q90", "q95", "q99", "median", "mean"):
        res = cluster_bootstrap_delta(est.repeat(2), base, tr, np.array(cl), n_boot=100, seed=0, stat=m)
        assert np.isfinite(res["delta"])
        assert 0.0 <= res["p_boot"] <= 1.0


def test_scheduler_decide_use_fast_weights_convex_and_tree():
    gate_w = np.array([0.1, 0.5, 0.2, 0.2])

    sch_c = MetaScheduler(SchedulerConfig(q1_policy="convex", enable_ood_override=False))
    sch_c.calibrate(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]), np.array([0.01, 0.02, 0.03]))
    sch_c.fast_weights = np.array([0.25, 0.60, 0.15])

    dec_fast = sch_c.decide(
        zmax=0.2, d_knn=0.05, coverage=True, template_hit=True,
        disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None,
        use_fast_weights=True,
    )
    assert dec_fast.quadrant == Q1_FAST
    assert dec_fast.weights == pytest.approx(np.array([0.0, 0.25, 0.60, 0.15]))

    dec_portable = sch_c.decide(
        zmax=0.2, d_knn=0.05, coverage=True, template_hit=True,
        disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None,
    )
    assert dec_portable.quadrant == Q1_FAST
    assert dec_portable.weights == pytest.approx(np.array([0.1, 0.5, 0.2, 0.0]) / 0.8)

    sch_l = MetaScheduler(SchedulerConfig(q1_policy="L", enable_ood_override=False))
    sch_l.calibrate(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]), np.array([0.01, 0.02, 0.03]))
    dec_l = sch_l.decide(
        zmax=0.2, d_knn=0.05, coverage=True, template_hit=True,
        disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None,
        use_fast_weights=True,
    )
    assert dec_l.quadrant == Q1_FAST
    assert dec_l.weights == pytest.approx(np.array([0.0, 1.0, 0.0, 0.0]))


def test_featurize_negative_anchor_override_clamped_consistently():
    cat = Catalog("tiny")
    sample = np.arange(1, 201, dtype=np.float32)
    cs = build_numeric_column("t", "id", sample, 200, CatalogConfig(n_bins=8))
    cat.add_table("t", 200)
    cat.add_column("t", "id", cs, sample=sample)
    anc = EndogenousAnchor(cat)
    specs = [parse_sql("SELECT COUNT(*) FROM t WHERE t.id = 5"),
             parse_sql("SELECT COUNT(*) FROM t WHERE t.id <= 40")]
    ov = np.array([-2.0, 1.5], dtype=np.float64)
    pack = featurize(specs, cat, anc, anchor_log_override=np.maximum(ov, 0.0))
    assert np.all(pack.anchor_log >= 0.0)
    assert np.allclose(pack.X[:, 22], pack.anchor_log, atol=1e-12)

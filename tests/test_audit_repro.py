"""Regression tests for quantile ladder, seed wiring, and ablation mechanics."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from universal.adace.adacev9.ablate import run as run_ablation
from universal.adace.adacev9.catalog.equi_depth import build_numeric_column
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, CatalogConfig, GateConfig, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, summarize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql


def test_summarize_full_quantile_ladder():
    rng = np.random.RandomState(0)
    truth = np.exp(rng.uniform(1.0, 10.0, size=500))
    est = truth * np.exp(rng.normal(0.0, 0.8, size=500))
    s = summarize(est, truth)
    for k in ("q_median", "q_p50", "q_p75", "q_p90", "q_p95", "q_p99", "q_max"):
        assert k in s and np.isfinite(s[k])
    assert s["q_p50"] == s["q_median"]
    assert 1.0 <= s["q_p50"] <= s["q_p75"] <= s["q_p90"] <= s["q_p95"] <= s["q_p99"] <= s["q_max"]


def test_seed_wiring_is_reproducible_and_sensitive():
    rng = np.random.RandomState(42)
    n_tbl = 600
    a_vals = rng.uniform(0, 100, n_tbl)
    id_vals = np.arange(n_tbl, dtype=np.float64)
    ccfg = CatalogConfig(n_bins=12, top_k_mcv=8, sample_rows=n_tbl)
    cat = Catalog("toy_seed")
    cat.add_table("t1", n_tbl)
    cat.add_column("t1", "a", build_numeric_column("t1", "a", a_vals, n_tbl, ccfg), sample=a_vals)
    cat.add_column("t1", "id", build_numeric_column("t1", "id", id_vals, n_tbl, ccfg), sample=id_vals)
    specs = [parse_sql(f"SELECT * FROM t1 WHERE t1.a > {v:.2f}") for v in rng.uniform(5, 80, 160)]
    truth = rng.uniform(5.0, 500.0, len(specs))

    def _fit_pred(seed_val: int) -> np.ndarray:
        cfg = V9Config(dataset="toy_seed", seeds=(seed_val,))
        cfg.gate.seed = int(seed_val)
        cfg.gate.epochs = 12
        cfg.gate.batch_size = 64
        m = AdaCEv9(cfg, cat)
        m.fit(specs[:120], truth[:120], verbose=False, n_folds=3)
        return m.predict(specs[120:]).y_log

    y42_a = _fit_pred(42)
    y42_b = _fit_pred(42)
    y43 = _fit_pred(43)
    assert float(np.max(np.abs(y42_a - y42_b))) == 0.0
    assert float(np.max(np.abs(y42_a - y43))) > 1e-4


def test_ablate_variants_unscaled_scheduler_and_softmax():
    cat = Catalog.load(os.path.join(CATALOG_ROOT, "stats"))
    test = load_workload("stats", "test")
    pool, _ = dedup_against(load_workload("stats", "finetune"), test.specs)
    pool = pool.subset(np.linspace(0, len(pool) - 1, 160).astype(np.int64))

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = os.path.join(tmp, "stats")
        os.makedirs(os.path.join(run_dir, "model"), exist_ok=True)
        cfg = V9Config(dataset="stats", seeds=(42,))
        cfg.gate.seed = 42
        cfg.gate.epochs = 10
        cfg.gate.batch_size = 64
        sysm = AdaCEv9(cfg, cat)
        sysm.fit(pool.specs, pool.truth, verbose=False, n_folds=3)
        sysm.save(os.path.join(run_dir, "model"))
        cfg.dump(os.path.join(run_dir, "config.json"))

        out = run_ablation("stats", epochs=10, results_root=tmp, verbose=False, pool_limit=160, n_boot=50)
        for vname in ("full", "with_sigmoid", "with_q3q4", "softmax_gate", "no_memory", "no_rag_all",
                      "memory_zscore_off", "no_scheduler",
                      "experts_equal", "l_only", "t2_only", "n_only", "anchor_only", "memory_only"):
            assert vname in out["variants"]
            assert np.isfinite(out["variants"][vname]["cvar_log"])
            assert "q_p95" in out["variants"][vname]
        assert "softmax_gate" in out["significance_vs_full"]
        assert "memory_zscore_off" in out["significance_vs_full"]
        assert "p_holm_cvar" in out["significance_vs_full"]["with_sigmoid"]
        assert "p_holm_cvar" in out["significance_vs_full"]["with_q3q4"]


def test_cluster_bootstrap_identical_arrays_has_p_one():
    est = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    truth = np.array([12.0, 18.0, 35.0, 38.0, 55.0, 58.0])
    groups = np.array([0, 0, 1, 1, 2, 2])
    rec = cluster_bootstrap_delta(est, est, truth, groups, n_boot=100, seed=42, stat="cvar_log")
    assert rec["delta"] == 0.0
    assert rec["p_boot"] == 1.0
    rec_m = cluster_bootstrap_delta(est, est, truth, groups, n_boot=100, seed=42, stat="median")
    assert rec_m["delta"] == 0.0
    assert rec_m["p_boot"] == 1.0

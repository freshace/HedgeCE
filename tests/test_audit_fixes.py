"""Tests for post-audit fixes: schema-driven catalog discovery and true 4-way X+EqualLog."""
from __future__ import annotations

import json
import os
import pickle
import types

import numpy as np
import pytest
import torch

from universal.adace.adacev9.catalog.equi_depth import build_numeric_column
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, DATA_ROOT, CatalogConfig, V9Config
from universal.adace.adacev9.data.workloads import Workload
from universal.adace.adacev9.evaluate_metrics import summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.gate import entmax15, entmax15_1d, entmax15_numpy
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql
from universal.adace.adacev9.tools.build_catalog import discover_schema_columns
from universal.adace.adacev9.tools.train_plugin import _align_finetune_pool, _eval_plugin_test


def test_schema_discovery_covers_stats_without_test_workload():
    cols_by_tbl = discover_schema_columns("stats")
    assert "votes" in cols_by_tbl
    assert "bountyamount" in cols_by_tbl["votes"]
    cat = Catalog.load(os.path.join(CATALOG_ROOT, "stats"))
    for t_name, cols_map in cat.columns.items():
        discovered = cols_by_tbl.get(t_name.lower(), set())
        for c_name in cols_map:
            assert c_name.lower() in discovered, f"Missing {t_name}.{c_name} from schema discovery"


def test_eval_plugin_test_uses_true_4way_equallog():
    rng = np.random.RandomState(7)
    n_tbl = 500
    a_vals = rng.uniform(0.0, 100.0, n_tbl)
    ccfg = CatalogConfig(n_bins=12, top_k_mcv=8, sample_rows=n_tbl)
    cat = Catalog("toy_eql")
    cat.add_table("t1", n_tbl)
    cat.add_column("t1", "a", build_numeric_column("t1", "a", a_vals, n_tbl, ccfg), sample=a_vals)

    specs = [parse_sql(f"SELECT * FROM t1 WHERE t1.a > {v:.2f}") for v in rng.uniform(5.0, 80.0, 140)]
    truth = rng.uniform(10.0, 400.0, len(specs))

    cfg = V9Config(dataset="toy_eql", seeds=(42,), anchor_source="planner")
    cfg.gate.seed = 42
    cfg.gate.epochs = 8
    cfg.gate.batch_size = 32
    sysm = AdaCEv9(cfg, cat)
    tr_yb = np.log(truth[:100]) + rng.normal(0.0, 0.2, 100)
    sysm.fit(specs[:100], truth[:100], verbose=False, n_folds=3, anchor_override=tr_yb)

    te_specs = specs[100:]
    te_truth = truth[100:]
    te_yb = np.log(te_truth) + rng.normal(0.0, 0.3, len(te_specs))
    test_wl = Workload(
        name="toy/test",
        specs=te_specs,
        truth=te_truth,
        ref_est=np.exp(te_yb),
        record_ids=[str(i) for i in range(len(te_specs))],
    )
    # Deliberately set legacy cache.test_Y to bogus extreme values to verify it is NOT used for base_EqualLog
    bogus_legacy_y = np.full((len(te_specs), 3), 1e9, dtype=np.float64)
    cache = types.SimpleNamespace(test_yb=te_yb, test_Y=bogus_legacy_y)

    ev = _eval_plugin_test("stats", "pg", sysm, cache, test_wl, n_boot=50)

    pack = featurize(te_specs, cat, sysm.anchor, anchor_log_override=te_yb)
    st = sysm.prepare(pack, need_memory=False)
    expected_eql_est = np.exp(AdaCEv9._clamp(np.mean(st["cand"], axis=1), pack.lo, pack.hi))
    expected_sum = summarize(expected_eql_est, te_truth)

    assert abs(ev["base_EqualLog"]["q_gmean"] - expected_sum["q_gmean"]) < 1e-9
    assert abs(ev["base_EqualLog"]["q_p95"] - expected_sum["q_p95"]) < 1e-9
    assert ev["base_EqualLog_v8_legacy"]["q_gmean"] > 1e5


def test_entmax15_shift_invariance():
    logits = np.array([[2.5, 1.0, -0.5, -3.0], [0.2, 0.2, 0.2, 0.2]], dtype=np.float32)
    base_t = entmax15(torch.tensor(logits)).numpy()
    base_np = entmax15_numpy(logits)
    assert np.allclose(base_t, base_np, atol=1e-6)
    for shift in (1e4, -1e4):
        sh_logits = logits + np.float32(shift)
        sh_t = entmax15(torch.tensor(sh_logits)).numpy()
        sh_np = entmax15_numpy(sh_logits)
        sh_1d = np.stack([entmax15_1d(row) for row in sh_logits], axis=0)
        for arr in (sh_t, sh_np, sh_1d):
            assert np.all(np.isfinite(arr))
            assert np.allclose(arr.sum(axis=-1), 1.0, atol=1e-5)
            assert np.allclose(arr, base_np, atol=1e-5)


def test_predict_one_tracks_q1_policy_mutation():
    rng = np.random.RandomState(11)
    n_tbl = 300
    a_vals = rng.uniform(0.0, 50.0, n_tbl)
    cat = Catalog("toy_q1")
    cat.add_table("t1", n_tbl)
    cat.add_column("t1", "a", build_numeric_column("t1", "a", a_vals, n_tbl, CatalogConfig(n_bins=8, sample_rows=n_tbl)), sample=a_vals)

    specs = [parse_sql(f"SELECT * FROM t1 WHERE t1.a > {v:.2f}") for v in rng.uniform(2.0, 40.0, 90)]
    truth = rng.uniform(5.0, 250.0, len(specs))
    cfg = V9Config(dataset="toy_q1", seeds=(42,))
    cfg.gate.seed = 42
    cfg.gate.epochs = 6
    cfg.gate.batch_size = 32
    sysm = AdaCEv9(cfg, cat)
    sysm.fit(specs[:70], truth[:70], verbose=False, n_folds=3)

    q_spec = specs[75]
    sysm.cfg.scheduler.q1_policy = "tree"
    one_tree = sysm.predict_one(q_spec)
    pack_tree = sysm.predict([q_spec])
    assert np.allclose(one_tree.weights, pack_tree.weights, atol=1e-9)
    assert abs(float(one_tree.y_log[0]) - float(pack_tree.y_log[0])) < 1e-9

    sysm.cfg.scheduler.q1_policy = "linear"
    one_lin = sysm.predict_one(q_spec)
    pack_lin = sysm.predict([q_spec])
    assert np.allclose(one_lin.weights, pack_lin.weights, atol=1e-9)
    assert abs(float(one_lin.y_log[0]) - float(pack_lin.y_log[0])) < 1e-9


def test_align_finetune_pool_backward_avoids_head_duplicates(monkeypatch):
    # Construct synthetic pool where target cardinalities [50, 75] appear in head AND tail
    head_specs = [parse_sql("SELECT * FROM a WHERE a.x = 1"), parse_sql("SELECT * FROM a WHERE a.x = 2")]
    mid_specs = [parse_sql("SELECT * FROM a WHERE a.x = 3")]
    tail_specs = [parse_sql("SELECT * FROM b WHERE b.x = 1"), parse_sql("SELECT * FROM b WHERE b.x = 2")]
    all_specs = head_specs + mid_specs + tail_specs
    pool = Workload(
        name="toy/finetune",
        specs=all_specs,
        truth=np.array([50.0, 75.0, 999.0, 50.0, 75.0], dtype=np.float64),
        ref_est=np.array([10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64),
        record_ids=[str(i) for i in range(len(all_specs))],
    )
    monkeypatch.setattr("universal.adace.adacev9.tools.train_plugin.load_workload", lambda ds, split: pool)
    monkeypatch.setattr("universal.adace.adacev9.tools.train_plugin.os.path.exists", lambda p: False)
    cache = types.SimpleNamespace(
        pool_yt=np.array([50.0, 75.0], dtype=np.float64),
        pool_yb=np.array([2.0, 3.0], dtype=np.float64),
    )
    specs, tr, yb, meta = _align_finetune_pool(cache, "toy_ds", "price")
    assert len(specs) == 2
    assert [sp.base_tables for sp in specs] == [("b",), ("b",)]
    assert meta["matched_rows"] == 2


def test_catalog_build_json_is_schema_mode():
    for ds in ("stats", "imdb", "ergastf1"):
        bj = os.path.join(CATALOG_ROOT, ds, "build.json")
        assert os.path.exists(bj), f"Missing {bj}"
        with open(bj, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        assert data.get("mode") == "schema", f"{ds} build.json mode={data.get('mode')}"
        assert data.get("n_queries") == 0, f"{ds} build.json n_queries={data.get('n_queries')}"

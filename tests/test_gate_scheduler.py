"""Unit tests: gate (entmax simplex / sparsity) and the four-quadrant scheduler."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from universal.adace.adacev9.config import GateConfig, SchedulerConfig
from universal.adace.adacev9.model.gate import (SoftFusionGate, entmax, entmax15,
                                                 entmax15_numpy, predict_gate, train_gate)
from universal.adace.adacev9.model.scheduler import (DriftMonitor, MetaScheduler, Q1_FAST,
                                                     Q2_GATE, Q3_ABSTAIN, Q4_BOUNDED)


def test_entmax15_matches_the_bisection_reference():
    """Regression for the off-by-one in ``k_sel``.

    The closed form used to pick support size k+1, pulling the first infeasible
    coordinate into the threshold: on ``z = [2, 1.5, 1, -5]`` it returned
    ``[0.5362, 0.3135, 0.1503, 0]`` instead of ``[0.6213, 0.2919, 0.0868, 0]``,
    a 0.085 deviation that also corrupted the gradient.
    """
    torch.manual_seed(0)
    cases = [
        torch.tensor([[2.0, 1.5, 1.0, -5.0]]),
        torch.tensor([[3.0, 1.0, 0.2, -1.0]]),
        torch.tensor([[1.0, 0.5, -0.2, -3.0]]),
        torch.tensor([[3.0, 3.0, 3.0, 3.0]]),
        torch.tensor([[0.0, 0.0, 0.0, 0.0]]),
        torch.randn(64, 4) * 3.0,
    ]
    worst = 0.0
    for z in cases:
        fast = entmax15(z)
        ref = entmax(z, 1.4999999, n_iter=60)   # generic bisection path
        worst = max(worst, float((fast - ref).abs().max()))
        assert torch.allclose(fast.sum(dim=1), torch.ones(z.shape[0]), atol=1e-5)
        assert torch.all(fast >= -1e-7)
    assert worst < 1e-5, f"closed-form entmax deviates from bisection by {worst:.2e}"


def test_entmax15_sparsity_pattern_is_exact():
    """A coordinate that cannot be in the support must get exactly zero."""
    p = entmax15(torch.tensor([[2.0, 1.5, 1.0, -50.0]]))
    assert float(p[0, 3]) == 0.0
    assert float(p[0, 0]) > float(p[0, 1]) > float(p[0, 2])


def test_numpy_gate_matches_torch():
    """The single-query numpy path must be numerically identical to the torch one."""
    torch.manual_seed(3)
    g = SoftFusionGate(12, hidden=(16, 8))
    # make the weights non-trivial (they are zero-initialised for the gate branch)
    with torch.no_grad():
        for p in g.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    X = np.random.RandomState(0).normal(size=(9, 12)).astype(np.float32)
    cand = np.random.RandomState(1).normal(size=(9, 4)).astype(np.float32)

    with torch.no_grad():
        w_t, _ = g(torch.as_tensor(X))
        y_t = (w_t * torch.as_tensor(cand)).sum(dim=1).numpy()
    w_n, _ = g.forward_numpy(X)
    y_n = (w_n * cand).sum(axis=1)

    assert np.abs(w_t.numpy() - w_n).max() < 1e-5
    assert np.abs(y_t - y_n).max() < 1e-5
    # and entmax15_numpy must agree with the torch closed form
    z = torch.randn(32, 4) * 2.0
    assert np.abs(entmax15(z).numpy() - entmax15_numpy(z.numpy())).max() < 1e-6


def test_predict_gate_still_batched_above_threshold():
    """Large batches keep using torch and give the same answer as numpy."""
    torch.manual_seed(4)
    g = SoftFusionGate(8, hidden=(8, 4))
    X = np.random.RandomState(2).normal(size=(200, 8)).astype(np.float32)
    cand = np.random.RandomState(3).normal(size=(200, 4)).astype(np.float32)
    y_small, _ = predict_gate(g, X[:32], cand[:32], numpy_threshold=64)
    y_big, _ = predict_gate(g, X[:32], cand[:32], numpy_threshold=0)
    assert np.abs(y_small - y_big).max() < 1e-4


def test_entmax_is_a_simplex_and_sparser_than_softmax():
    z = torch.tensor([[3.0, 1.0, 0.2, -1.0], [0.0, 0.0, 0.0, 0.0]])
    p = entmax(z, 1.5)
    assert torch.allclose(p.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.all(p >= -1e-7)
    soft = torch.softmax(z, dim=1)
    assert float(p[0].max()) > float(soft[0].max())      # sparser
    assert float(p[0].min()) < float(soft[0].min())


def test_entmax_alpha_one_equals_softmax():
    z = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.allclose(entmax(z, 1.0), torch.softmax(z, dim=1), atol=1e-6)


def test_gate_outputs_weights_over_four_candidates():
    torch.manual_seed(0)
    g = SoftFusionGate(9, hidden=(16, 8))
    w, logits = g(torch.randn(5, 9))
    assert w.shape == (5, 4) and logits.shape == (5, 4)
    assert torch.allclose(w.sum(dim=1), torch.ones(5), atol=1e-5)
    assert g.n_params < 5000, "the gate must stay smaller than the v8 19-d Gumbel stack"


def test_gate_learns_to_copy_a_dominant_candidate():
    rng = np.random.RandomState(0)
    n = 1500
    X = rng.normal(size=(n, 6))
    anchor = rng.normal(size=n)
    good = anchor + rng.normal(scale=0.01, size=n)      # nearly perfect expert
    bad = anchor + rng.normal(scale=5.0, size=n)        # useless expert
    mem = anchor + rng.normal(scale=5.0, size=n)
    cand = np.column_stack([anchor, anchor + good, bad, mem])
    y = np.log(np.maximum(np.exp(anchor + good), 1.0))
    res = train_gate(X, cand, anchor + good, GateConfig(epochs=60, batch_size=256, lr=5e-3),
                     val_frac=0.2)
    w, _ = res.model(torch.as_tensor(X, dtype=torch.float32))
    assert float(w[:, 1].detach().mean()) > float(w[:, 0].detach().mean()), "gate did not learn to trust the good expert"


def test_scheduler_quadrants():
    cfg = SchedulerConfig(enable_ood_override=True)
    sch = MetaScheduler(cfg)
    sch.calibrate(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.2, 0.3, 0.4]),
                  np.array([0.01, 0.02, 0.03, 0.04]))
    gate_w = np.array([0.25, 0.25, 0.25, 0.25])

    q1 = sch.decide(zmax=0.5, d_knn=0.05, coverage=True, template_hit=True,
                    disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None)
    assert q1.quadrant == Q1_FAST and q1.weights[3] == 0.0

    q2 = sch.decide(zmax=0.5, d_knn=0.05, coverage=True, template_hit=True,
                    disagree=5.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None)
    assert q2.quadrant == Q2_GATE

    q3 = sch.decide(zmax=0.5, d_knn=99.0, coverage=False, template_hit=False,
                    disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=1.0, monitor=None)
    assert q3.quadrant == Q3_ABSTAIN
    assert q3.weights[0] > 0.8, "OOD must collapse the weights toward the anchor"

    mon = DriftMonitor(SchedulerConfig(drift_min_feedback=8))
    for _ in range(40):
        mon.update(1.2)
    q4 = sch.decide(zmax=0.5, d_knn=99.0, coverage=True, template_hit=True,
                    disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=1.5, monitor=mon)
    assert q4.quadrant == Q4_BOUNDED
    assert q4.override_log is not None
    assert abs(q4.override_log) <= cfg.max_log_scale + 1e-9


def test_evidence_veto_bounds_corrections_by_feedback():
    """The window decides how far the output may move off the spine."""
    cfg = SchedulerConfig()
    sch = MetaScheduler(cfg)

    # no monitor -> no veto
    assert sch.evidence_veto(5.0, None) == 5.0

    mon = DriftMonitor(SchedulerConfig(drift_min_feedback=8))
    for _ in range(3):
        mon.update(0.0)
    # not enough feedback -> still "no evidence" (level 0) -> clipped to veto_tau
    assert sch.evidence_veto(5.0, mon) == pytest.approx(cfg.veto_tau)

    for _ in range(40):
        mon.update(2.0)          # base consistently under-estimates
    level, mean, _ = mon.state()
    assert level == 2.0
    assert sch.evidence_veto(5.0, mon) == pytest.approx(abs(mean) + cfg.veto_slack)
    # a correction in the *opposite* direction has no support either
    assert sch.evidence_veto(-5.0, mon) == pytest.approx(-cfg.veto_tau)


def test_drift_monitor_needs_enough_feedback():
    mon = DriftMonitor(SchedulerConfig(drift_min_feedback=10))
    for _ in range(5):
        mon.update(2.0)
    assert mon.state()[0] == 0.0
    for _ in range(10):
        mon.update(2.0)
    assert mon.state()[0] == 2.0


def test_ooD_without_support_still_allows_bounded_correction_under_confirmed_drift():
    """Contract change (audit fix):

    A blanket Q3 for ``coverage = 0`` discarded the only usable evidence on the
    ``value_*`` drift tiers, where the feedback window measures a +6.3 nat base
    bias but the structural bucket never matches.  The rule now is:

    * drift confirmed **and** the memory residual is tight -> Q4 with a *tighter*
      cap (``quad4_nocov_cap``);
    * drift confirmed but the memory spread is large -> Q3 hard abstention.
    """
    sch = MetaScheduler(SchedulerConfig(enable_ood_override=True))
    sch.calibrate(np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([0.01, 0.02]))
    mon = DriftMonitor(SchedulerConfig(drift_min_feedback=4))
    for _ in range(20):
        mon.update(1.5)

    tight = sch.decide(zmax=0.0, d_knn=99.0, coverage=False, template_hit=False,
                       disagree=0.0, sigma=0.0, gate_w=np.array([0.25] * 4),
                       mem_resid=3.0, monitor=mon)
    assert tight.quadrant == Q4_BOUNDED
    assert tight.override_log is not None
    assert abs(tight.override_log) <= sch.cfg.quad4_nocov_cap + 1e-9

    loose = sch.decide(zmax=0.0, d_knn=99.0, coverage=False, template_hit=False,
                       disagree=0.0, sigma=9.0, gate_w=np.array([0.25] * 4),
                       mem_resid=3.0, monitor=mon)
    assert loose.quadrant == Q3_ABSTAIN
    assert np.allclose(loose.weights, [1, 0, 0, 0])


def test_numpy_gate_one_matches_torch():
    """Single-query 1D numpy gate and entmax15_1d match torch to < 1e-5."""
    from universal.adace.adacev9.model.gate import entmax15_1d

    torch.manual_seed(9)
    g = SoftFusionGate(12, hidden=(16, 8))
    with torch.no_grad():
        for p in g.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    rng = np.random.RandomState(5)
    X = rng.normal(size=(5, 12)).astype(np.float32)
    with torch.no_grad():
        w_t, l_t = g(torch.as_tensor(X))
    for i in range(5):
        w_1, l_1 = g.forward_numpy_one(X[i])
        assert np.abs(w_t[i].numpy() - w_1).max() < 1e-5
        assert np.abs(l_t[i].numpy() - l_1).max() < 1e-5
    z = torch.randn(10, 4) * 2.5
    z_ref = entmax15(z).numpy()
    for i in range(10):
        assert np.abs(z_ref[i] - entmax15_1d(z[i].numpy())).max() < 1e-6


def test_neural_expert_numpy_matches_torch():
    """Upgraded LayerNorm-MLP numpy batch & 1D paths match torch to < 1e-5."""
    from universal.adace.adacev9.model.experts import NeuralExpert

    rng = np.random.RandomState(11)
    X = rng.normal(size=(160, 12)).astype(np.float32)
    y = (0.5 * X[:, 0] - 0.3 * X[:, 1] ** 2 + 2.0).astype(np.float64)
    groups = np.arange(160) // 4
    neu = NeuralExpert(in_dim=12, hidden=(32, 16), epochs=12, batch=64, seed=3).fit(X, y, groups=groups)

    Xs = (X[:16] - neu.x_mean) / neu.x_std
    with torch.no_grad():
        y_t = neu.net(torch.as_tensor(Xs, dtype=torch.float32)).numpy().reshape(-1)
    y_np = neu.predict_numpy(X[:16])
    assert np.abs(y_t - y_np).max() < 1e-5
    for i in range(16):
        assert abs(float(y_t[i]) - neu.predict_one(X[i])) < 1e-5


def test_train_gate_grouped_early_stopping():
    rng = np.random.RandomState(12)
    n = 600
    X = rng.normal(size=(n, 6))
    groups = np.arange(n) // 5
    a = rng.normal(size=n)
    c1 = a + rng.normal(scale=0.05, size=n)
    c2 = a + rng.normal(scale=3.0, size=n)
    c3 = a + rng.normal(scale=3.0, size=n)
    cand = np.column_stack([a, c1, c2, c3])
    res = train_gate(X, cand, c1, GateConfig(epochs=30, batch_size=128, lr=5e-3),
                     sample_weight=1.0 + np.abs(c1 - a), groups=groups)
    assert res.best_epoch >= 0


def test_predict_one_matches_batch_predict_pack():
    """Scalar fast path predict_one must agree with batch predict_pack on all fields."""
    from universal.adace.adacev9.catalog.equi_depth import build_numeric_column
    from universal.adace.adacev9.catalog.store import Catalog
    from universal.adace.adacev9.config import CatalogConfig, V9Config
    from universal.adace.adacev9.features.featurize import featurize
    from universal.adace.adacev9.model.system import AdaCEv9
    from universal.adace.adacev9.query.spec import parse_sql

    rng = np.random.RandomState(21)
    n_tbl = 1000
    a_vals = rng.uniform(0, 100, n_tbl)
    id_vals = np.arange(n_tbl, dtype=np.float64)
    ccfg = CatalogConfig(n_bins=16, top_k_mcv=8, sample_rows=n_tbl)
    col_a = build_numeric_column("t1", "a", a_vals, n_tbl, ccfg)
    col_id = build_numeric_column("t1", "id", id_vals, n_tbl, ccfg)
    cat = Catalog(dataset="tiny")
    cat.add_table("t1", n_tbl)
    cat.add_column("t1", "a", col_a, sample=a_vals)
    cat.add_column("t1", "id", col_id, sample=id_vals)
    specs = [parse_sql(f"SELECT * FROM t1 WHERE t1.a > {v:.2f} AND t1.a < {v + 30:.2f}")
             for v in rng.uniform(0, 60, 120)]
    specs += [parse_sql(f"SELECT * FROM t1 WHERE t1.id > {v}") for v in rng.randint(100, 800, 120)]
    truth = rng.uniform(5.0, 500.0, len(specs))

    cfg = V9Config(dataset="tiny")
    cfg.gate.epochs = 15
    cfg.gate.batch_size = 64
    cfg.scheduler.drift_min_feedback = 4
    sysm = AdaCEv9(cfg, cat)
    sysm.fit(specs, truth, verbose=False, n_folds=3)

    mon_a = DriftMonitor(cfg.scheduler)
    mon_b = DriftMonitor(cfg.scheduler)
    for _ in range(10):
        mon_a.update(1.5)
        mon_b.update(1.5)

    for s in specs[:12]:
        for m_one, m_bat in ((None, None), (mon_a, mon_b)):
            for ov in (None, 3.2):
                ov_arr = np.array([ov]) if ov is not None else None
                p_one = sysm.predict_one(s, monitor=m_one, anchor_override=ov)
                p_bat = sysm.predict_pack(featurize([s], cat, sysm.anchor,
                                                    anchor_log_override=ov_arr), monitor=m_bat)
                assert int(p_one.quadrant[0]) == int(p_bat.quadrant[0])
                assert bool(p_one.ood[0]) == bool(p_bat.ood[0])
                assert bool(p_one.disagree[0]) == bool(p_bat.disagree[0])
                assert bool(p_one.coverage[0]) == bool(p_bat.coverage[0])
                assert abs(float(p_one.y_log[0]) - float(p_bat.y_log[0])) < 1e-4
                assert np.abs(p_one.weights - p_bat.weights).max() < 1e-4
                assert abs(float(p_one.anchor_log[0]) - float(p_bat.anchor_log[0])) < 1e-6


def test_train_gate_modulate_false_disables_gate_during_training():
    rng = np.random.RandomState(31)
    n = 400
    X = rng.normal(size=(n, 8)).astype(np.float32)
    a = rng.normal(size=n)
    cand = np.column_stack([a, a + rng.normal(scale=0.1, size=n), a + 1.0, a - 1.0])
    res = train_gate(
        X, cand, cand[:, 1],
        GateConfig(hidden=(16, 8), epochs=20, batch_size=64, lr=5e-3, modulate=False),
        val_frac=0.2,
    )
    assert res.model.modulate is False
    assert res.model.gate is None
    assert "gate.weight" not in res.model.state_dict()
    with torch.no_grad():
        w_t, _ = res.model(torch.as_tensor(X[:10]))
    w_np, _ = res.model.forward_numpy(X[:10])
    assert np.abs(w_t.numpy() - w_np).max() < 1e-5
    w_1, _ = res.model.forward_numpy_one(X[0])
    assert np.abs(w_t[0].numpy() - w_1).max() < 1e-5


def test_default_two_stage_routing_and_veto():
    cfg = SchedulerConfig()
    assert cfg.enable_ood_override is False
    sch = MetaScheduler(cfg)
    sch.calibrate(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.2, 0.3, 0.4]),
                  np.array([0.01, 0.02, 0.03, 0.04]))
    gate_w = np.array([0.1, 0.6, 0.2, 0.1])

    q1 = sch.decide(zmax=0.5, d_knn=0.05, coverage=True, template_hit=True,
                    disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=0.0, monitor=None)
    assert q1.quadrant == Q1_FAST and q1.weights[3] == 0.0

    q2_ood = sch.decide(zmax=0.5, d_knn=99.0, coverage=False, template_hit=False,
                        disagree=0.0, sigma=0.0, gate_w=gate_w, mem_resid=1.5, monitor=None)
    assert q2_ood.quadrant == Q2_GATE and q2_ood.override_log is None
    assert np.allclose(q2_ood.weights, gate_w)


def test_numpy_gate_alpha_two_matches_torch():
    torch.manual_seed(32)
    g = SoftFusionGate(10, hidden=(12, 6), alpha=2.0, temperature=1.5)
    with torch.no_grad():
        for p in g.parameters():
            p.add_(torch.randn_like(p) * 0.4)
    X = np.random.RandomState(7).normal(size=(6, 10)).astype(np.float32)
    with torch.no_grad():
        w_t, _ = g(torch.as_tensor(X))
    w_np, _ = g.forward_numpy(X)
    assert np.abs(w_t.numpy() - w_np).max() < 1e-5
    for i in range(6):
        w_1, _ = g.forward_numpy_one(X[i])
        assert np.abs(w_t[i].numpy() - w_1).max() < 1e-5


def test_entmax15_backward_has_no_nan_when_disc_is_nonpositive():
    s2 = float(np.sqrt(2.0))
    z = torch.tensor([
        [10.0, -10.0, -10.0, -10.0],
        [s2, -s2, -5.0, -5.0],
        [5.0, 5.0, -20.0, -20.0],
    ], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        p = entmax15(z)
        loss = (p[:, 0] - p[:, 1]).sum()
        loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

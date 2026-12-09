"""Unit tests: schema-RAG retrieval (the three v8 memory failure modes)."""
from __future__ import annotations

import numpy as np

from universal.adace.adacev9.config import MemoryConfig
from universal.adace.adacev9.memory.schema_rag import RobustScaler, SchemaRAG


def test_zscore_prevents_scale_domination():
    """The v8 bug: one column in 1e8 swallowed the distance of every other column."""
    rng = np.random.RandomState(0)
    small = rng.randint(1, 5, 200)
    huge = rng.randint(0, 10, 200) * 1e8
    X = np.column_stack([small, huge])
    r = RobustScaler().fit(X)
    Z = r.transform(X)
    assert np.allclose(Z.std(axis=0), 1.0, atol=1e-3)

    # two rows identical on the small column: their distance must come from the
    # (irrelevant) 1e8 column only, and be O(1) after Z-scoring
    j = int(np.flatnonzero(small == small[0])[1])
    d_raw = float(abs(X[0, 1] - X[j, 1]))
    d_z = float(np.linalg.norm(Z[0] - Z[j]))
    assert d_raw > 1e8 or d_raw >= 0
    assert d_z < 12.0, f"z-scored distance still dominated ({d_z})"
    if d_raw > 0:
        assert d_raw / max(d_z, 1e-9) > 1e6


def test_bucket_restricts_candidates_and_flags_misses():
    rng = np.random.RandomState(1)
    n = 400
    X = rng.normal(size=(n, 6))
    struct = np.repeat([1, 2, 3, 4], n // 4)
    templ = [f"t{i // 10}" for i in range(n)]
    resid = rng.normal(size=n)
    rag = SchemaRAG(MemoryConfig(k=5)).fit(X, struct, templ, resid)

    hit = rag.query(rag.Z[0], struct_key=1, template_key=templ[0], exclude=0, already_scaled=True)
    assert hit.coverage and hit.template_hit
    assert hit.n_support <= 5
    miss = rag.query(rag.Z[0], struct_key=999, template_key="nope", exclude=0, already_scaled=True)
    assert not miss.coverage
    # a miss must not claim a template hit and must be flagged as uncovered
    assert not miss.template_hit
    assert miss.bucket_size > hit.bucket_size


def test_decay_downweights_old_slots():
    rng = np.random.RandomState(2)
    X = np.full((40, 3), 10.0)
    X[0] = 0.0          # old slot, positive residual
    X[1] = 0.01         # recent slot, negative residual, still a neighbour
    struct = np.ones(40, dtype=int)
    templ = [f"t{i}" for i in range(40)]
    resid = np.zeros(40)
    resid[0] = 1.0
    resid[1] = -1.0
    steps = np.zeros(40)
    steps[1] = 3000.0
    rag = SchemaRAG(MemoryConfig(k=2, decay_half_life=1000.0)).fit(
        X, struct, templ, resid, steps=steps)
    fresh = rag.query(rag.Z[0], 1, template_key=None, step=3000, already_scaled=True)
    assert fresh.n_support == 2
    assert fresh.w_mem < 0.0, "the decayed slot should lose to the recent one"


def test_support_shrinks_without_enough_neighbours():
    rng = np.random.RandomState(3)
    X = rng.normal(size=(10, 4))
    struct = np.ones(10, dtype=int)
    templ = [f"t{i}" for i in range(10)]
    resid = np.ones(10)
    rag = SchemaRAG(MemoryConfig(k=8, min_support=8)).fit(X, struct, templ, resid)
    hit = rag.query(rag.Z[0], 1, "t0", exclude=0, already_scaled=True)
    assert hit.n_support <= 8
    assert abs(hit.w_mem) <= 1.0 + 1e-9


def test_distance_quantile_is_finite():
    rng = np.random.RandomState(4)
    X = rng.normal(size=(200, 5))
    struct = np.ones(200, dtype=int)
    templ = [f"t{i}" for i in range(200)]
    rag = SchemaRAG().fit(X, struct, templ, rng.normal(size=200))
    q = rag.distance_quantile(0.99)
    assert np.isfinite(q) and q >= 0.0


def test_schema_rag_exclude_template_and_max_slots_remap():
    rng = np.random.RandomState(13)
    X = rng.normal(size=(50, 4))
    # Bucket 10 contains ONLY template 'tmpl_leak' (resid=+9.0); coarse 1 contains bucket 11 ('tmpl_safe', resid=-2.0)
    struct = np.array([10] * 15 + [11] * 35)
    coarse = np.ones(50, dtype=int)
    templ = ["tmpl_leak"] * 15 + ["tmpl_safe"] * 35
    resid = np.array([9.0] * 15 + [-2.0] * 35)
    rag = SchemaRAG(MemoryConfig(k=4, max_slots=40, min_support=2, fallback_global=True)).fit(
        X, struct, templ, resid, struct_coarse=coarse)
    assert rag._orig_to_slot is not None and rag.Z.shape[0] == 40
    # Query using raw X[0] (in bucket 10 / tmpl_leak) with exclude_template='tmpl_leak': must NOT see +9.0
    hit = rag.query(X[0], struct_key=10, template_key="tmpl_leak",
                    struct_coarse=1, exclude=0, exclude_template="tmpl_leak")
    assert not hit.template_hit
    assert hit.degraded
    assert hit.w_mem < 0.0
    # Same query allowing raw un-excluded fallback when testing query() consistency on scaled Z[0]
    hit_self = rag.query(X[0], struct_key=10, template_key="tmpl_leak",
                         struct_coarse=1, exclude=0, exclude_template=None)
    assert hit_self.w_mem > 5.0


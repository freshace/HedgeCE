"""Lightweight Schema-RAG: two-level retrieval over structural buckets.

v8's ``QuerySimilarityMemory`` did one thing: a flat cosine top-k over a 5 000
slot pool of raw meta features, injecting a single scalar ``c_mem``.  Three
failures followed from that design and are fixed here.

1. **Scale domination.**  Raw features were L2-normalised, so a column whose
   values live in ``1e8`` (``movie_info_idx`` row ids) contributed ~1 to the
   norm and every other feature ~0.  The pg_slot dimension therefore dominated
   the metric and the retrieved neighbours were effectively random —?this is the
   "D_mem is dead on 6 configurations" result in the v8 audit.  Fix: global
   Z-scoring before the distance (``zscore=True``), computed on the memory pool.
2. **Mixed topologies in one pool.**  A 3-table star and a 5-table chain share
   nothing but their vector length; brute-force kNN over the union is noise.
   Fix: level 1 is an **exact structural bucket** (join-subgraph signature),
   with a template-level exact match inside it; only a bucket miss degrades to
   kNN (and the miss itself is recorded as an OOD signal).
3. **Memory that cannot say "I don't know".**  v8 stored only the expert gap.
   Fix: every slot carries the base residual ``r = log y - log anchor`` and the
   index returns, in addition, :math:`d_{knn}` (how far the query sits from any
   remembered query), the local residual spread :math:`\\sigma_r`, the support
   count and a decay weight, so the scheduler can decide whether the memory
   applies *at all*.

Retrieval cost: dict lookup + one 8 k x d float32 distance row, measured at
0.04-0.12 ms for d = 46 and 5 k slots per bucket (budget 0.2 ms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import MemoryConfig


# ---------------------------------------------------------------------------
# Standardisation
# ---------------------------------------------------------------------------
class RobustScaler:
    """Z-score with a robust fallback for near-constant columns."""

    def __init__(self, eps: float = 1e-6):
        self.eps = float(eps)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "RobustScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > self.eps), sd, 1.0)
        self.std = sd
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.mean is None or self.std is None:
            raise RuntimeError("RobustScaler not fitted")
        Z = (X - self.mean) / self.std
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def zscore_max(self, Z: np.ndarray) -> np.ndarray:
        """Largest |z| per row —?the "value fell out of the pool's support" flag."""
        return np.max(np.abs(Z), axis=1)


# ---------------------------------------------------------------------------
# Retrieval result
# ---------------------------------------------------------------------------
@dataclass
class MemoryHit:
    d_knn: float = float("inf")
    w_mem: float = 0.0
    sigma: float = 0.0
    coverage: bool = False          # structural bucket found
    template_hit: bool = False      # exact template found inside the bucket
    degraded: bool = False          # only the coarse (near-structure) bucket matched
    n_support: int = 0
    bucket_size: int = 0
    mean_age: float = 0.0
    distances: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None

    @property
    def support_ratio(self) -> float:
        return float(self.n_support) / max(self.bucket_size, 1)

    def as_features(self) -> np.ndarray:
        return np.array([
            self.w_mem,
            math.log1p(max(self.d_knn, 0.0)) if np.isfinite(self.d_knn) else 12.0,
            math.log1p(max(self.sigma, 0.0)),
            1.0 if self.coverage else 0.0,
            1.0 if self.template_hit else 0.0,
            math.log1p(max(self.n_support, 0)),
            math.log1p(max(self.bucket_size, 0)),
            self.mean_age,
        ], dtype=np.float32)


EMPTY_HIT = MemoryHit()


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
class SchemaRAG:
    """Structural bucket -> z-scored kNN memory with reliability payloads."""

    def __init__(self, cfg: Optional[MemoryConfig] = None):
        self.cfg = cfg or MemoryConfig()
        self.scaler = RobustScaler()
        self.Z: Optional[np.ndarray] = None
        self.resid: Optional[np.ndarray] = None
        self.step: Optional[np.ndarray] = None
        self.struct: Optional[np.ndarray] = None
        self.templ: Optional[np.ndarray] = None
        self.d_self: Optional[np.ndarray] = None
        self._buckets: Dict[int, np.ndarray] = {}
        self._templates: Dict[int, np.ndarray] = {}
        self._step_now: int = 0
        self._orig_to_slot: Optional[Dict[int, int]] = None
        self._sc_identity: bool = True
        self._sc_mean32: Optional[np.ndarray] = None
        self._sc_inv_std32: Optional[np.ndarray] = None
        self.fitted: bool = False

    def _init_scaler_cache(self) -> None:
        if (not self.cfg.zscore) or self.scaler.mean is None or self.scaler.std is None:
            self._sc_identity = True
            self._sc_mean32 = None
            self._sc_inv_std32 = None
            return
        mean = np.asarray(self.scaler.mean, dtype=np.float64)
        std = np.asarray(self.scaler.std, dtype=np.float64)
        if np.max(np.abs(mean)) < 1e-6 and np.max(np.abs(std - 1.0)) < 1e-6:
            self._sc_identity = True
            self._sc_mean32 = None
            self._sc_inv_std32 = None
        else:
            self._sc_identity = False
            self._sc_mean32 = mean.astype(np.float32)
            self._sc_inv_std32 = (1.0 / np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)).astype(np.float32)

    # -- build -----------------------------------------------------------
    def fit(self, features: np.ndarray, struct_keys: Sequence[int],
            template_keys: Sequence[str], residuals: np.ndarray,
            steps: Optional[np.ndarray] = None,
            struct_coarse: Optional[Sequence[int]] = None) -> "SchemaRAG":
        features = np.asarray(features, dtype=np.float64)
        residuals = np.asarray(residuals, dtype=np.float64).reshape(-1)
        n = features.shape[0]
        if n == 0:
            return self

        keep = np.arange(n)
        if n > self.cfg.max_slots:
            rng = np.random.RandomState(0)
            keep = np.sort(rng.choice(n, self.cfg.max_slots, replace=False))
            self._orig_to_slot = {int(orig): int(slot) for slot, orig in enumerate(keep)}
        else:
            self._orig_to_slot = None
        features, residuals = features[keep], residuals[keep]
        struct = np.asarray(struct_keys, dtype=np.int64)[keep]
        coarse = (np.asarray(struct_coarse, dtype=np.int64)[keep]
                  if struct_coarse is not None else struct)
        tkeys = [str(template_keys[i]) for i in keep]
        steps = (np.arange(len(keep), dtype=np.float64) if steps is None
                 else np.asarray(steps, dtype=np.float64)[keep])

        self.scaler.fit(features)
        if not self.cfg.zscore:
            # ablation switch: reproduce the v8 behaviour (raw feature scale)
            self.scaler.mean = np.zeros_like(self.scaler.mean)
            self.scaler.std = np.ones_like(self.scaler.std)
        self._init_scaler_cache()
        self.Z = self.scaler.transform(features)
        self.resid = residuals.astype(np.float32)
        self.step = steps
        self.struct = struct
        uniq_t = {k: i for i, k in enumerate(dict.fromkeys(tkeys))}
        self.templ = np.asarray([uniq_t[k] for k in tkeys], dtype=np.int64)
        self._templ_map = uniq_t
        self._step_now = int(len(keep))

        self._buckets = {}
        for s in np.unique(struct):
            self._buckets[int(s)] = np.flatnonzero(struct == s)
        self._coarse = {}
        for s in np.unique(coarse):
            self._coarse[int(s)] = np.flatnonzero(coarse == s)
        self.coarse_keys = coarse
        self._templates = {}
        for t in np.unique(self.templ):
            self._templates[int(t)] = np.flatnonzero(self.templ == t)
        self.Zsq = np.einsum("ij,ij->i", self.Z, self.Z)
        self._pack_index()
        self.d_self = self._leave_one_out_distance()
        self.fitted = True
        return self

    def _pack_slice(self, idx: np.ndarray) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
        raw_len = int(idx.size)
        cap = int(getattr(self.cfg, "max_candidates", 0) or 0)
        if cap and raw_len > cap:
            step = int(math.ceil(raw_len / cap))
            idx = idx[::step]
        Zb = np.ascontiguousarray(self.Z[idx], dtype=np.float32)
        Zsq_b = np.ascontiguousarray(self.Zsq[idx], dtype=np.float32)
        return idx, raw_len, Zb, Zsq_b

    def _pack_index(self) -> None:
        self._packed_buckets = {k: self._pack_slice(v) for k, v in self._buckets.items()}
        self._packed_coarse = {k: self._pack_slice(v) for k, v in self._coarse.items()}
        self._packed_templates = {k: self._pack_slice(v) for k, v in self._templates.items()}
        self._packed_global = (
            self._pack_slice(np.arange(self.Z.shape[0], dtype=np.int64))
            if self.Z.shape[0] > 0 else None
        )
        self._inv_temp = -1.0 / max(float(self.cfg.temperature), 1e-6)
        self._decay_coef = -math.log(2.0) / max(float(self.cfg.decay_half_life), 1e-6)
        self._init_scaler_cache()

    def _distance_packed(self, Zb: np.ndarray, Zsq_b: np.ndarray, z: np.ndarray) -> np.ndarray:
        if self.cfg.cosine:
            num = Zb @ z
            den = np.linalg.norm(Zb, axis=1) * max(float(np.linalg.norm(z)), 1e-9)
            return (1.0 - num / np.maximum(den, 1e-9)).astype(np.float32)
        d2 = Zsq_b - 2.0 * (Zb @ z) + float(np.dot(z, z))
        return np.maximum(d2, 0.0).astype(np.float32)

    def _distance(self, idx: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Squared euclidean distance via one BLAS gemv."""
        Zb = self.Z[idx]
        if self.cfg.cosine:
            num = Zb @ z
            den = np.linalg.norm(Zb, axis=1) * max(np.linalg.norm(z), 1e-9)
            return (1.0 - num / np.maximum(den, 1e-9)).astype(np.float32)
        if getattr(self, "Zsq", None) is None:
            self.Zsq = np.einsum("ij,ij->i", self.Z, self.Z)
        d2 = self.Zsq[idx] - 2.0 * (Zb @ z) + float(np.dot(z, z))
        return np.maximum(d2, 0.0).astype(np.float32)

    def _leave_one_out_distance(self) -> np.ndarray:
        out = np.zeros(self.Z.shape[0], dtype=np.float32)
        k = max(int(self.cfg.density_k), 1)
        for s, idx in self._buckets.items():
            if idx.size <= 1:
                out[idx] = 0.0
                continue
            Zb = np.ascontiguousarray(self.Z[idx], dtype=np.float32)
            Zsq_b = np.ascontiguousarray(self.Zsq[idx], dtype=np.float32)
            for i in idx:
                dist = self._distance_packed(Zb, Zsq_b, self.Z[i])
                nn = np.partition(dist, min(k, dist.size - 1))[: k + 1]
                nn = nn[nn > 1e-12]
                out[i] = float(np.mean(nn[:k])) if nn.size else 0.0
        return out

    # -- query -----------------------------------------------------------
    def query(self, z: np.ndarray, struct_key: Optional[int] = None,
              template_key: Optional[str] = None, step: Optional[int] = None,
              exclude: Optional[int] = None,
              struct_coarse: Optional[int] = None,
              exclude_template: Optional[str] = None,
              already_scaled: bool = False) -> MemoryHit:
        if not self.fitted or self.Z is None:
            return MemoryHit()
        if not hasattr(self, "_packed_buckets"):
            self._pack_index()
        if not (isinstance(z, np.ndarray) and z.dtype == np.float32 and z.ndim == 1):
            z = np.asarray(z, dtype=np.float32).reshape(-1)
        if not already_scaled and not getattr(self, "_sc_identity", True) and self._sc_mean32 is not None:
            z = np.nan_to_num((z - self._sc_mean32) * self._sc_inv_std32,
                              nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        t_now = float(self._step_now if step is None else step)

        orig_to_slot = getattr(self, "_orig_to_slot", None)
        if exclude is not None and orig_to_slot is not None:
            exclude = orig_to_slot.get(int(exclude))
        etk = self._template_lookup(exclude_template) if exclude_template is not None else None

        def _mask_excluded(idx_arr: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
            pos_ex = np.flatnonzero(idx_arr == int(exclude)) if exclude is not None else np.empty(0, dtype=np.int64)
            mask_et = (self.templ[idx_arr] == etk) if etk is not None else None
            if pos_ex.size or (mask_et is not None and mask_et.any()):
                d_arr = d_arr.copy()
                if pos_ex.size:
                    d_arr[pos_ex[0]] = np.inf
                if mask_et is not None and mask_et.any():
                    d_arr[mask_et] = np.inf
            return d_arr

        packed = self._packed_buckets.get(int(struct_key)) if struct_key is not None else None
        coverage = packed is not None and packed[0].size > 0
        degraded = False
        if not coverage and struct_coarse is not None:
            packed = self._packed_coarse.get(int(struct_coarse))
            if packed is not None and packed[0].size > 0:
                coverage = True
                degraded = True
        if not coverage:
            if not self.cfg.fallback_global or self._packed_global is None:
                return MemoryHit(coverage=False, bucket_size=0)
            packed = self._packed_global

        idx, bucket_size, Zb, Zsq_b = packed

        template_hit = False
        if template_key is not None and self._templates and coverage and template_key != exclude_template:
            tk = self._template_lookup(template_key)
            if tk is not None:
                pt = self._packed_templates[tk]
                idx_t = pt[0]
                avail = idx_t.size - (1 if (exclude is not None and np.any(idx_t == int(exclude))) else 0)
                if avail >= min(2, max(self.cfg.min_support - 1, 1)):
                    idx, _, Zb, Zsq_b = pt
                    template_hit = True

        dist = _mask_excluded(idx, self._distance_packed(Zb, Zsq_b, z))
        valid_n = int(np.count_nonzero(np.isfinite(dist)))
        if valid_n == 0 and coverage and not degraded and struct_coarse is not None:
            coarse_packed = self._packed_coarse.get(int(struct_coarse))
            if coarse_packed is not None and coarse_packed[0].size > 0:
                idx, bucket_size, Zb, Zsq_b = coarse_packed
                degraded = True
                template_hit = False
                dist = _mask_excluded(idx, self._distance_packed(Zb, Zsq_b, z))
                valid_n = int(np.count_nonzero(np.isfinite(dist)))
        if valid_n == 0 and coverage:
            if not self.cfg.fallback_global or self._packed_global is None:
                return MemoryHit(coverage=False, bucket_size=0)
            idx, bucket_size, Zb, Zsq_b = self._packed_global
            coverage = False
            degraded = False
            template_hit = False
            dist = _mask_excluded(idx, self._distance_packed(Zb, Zsq_b, z))
            valid_n = int(np.count_nonzero(np.isfinite(dist)))

        k = min(int(self.cfg.k), valid_n)
        if k <= 0:
            return MemoryHit(coverage=coverage, bucket_size=bucket_size, template_hit=template_hit, degraded=degraded)
        part = np.argpartition(dist, k - 1)[:k]
        d_top = dist[part]
        order = np.argsort(d_top)
        part, d_top = part[order], d_top[order]
        sel = idx[part]

        age = np.maximum(t_now - self.step[sel], 0.0)
        decay = np.exp(self._decay_coef * age)
        logits = d_top * self._inv_temp
        if exclude is not None or etk is not None:
            logits = np.where(np.isfinite(logits), logits, -1e9)
        logits = logits - float(np.max(logits))
        w = np.exp(logits).astype(np.float64) * decay
        w_sum = float(w.sum())
        if w_sum <= 1e-12:
            return MemoryHit(d_knn=float(math.sqrt(max(d_top[0], 0.0))), coverage=coverage,
                             bucket_size=bucket_size, template_hit=template_hit)
        w_norm = w / w_sum
        r = self.resid[sel].astype(np.float64)
        mean_r = float((w_norm * r).sum())
        sigma = float(math.sqrt(max((w_norm * (r - mean_r) ** 2).sum(), 0.0)))
        support = int(sel.size)
        trust = min(1.0, support / max(self.cfg.min_support, 1))
        if degraded:
            trust *= self.cfg.degraded_trust
        if not coverage:
            trust *= math.exp(-self.cfg.fallback_penalty)
        d_knn = float(math.sqrt(max(d_top[0], 0.0))) if not self.cfg.cosine else float(d_top[0])
        if degraded:
            # a near-structure hit is not the same evidence as an exact one, so the
            # support-domain distance is inflated: the scheduler stays free to call
            # this OOD when the features are also far away.
            d_knn *= (1.0 + self.cfg.degraded_distance_penalty)
        return MemoryHit(d_knn=d_knn, w_mem=mean_r * trust, sigma=sigma,
                         coverage=coverage, template_hit=template_hit, degraded=degraded,
                         n_support=support, bucket_size=bucket_size,
                         mean_age=float(np.mean(age)), distances=d_top, weights=w_norm)

    def _template_lookup(self, template_key: str) -> Optional[int]:
        key = self._templ_map.get(template_key) if hasattr(self, "_templ_map") else None
        return key

    # -- OOD calibration -------------------------------------------------
    def distance_quantile(self, q: float = 0.99) -> float:
        """Pool quantile of the leave-one-out nearest-neighbour distance."""
        if not self.fitted or self.d_self is None:
            return float("inf")
        return float(np.quantile(self.d_self, q))

    def bucket_of(self, struct_key: int) -> Optional[np.ndarray]:
        return self._buckets.get(int(struct_key))

    # -- persistence -----------------------------------------------------
    def state(self) -> Dict[str, np.ndarray]:
        return {
            "Z": self.Z, "resid": self.resid, "step": self.step, "struct": self.struct,
            "coarse": self.coarse_keys,
            "templ": self.templ, "d_self": self.d_self,
            "mean": self.scaler.mean, "std": self.scaler.std,
        }

    def load_state(self, st: Dict[str, np.ndarray], template_keys: Sequence[str]) -> "SchemaRAG":
        self.Z = np.asarray(st["Z"], dtype=np.float32)
        self.resid = np.asarray(st["resid"], dtype=np.float32)
        self.step = np.asarray(st["step"], dtype=np.float64)
        self.struct = np.asarray(st["struct"], dtype=np.int64)
        self.templ = np.asarray(st["templ"], dtype=np.int64)
        self.d_self = np.asarray(st["d_self"], dtype=np.float32)
        self.coarse_keys = (np.asarray(st["coarse"], dtype=np.int64)
                            if "coarse" in st else self.struct.copy())
        self.scaler.mean = np.asarray(st["mean"], dtype=np.float64)
        self.scaler.std = np.asarray(st["std"], dtype=np.float64)
        self._step_now = int(self.step.max() + 1) if self.step.size else 0
        self.Zsq = np.einsum("ij,ij->i", self.Z, self.Z)
        self._buckets = {int(s): np.flatnonzero(self.struct == s) for s in np.unique(self.struct)}
        self._coarse = {int(s): np.flatnonzero(self.coarse_keys == s)
                        for s in np.unique(self.coarse_keys)}
        self._templates = {int(t): np.flatnonzero(self.templ == t) for t in np.unique(self.templ)}
        self._templ_map = {str(k): i for i, k in enumerate(template_keys)}
        self._orig_to_slot = None
        self._pack_index()
        self.fitted = True
        return self



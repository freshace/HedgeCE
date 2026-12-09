"""AdaCE-v9 end-to-end system: anchor -> 3 experts -> memory -> gate -> scheduler.

Fit protocol (leak-free):

1. featurise the *pool* (50k queries) and compute the anchor for each;
2. train three complementary, out-of-fold (template-grouped) experts:
   - ``L``:  ``TreeExpert`` (Huber 0.9 on ``log y_true - log anchor``)
   - ``T2``: ``DirectTreeExpert`` (L2 directly on ``log y_true``)
   - ``N``:  ``NeuralExpert`` (LayerNorm-MLP, Huber 2.0 directly on ``log y_true``)
3. store Schema-RAG slots with true residuals ``log y - log anchor`` (LOO on pool);
   Schema-RAG supplies metadata features & reliability signals, never a candidate
   in the Q2 prediction simplex;
4. train ``SoftFusionGate`` on frozen OOF candidates ``[anchor, L, T2, N]`` with
   template-grouped early stopping;
5. calibrate scheduler thresholds and Q1 convex weights from pool OOF only.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..anchor.endogenous import EndogenousAnchor
from ..catalog.store import Catalog
from ..config import V9Config
from ..features.featurize import FEATURE_NAMES, FeaturePack, featurize
from ..features.schema_block import extract_flat
from ..memory.schema_rag import RobustScaler, SchemaRAG
from ..query.spec import QuerySpec
from .experts import DirectTreeExpert, NeuralExpert, TreeExpert, expert_matrix
from .gate import N_CANDIDATES, SoftFusionGate, predict_gate, train_gate
from .scheduler import Decision, DriftMonitor, MetaScheduler


@dataclass
class Prediction:
    y_log: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    quadrant: np.ndarray
    ood: np.ndarray
    disagree: np.ndarray
    d_knn: np.ndarray
    mem_resid: np.ndarray
    coverage: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    anchor_log: np.ndarray

    def deframe(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in
                ("y_log", "y", "weights", "quadrant", "ood", "disagree",
                 "d_knn", "mem_resid", "coverage")}

    def quadrant_share(self) -> Dict[int, float]:
        vals, cnt = np.unique(self.quadrant, return_counts=True)
        return {int(v): float(c) / len(self.quadrant) for v, c in zip(vals, cnt)}


class AdaCEv9:
    def __init__(self, cfg: V9Config, catalog: Catalog):
        self.cfg = cfg
        self.cat = catalog
        self.anchor = EndogenousAnchor(catalog, cfg.anchor)
        self.scaler = RobustScaler()
        self.tree = TreeExpert(seed=cfg.gate.seed)
        self.direct_tree: Optional[DirectTreeExpert] = DirectTreeExpert(seed=cfg.gate.seed + 2)
        self.neural: Optional[NeuralExpert] = NeuralExpert(
            in_dim=len(FEATURE_NAMES) + 1, hidden=(96, 48),
            seed=cfg.gate.seed + 1, device=cfg.device)
        self.memory = SchemaRAG(cfg.memory)
        self.gate: Optional[SoftFusionGate] = None
        self.scheduler = MetaScheduler(cfg.scheduler)
        self.fitted = False
        self.hist: Dict[str, object] = {}
        self.gate_in_dim: Optional[int] = None
        self._xe_buf = np.empty((1, len(FEATURE_NAMES) + 1), dtype=np.float32)
        self._xg_buf = np.empty(56, dtype=np.float32)
        self._raw_buf = np.empty(len(FEATURE_NAMES), dtype=np.float64)
        self._sc_mean: Optional[np.ndarray] = None
        self._sc_inv_std: Optional[np.ndarray] = None
        self._q1_w_row: Optional[np.ndarray] = None
        self._anc_w_row = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    def _refresh_runtime_caches(self) -> None:
        if self.scaler.mean is not None and self.scaler.std is not None:
            self._sc_mean = np.asarray(self.scaler.mean, dtype=np.float64).reshape(-1)
            self._sc_inv_std = (1.0 / np.asarray(self.scaler.std, dtype=np.float64)).reshape(-1)
        if not hasattr(self, "_xe_buf"):
            self._xe_buf = np.empty((1, len(FEATURE_NAMES) + 1), dtype=np.float32)
        if not hasattr(self, "_xg_buf"):
            self._xg_buf = np.empty(56, dtype=np.float32)
        if not hasattr(self, "_raw_buf"):
            self._raw_buf = np.empty(len(FEATURE_NAMES), dtype=np.float64)
        self._q1_w_row = self._q1_weight_vector().reshape(1, N_CANDIDATES)
        self._q1_cached_policy = self.cfg.scheduler.q1_policy
        self._anc_w_row = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        if self.neural is not None and self.neural.net is not None:
            self.neural._np_ready = False
            self.neural._sync_numpy()
        if self.gate is not None:
            self.gate.eval()
            self.gate._np_params()

    # ------------------------------------------------------------------
    # gate input assembly & spread helper
    # ------------------------------------------------------------------
    @staticmethod
    def expert_disagree(l_log: np.ndarray, t2_log: np.ndarray, n_log: np.ndarray) -> np.ndarray:
        d12 = np.abs(l_log - t2_log)
        d13 = np.abs(l_log - n_log)
        d23 = np.abs(t2_log - n_log)
        return np.maximum(d12, np.maximum(d13, d23))

    @staticmethod
    def gate_features(Z: np.ndarray, anchor_log: np.ndarray, l_log: np.ndarray,
                      t2_log: np.ndarray, n_log: np.ndarray,
                      mem_resid: np.ndarray, d_knn: np.ndarray,
                      sigma: np.ndarray, coverage: np.ndarray,
                      template_hit: np.ndarray,
                      degraded: Optional[np.ndarray] = None) -> np.ndarray:
        dl = np.clip(l_log - anchor_log, -12, 12)
        dt2 = np.clip(t2_log - anchor_log, -12, 12)
        dn = np.clip(n_log - anchor_log, -12, 12)
        dm = np.clip(mem_resid, -12, 12)
        d12 = np.abs(np.clip(l_log - t2_log, -12, 12))
        d13 = np.abs(np.clip(l_log - n_log, -12, 12))
        d23 = np.abs(np.clip(t2_log - n_log, -12, 12))
        dmax = np.maximum(d12, np.maximum(d13, d23))
        feats = np.column_stack([
            Z,
            anchor_log,
            dl, dt2, dn, dm,
            np.log1p(np.clip(d_knn, 0, 1e6)),
            np.log1p(np.clip(sigma, 0, 1e6)),
            coverage.astype(np.float64),
            template_hit.astype(np.float64),
            (np.asarray(degraded, dtype=np.float64) if degraded is not None
             else np.zeros_like(coverage, dtype=np.float64)),
            d12,
            dmax,
        ])
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, specs: Sequence[QuerySpec], truth: np.ndarray,
            verbose: bool = True, n_folds: int = 5,
            anchor_override: Optional[np.ndarray] = None) -> Dict[str, object]:
        t0 = time.time()
        truth = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
        if verbose:
            print(f"[fit] featurising {len(specs)} pool queries", flush=True)
        pack = featurize(specs, self.cat, self.anchor, anchor_log_override=anchor_override)
        a_log = pack.anchor_log
        y_log = np.log(truth)
        resid = y_log - a_log
        Z = self.scaler.fit(pack.X).transform(pack.X)

        # template-grouped OOF experts
        groups = np.array([zlib.crc32(t.encode()) & 0x7FFFFFFF for t in pack.template_keys])
        uniq = np.unique(groups)
        rng = np.random.RandomState(self.cfg.gate.seed)
        fold_of_group = {g: i % n_folds for i, g in enumerate(rng.permutation(uniq))}
        fold = np.array([fold_of_group[g] for g in groups])

        Xe = expert_matrix(Z, a_log)
        l_oof = np.zeros(len(truth))
        t2_oof = np.zeros(len(truth))
        n_oof = np.zeros(len(truth))
        for f in range(n_folds):
            tr = fold != f
            va = ~tr
            if va.sum() == 0 or tr.sum() == 0:
                continue
            tree = TreeExpert(seed=self.cfg.gate.seed + f).fit(Xe[tr], resid[tr])
            l_oof[va] = tree.predict(Xe[va])

            dtree = DirectTreeExpert(seed=self.cfg.gate.seed + 200 + f).fit(Xe[tr], y_log[tr])
            t2_oof[va] = dtree.predict(Xe[va]) - a_log[va]

            try:
                neu = NeuralExpert(
                    in_dim=Xe.shape[1], hidden=(96, 48),
                    epochs=min(max(self.cfg.gate.epochs // 2, 80), 120),
                    seed=self.cfg.gate.seed + 100 + f,
                    device=self.cfg.device,
                ).fit(Xe[tr], y_log[tr], groups=groups[tr])
                n_oof[va] = neu.predict(Xe[va]) - a_log[va]
            except RuntimeError:
                n_oof[va] = t2_oof[va]
            if verbose:
                print(f"  [oof] fold {f + 1}/{n_folds}: "
                      f"l_mae {np.abs(l_oof[va] - resid[va]).mean():.3f}  "
                      f"t2_mae {np.abs(t2_oof[va] - resid[va]).mean():.3f}  "
                      f"n_mae {np.abs(n_oof[va] - resid[va]).mean():.3f}", flush=True)

        # final experts on the whole pool
        self.tree = TreeExpert(seed=self.cfg.gate.seed).fit(Xe, resid)
        self.direct_tree = DirectTreeExpert(seed=self.cfg.gate.seed + 200).fit(Xe, y_log)
        try:
            self.neural = NeuralExpert(
                in_dim=Xe.shape[1], hidden=(96, 48),
                epochs=min(self.cfg.gate.epochs, 120),
                seed=self.cfg.gate.seed + 1,
                device=self.cfg.device,
            ).fit(Xe, y_log, groups=groups)
        except RuntimeError:
            self.neural = None

        # memory
        self.memory = SchemaRAG(self.cfg.memory).fit(
            Z, pack.struct_keys, pack.template_keys, resid,
            struct_coarse=pack.struct_coarse)
        loto_mask = np.ones(len(truth), dtype=bool)
        hits = self._memory_hits(Z, pack, exclude_self=True, exclude_template_mask=loto_mask)

        # Save OOF predictions so ablation trains on exact same frozen candidates
        self.oof = {
            "l": l_oof, "t2": t2_oof, "n": n_oof, "fold": fold,
            "resid": resid, "anchor_log": a_log, "truth_log": y_log,
            "groups": groups,
        }

        if getattr(self.cfg.gate, "candidates", "oof") == "final":
            l_gate = self.tree.predict(Xe)
            t2_gate = self.direct_tree.predict(Xe) - a_log
            n_gate = (self.neural.predict(Xe) - a_log if self.neural is not None else t2_gate)
        else:
            l_gate, t2_gate, n_gate = l_oof, t2_oof, n_oof

        l_log_g = a_log + l_gate
        t2_log_g = a_log + t2_gate
        n_log_g = a_log + n_gate
        cand = np.column_stack([a_log, l_log_g, t2_log_g, n_log_g])
        Xg = self.gate_features(
            Z, a_log, l_log_g, t2_log_g, n_log_g,
            hits["mem_resid"], hits["d_knn"], hits["sigma"],
            hits["coverage"], hits["template_hit"], hits["degraded"],
        )
        self.gate_in_dim = Xg.shape[1]
        if verbose:
            print(f"[fit] training gate on {Xg.shape[0]}x{Xg.shape[1]}", flush=True)
        tail_w = 1.0 + np.abs(resid) if getattr(self.cfg.gate, "tail_weight", False) else None
        res = train_gate(Xg, cand, y_log, self.cfg.gate, verbose=verbose,
                         sample_weight=tail_w, groups=groups)
        self.gate = res.model

        # scheduler calibration & Q1 simplex weights (strictly on pool OOF)
        disagree_oof = self.expert_disagree(a_log + l_oof, a_log + t2_oof, a_log + n_oof)
        calib = self.scheduler.calibrate(hits["d_knn"], disagree_oof, hits["sigma"])
        self.scheduler.fit_fast_path(
            a_log, a_log + l_oof, a_log + t2_oof, a_log + n_oof, y_log,
            disagree=disagree_oof,
        )
        self.z_threshold = float(np.quantile(np.max(np.abs(Z), axis=1), 0.995))
        self.z_ood_threshold = self.z_threshold
        self.max_dev = float(np.quantile(np.abs(resid), 0.995))

        self._refresh_runtime_caches()
        self.fitted = True
        self.hist = {
            "n_pool": int(len(truth)),
            "oof_l_mae": float(np.abs(l_oof - resid).mean()),
            "oof_t2_mae": float(np.abs(t2_oof - resid).mean()),
            "oof_n_mae": float(np.abs(n_oof - resid).mean()),
            "anchor_mae": float(np.abs(resid).mean()),
            "gate_val_huber": float(min(res.history["val"])) if res.history["val"] else None,
            "gate_best_epoch": int(res.best_epoch),
            "scheduler": calib,
            "fast_weights": (self.scheduler.fast_weights.round(4).tolist()
                             if self.scheduler.fast_weights is not None else None),
            "z_threshold": self.z_threshold,
            "max_dev": self.max_dev,
            "seconds": round(time.time() - t0, 1),
            "feature_dim": int(pack.X.shape[1]),
            "gate_in_dim": int(Xg.shape[1]),
        }
        if verbose:
            print(f"[fit] done in {self.hist['seconds']}s  {self.hist}", flush=True)
        return self.hist

    # ------------------------------------------------------------------
    # retrieval helpers
    # ------------------------------------------------------------------
    def _memory_hits(self, Z: np.ndarray, pack: FeaturePack, exclude_self: bool = False,
                     exclude_template_mask: Optional[np.ndarray] = None,
                     rag: Optional[SchemaRAG] = None) -> Dict[str, np.ndarray]:
        mem_idx = rag if rag is not None else self.memory
        n = Z.shape[0]
        mem = np.zeros(n)
        d = np.full(n, np.inf)
        sig = np.zeros(n)
        cov = np.zeros(n, dtype=bool)
        hit = np.zeros(n, dtype=bool)
        deg = np.zeros(n, dtype=bool)
        for i in range(n):
            ex_tmpl = (pack.template_keys[i]
                       if (exclude_template_mask is not None and bool(exclude_template_mask[i]))
                       else None)
            h = mem_idx.query(Z[i], int(pack.struct_keys[i]), pack.template_keys[i],
                              exclude=i if exclude_self else None,
                              struct_coarse=(int(pack.struct_coarse[i])
                                             if pack.struct_coarse is not None else None),
                              exclude_template=ex_tmpl)
            mem[i] = h.w_mem
            d[i] = h.d_knn
            sig[i] = h.sigma
            cov[i] = h.coverage
            hit[i] = h.template_hit
            deg[i] = h.degraded
        return {"mem_resid": mem, "d_knn": d, "sigma": sig,
                "coverage": cov, "template_hit": hit, "degraded": deg}

    # ------------------------------------------------------------------
    # batch inference
    # ------------------------------------------------------------------
    def prepare(self, pack: FeaturePack, need_memory: bool = True) -> Dict[str, np.ndarray]:
        """Candidates + gate features + retrieval signals (shared by predict/ablate)."""
        Z = self.scaler.transform(pack.X)
        Xe = expert_matrix(Z, pack.anchor_log)
        a_log = pack.anchor_log
        llo = np.log(np.maximum(np.asarray(pack.lo, dtype=np.float64), 1.0))
        lhi = np.log(np.maximum(np.asarray(pack.hi, dtype=np.float64), 1.0))
        blo = np.minimum(llo, lhi)
        bhi = np.maximum(llo, lhi)

        l_res = self.tree.predict(Xe)
        cap = getattr(self, "max_dev", None)
        if cap is not None:
            l_res = np.clip(l_res, -cap, cap)
        l_log = a_log + l_res

        if getattr(self, "direct_tree", None) is not None:
            t2_log = np.clip(self.direct_tree.predict(Xe), blo, bhi)
        else:
            t2_log = l_log.copy()

        if self.neural is not None:
            n_log = np.clip(self.neural.predict(Xe), blo, bhi)
        else:
            n_log = t2_log.copy()

        if need_memory:
            hits = self._memory_hits(Z, pack)
        else:
            n = len(a_log)
            hits = {"mem_resid": np.zeros(n), "d_knn": np.full(n, np.inf),
                    "sigma": np.zeros(n), "coverage": np.zeros(n, dtype=bool),
                    "template_hit": np.zeros(n, dtype=bool),
                    "degraded": np.zeros(n, dtype=bool)}

        cand = np.column_stack([a_log, l_log, t2_log, n_log])
        Xg = self.gate_features(
            Z, a_log, l_log, t2_log, n_log, hits["mem_resid"],
            hits["d_knn"], hits["sigma"], hits["coverage"],
            hits["template_hit"], hits["degraded"],
        )
        return {
            "Z": Z, "a_log": a_log, "l_log": l_log, "t2_log": t2_log, "n_log": n_log,
            "cand": cand, "Xg": Xg, "zmax": np.max(np.abs(Z), axis=1), "hits": hits,
            "disagree": self.expert_disagree(l_log, t2_log, n_log),
        }

    def fast_estimate(self, a_log: np.ndarray, l_log: np.ndarray,
                      t2_log: np.ndarray, n_log: np.ndarray,
                      hits: Dict[str, np.ndarray], zmax: np.ndarray,
                      disagree: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Return Q1 fast-path estimates for qualifying rows, ``nan`` elsewhere."""
        pol = self.cfg.scheduler.q1_policy
        fw = getattr(self.scheduler, "fast_weights", None)
        coef = getattr(self.scheduler, "fast_coef", None)
        if pol == "linear" and coef is None:
            return None
        out = np.full(len(a_log), np.nan)
        dis_arr = (disagree if disagree is not None
                   else self.expert_disagree(l_log, t2_log, n_log))
        dl = np.clip(l_log - a_log, -12, 12)
        dt2 = np.clip(t2_log - a_log, -12, 12)
        dn = np.clip(n_log - a_log, -12, 12)

        for i in range(len(a_log)):
            ood, dis, _ = self.scheduler.signals(
                zmax=float(zmax[i]), d_knn=float(hits["d_knn"][i]),
                coverage=bool(hits["coverage"][i]),
                disagree=float(dis_arr[i]), sigma=float(hits["sigma"][i]))
            if not ood and not dis:
                if pol == "convex" and fw is not None and len(fw) == 3:
                    out[i] = fw[0] * l_log[i] + fw[1] * t2_log[i] + fw[2] * n_log[i]
                elif pol == "linear" and coef is not None:
                    if len(coef) >= 4:
                        out[i] = a_log[i] + coef[0] + coef[1] * dl[i] + coef[2] * dt2[i] + coef[3] * dn[i]
                    else:
                        out[i] = a_log[i] + coef[0] + coef[1] * dl[i] + coef[2] * dn[i]
                else:
                    out[i] = l_log[i]
        return out

    def _q1_weight_vector(self) -> np.ndarray:
        pol = self.cfg.scheduler.q1_policy
        fw = getattr(self.scheduler, "fast_weights", None)
        if pol == "convex" and fw is not None and len(fw) == 3:
            return np.array([0.0, float(fw[0]), float(fw[1]), float(fw[2])], dtype=np.float64)
        coef = getattr(self.scheduler, "fast_coef", None)
        if pol == "linear" and coef is not None:
            if len(coef) >= 4:
                w = np.array([1.0 - coef[1] - coef[2] - coef[3], coef[1], coef[2], coef[3]], dtype=np.float64)
            else:
                w = np.array([1.0 - coef[1] - coef[2], coef[1], 0.0, coef[2]], dtype=np.float64)
            w = np.clip(w, 0.0, None)
            s = float(w.sum())
            return w / s if s > 1e-9 else np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    def predict_pack(self, pack: FeaturePack, monitor: Optional[DriftMonitor] = None
                     ) -> Prediction:
        state = self.prepare(pack)
        a_log, l_log = state["a_log"], state["l_log"]
        t2_log, n_log = state["t2_log"], state["n_log"]
        cand, Xg, hits = state["cand"], state["Xg"], state["hits"]
        zmax, dis_arr = state["zmax"], state["disagree"]

        n = len(a_log)
        y = np.zeros(n)
        w_out = np.zeros((n, N_CANDIDATES))
        quad = np.zeros(n, dtype=np.int32)
        ood = np.zeros(n, dtype=bool)
        dis = np.zeros(n, dtype=bool)

        fast = self.fast_estimate(a_log, l_log, t2_log, n_log, hits, zmax, disagree=dis_arr)
        if fast is not None:
            done = np.isfinite(fast)
            if done.any():
                fast[done] = a_log[done] + np.array([
                    self.scheduler.evidence_veto(float(fast[i] - a_log[i]), monitor)
                    for i in np.flatnonzero(done)])
                y[done] = fast[done]
                quad[done] = 1
                w_out[done] = self._q1_weight_vector()
        else:
            done = np.zeros(n, dtype=bool)

        rest = ~done
        if rest.any():
            _, w = predict_gate(self.gate, Xg[rest], cand[rest])
            idx = np.flatnonzero(rest)
            for k, i in enumerate(idx):
                dec = self.scheduler.decide(
                    zmax=float(zmax[i]), d_knn=float(hits["d_knn"][i]),
                    coverage=bool(hits["coverage"][i]),
                    template_hit=bool(hits["template_hit"][i]),
                    disagree=float(dis_arr[i]), sigma=float(hits["sigma"][i]),
                    gate_w=w[k], mem_resid=float(hits["mem_resid"][i]),
                    monitor=monitor, use_fast_weights=True)
                quad[i] = dec.quadrant
                ood[i] = dec.ood
                dis[i] = dec.disagree
                if dec.override_log is not None:
                    y[i] = a_log[i] + dec.override_log
                    w_out[i] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                else:
                    ww = dec.weights
                    y[i] = float(np.dot(ww, cand[i]))
                    w_out[i] = ww
                if dec.cap_log is not None:
                    dev = float(np.clip(y[i] - a_log[i], -dec.cap_log, dec.cap_log))
                    y[i] = a_log[i] + dev
                y[i] = a_log[i] + self.scheduler.evidence_veto(y[i] - a_log[i], monitor)

        y = self._clamp(y, pack.lo, pack.hi)
        return Prediction(y_log=y, y=np.exp(y), weights=w_out, quadrant=quad, ood=ood,
                          disagree=dis, d_knn=hits["d_knn"], mem_resid=hits["mem_resid"],
                          coverage=hits["coverage"], lo=pack.lo, hi=pack.hi,
                          anchor_log=a_log)

    # ------------------------------------------------------------------
    # scalar fast path (zero FeaturePack / column_stack overhead)
    # ------------------------------------------------------------------
    def predict_one(self, spec: QuerySpec, monitor: Optional[DriftMonitor] = None,
                    anchor_override: Optional[float] = None) -> Prediction:
        res = self.anchor.estimate(spec)
        a_log = float(anchor_override) if anchor_override is not None else res.log_est
        llo = math.log(res.lo if res.lo > 1.0 else 1.0)
        lhi = math.log(res.hi if res.hi > 1.0 else 1.0)
        blo = llo if llo < lhi else lhi
        bhi = lhi if lhi > llo else llo

        x_raw = extract_flat(spec, self.cat, res, anchor_override=anchor_override, out=self._raw_buf)
        sc_mean = self._sc_mean
        sc_inv = self._sc_inv_std
        if sc_mean is None or sc_inv is None:
            self._refresh_runtime_caches()
            sc_mean = self._sc_mean
            sc_inv = self._sc_inv_std
        z64 = (x_raw - sc_mean) * sc_inv
        if not np.isfinite(z64).all():
            np.nan_to_num(z64, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        z = z64.astype(np.float32)
        zmax = float(np.max(np.abs(z)))

        Xe = self._xe_buf
        Xe[0, :44] = z
        Xe[0, 44] = np.float32(a_log)

        l_res = float(self.tree.predict(Xe)[0])
        cap = getattr(self, "max_dev", None)
        if cap is not None:
            if l_res > cap:
                l_res = cap
            elif l_res < -cap:
                l_res = -cap
        l_log = a_log + l_res

        if getattr(self, "direct_tree", None) is not None:
            t2_log = float(self.direct_tree.predict(Xe)[0])
            if t2_log < blo:
                t2_log = blo
            elif t2_log > bhi:
                t2_log = bhi
        else:
            t2_log = l_log

        if self.neural is not None:
            n_log = float(self.neural.predict_one(Xe[0]))
            if n_log < blo:
                n_log = blo
            elif n_log > bhi:
                n_log = bhi
        else:
            n_log = t2_log

        disagree_val = max(abs(l_log - t2_log), abs(l_log - n_log), abs(t2_log - n_log))
        h = self.memory.query(z, spec.struct_sig(), spec.template_key(),
                              struct_coarse=spec.struct_sig(coarse=True))
        ood_flag, dis_flag, _ = self.scheduler.signals(
            zmax=zmax, d_knn=h.d_knn, coverage=h.coverage,
            disagree=disagree_val, sigma=h.sigma,
        )

        # Q1 fast path: skip gate_features & gate network cleanly
        pol = self.cfg.scheduler.q1_policy
        fw = getattr(self.scheduler, "fast_weights", None)
        coef = getattr(self.scheduler, "fast_coef", None)
        can_fast = (pol != "linear") or (coef is not None)
        if not ood_flag and not dis_flag and can_fast:
            if pol == "convex" and fw is not None and len(fw) == 3:
                raw_y = float(fw[0]) * l_log + float(fw[1]) * t2_log + float(fw[2]) * n_log
            elif pol == "linear" and coef is not None:
                dl = min(max(l_log - a_log, -12.0), 12.0)
                dt2 = min(max(t2_log - a_log, -12.0), 12.0)
                dn = min(max(n_log - a_log, -12.0), 12.0)
                if len(coef) >= 4:
                    raw_y = a_log + float(coef[0] + coef[1] * dl + coef[2] * dt2 + coef[3] * dn)
                else:
                    raw_y = a_log + float(coef[0] + coef[1] * dl + coef[2] * dn)
            else:
                raw_y = l_log
            y_val = a_log + self.scheduler.evidence_veto(raw_y - a_log, monitor)
            if y_val < blo:
                y_val = blo
            elif y_val > bhi:
                y_val = bhi
            cur_pol = pol
            if getattr(self, "_q1_cached_policy", None) != cur_pol or self._q1_w_row is None:
                self._q1_w_row = self._q1_weight_vector().reshape(1, N_CANDIDATES)
                self._q1_cached_policy = cur_pol
            return Prediction(
                y_log=np.array([y_val], dtype=np.float64),
                y=np.array([math.exp(y_val)], dtype=np.float64),
                weights=self._q1_w_row.copy(),
                quadrant=np.array([1], dtype=np.int32),
                ood=np.array([False], dtype=bool),
                disagree=np.array([False], dtype=bool),
                d_knn=np.array([h.d_knn], dtype=np.float64),
                mem_resid=np.array([h.w_mem], dtype=np.float64),
                coverage=np.array([h.coverage], dtype=bool),
                lo=np.array([res.lo], dtype=np.float64),
                hi=np.array([res.hi], dtype=np.float64),
                anchor_log=np.array([a_log], dtype=np.float64),
            )

        # Non-Q1 path: assemble 1D float32 gate features directly
        dl = min(max(l_log - a_log, -12.0), 12.0)
        dt2 = min(max(t2_log - a_log, -12.0), 12.0)
        dn = min(max(n_log - a_log, -12.0), 12.0)
        dm = min(max(h.w_mem, -12.0), 12.0)
        d12 = min(abs(l_log - t2_log), 12.0)
        dmax = max(d12, min(abs(l_log - n_log), 12.0), min(abs(t2_log - n_log), 12.0))
        dk = h.d_knn if np.isfinite(h.d_knn) else 1e6
        if dk < 0.0:
            dk = 0.0
        elif dk > 1e6:
            dk = 1e6
        sig = h.sigma if np.isfinite(h.sigma) else 1e6
        if sig < 0.0:
            sig = 0.0
        elif sig > 1e6:
            sig = 1e6

        xg = self._xg_buf
        xg[:44] = z
        xg[44] = np.float32(a_log)
        xg[45] = np.float32(dl)
        xg[46] = np.float32(dt2)
        xg[47] = np.float32(dn)
        xg[48] = np.float32(dm)
        xg[49] = np.float32(math.log1p(dk))
        xg[50] = np.float32(math.log1p(sig))
        xg[51] = np.float32(1.0 if h.coverage else 0.0)
        xg[52] = np.float32(1.0 if h.template_hit else 0.0)
        xg[53] = np.float32(1.0 if h.degraded else 0.0)
        xg[54] = np.float32(d12)
        xg[55] = np.float32(dmax)
        if not np.isfinite(xg).all():
            np.nan_to_num(xg, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        gate_w, _ = self.gate.forward_numpy_one(xg)
        dec = self.scheduler.decide(
            zmax=zmax, d_knn=h.d_knn, coverage=h.coverage,
            template_hit=h.template_hit, disagree=disagree_val,
            sigma=h.sigma, gate_w=gate_w.astype(np.float64),
            mem_resid=h.w_mem, monitor=monitor, use_fast_weights=True,
        )
        if dec.override_log is not None:
            y_val = a_log + dec.override_log
            w_row2d = self._anc_w_row.copy()
        else:
            w_row = dec.weights
            y_val = (float(w_row[0]) * a_log + float(w_row[1]) * l_log
                     + float(w_row[2]) * t2_log + float(w_row[3]) * n_log)
            w_row2d = w_row.reshape(1, N_CANDIDATES)
        if dec.cap_log is not None:
            dev = y_val - a_log
            if dev > dec.cap_log:
                dev = dec.cap_log
            elif dev < -dec.cap_log:
                dev = -dec.cap_log
            y_val = a_log + dev
        y_val = a_log + self.scheduler.evidence_veto(y_val - a_log, monitor)
        if y_val < blo:
            y_val = blo
        elif y_val > bhi:
            y_val = bhi

        return Prediction(
            y_log=np.array([y_val], dtype=np.float64),
            y=np.array([math.exp(y_val)], dtype=np.float64),
            weights=w_row2d,
            quadrant=np.array([dec.quadrant], dtype=np.int32),
            ood=np.array([dec.ood], dtype=bool),
            disagree=np.array([dec.disagree], dtype=bool),
            d_knn=np.array([h.d_knn], dtype=np.float64),
            mem_resid=np.array([h.w_mem], dtype=np.float64),
            coverage=np.array([h.coverage], dtype=bool),
            lo=np.array([res.lo], dtype=np.float64),
            hi=np.array([res.hi], dtype=np.float64),
            anchor_log=np.array([a_log], dtype=np.float64),
        )

    def predict(self, specs: Sequence[QuerySpec], monitor: Optional[DriftMonitor] = None,
                anchor_override: Optional[np.ndarray] = None) -> Prediction:
        if len(specs) == 1:
            ov = float(anchor_override[0]) if anchor_override is not None else None
            return self.predict_one(specs[0], monitor=monitor, anchor_override=ov)
        pack = featurize(specs, self.cat, self.anchor, anchor_log_override=anchor_override)
        return self.predict_pack(pack, monitor=monitor)

    @staticmethod
    def _clamp(y_log: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        llo = np.log(np.maximum(np.asarray(lo, dtype=np.float64), 1.0))
        lhi = np.log(np.maximum(np.asarray(hi, dtype=np.float64), 1.0))
        return np.clip(y_log, np.minimum(llo, lhi), np.maximum(llo, lhi))

    # ------------------------------------------------------------------
    # scheduler-only inference (portable view: anchor + memory, no gate)
    # ------------------------------------------------------------------
    def predict_scheduler_only(self, anchor_log: np.ndarray, mem_resid: np.ndarray,
                               d_knn: np.ndarray, sigma: np.ndarray, coverage: np.ndarray,
                               template_hit: np.ndarray, disagree: np.ndarray,
                               zmax: Optional[np.ndarray] = None,
                               monitor: Optional[DriftMonitor] = None,
                               ) -> Tuple[np.ndarray, List[Decision]]:
        n = len(anchor_log)
        y = np.zeros(n)
        decisions: List[Decision] = []
        for i in range(n):
            gate_w = np.array([1.0, 0.0, 0.0, 0.0])
            if mem_resid[i] != 0.0:
                w_mem = float(self.cfg.scheduler.portable_mem_weight)
                gate_w = np.array([1.0 - w_mem, 0.0, 0.0, w_mem])
            dec = self.scheduler.decide(
                zmax=float(zmax[i]) if zmax is not None else 0.0,
                d_knn=float(d_knn[i]), coverage=bool(coverage[i]),
                template_hit=bool(template_hit[i]), disagree=float(disagree[i]),
                sigma=float(sigma[i]), gate_w=gate_w, mem_resid=float(mem_resid[i]),
                monitor=monitor)
            decisions.append(dec)
            if dec.override_log is not None:
                y[i] = anchor_log[i] + dec.override_log
            else:
                cand = np.array([anchor_log[i], anchor_log[i], anchor_log[i],
                                 anchor_log[i] + mem_resid[i]])
                y[i] = float(np.dot(dec.weights, cand))
            if dec.cap_log is not None:
                y[i] = anchor_log[i] + float(np.clip(y[i] - anchor_log[i],
                                                     -dec.cap_log, dec.cap_log))
            y[i] = anchor_log[i] + self.scheduler.evidence_veto(y[i] - anchor_log[i], monitor)
        return y, decisions

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "system.pkl"), "wb") as fh:
            pickle.dump({
                "cfg": self.cfg.to_dict(),
                "scaler": (self.scaler.mean, self.scaler.std),
                "tree": self.tree,
                "direct_tree": self.direct_tree,
                "neural": self.neural.state_dict() if self.neural is not None else None,
                "gate": self.gate.state_dict() if self.gate is not None else None,
                "gate_in_dim": self.gate_in_dim,
                "scheduler": {"d_ood": self.scheduler.d_ood,
                              "disagree_tau": self.scheduler.disagree_tau,
                              "sigma_tau": self.scheduler.sigma_tau,
                              "fast_coef": self.scheduler.fast_coef,
                              "fast_weights": self.scheduler.fast_weights},
                "z_threshold": getattr(self, "z_threshold", None),
                "max_dev": getattr(self, "max_dev", None),
                "oof": getattr(self, "oof", None),
                "hist": self.hist,
            }, fh)
        np.savez_compressed(os.path.join(directory, "memory.npz"),
                            template_keys=np.asarray(list(self.memory._templ_map.keys()),
                                                     dtype=object),
                            **self.memory.state())
        with open(os.path.join(directory, "features.json"), "w", encoding="utf-8") as fh:
            json.dump({"feature_names": FEATURE_NAMES,
                       "anchor": self.cat.summary()}, fh, indent=1)

    def load(self, directory: str) -> "AdaCEv9":
        with open(os.path.join(directory, "system.pkl"), "rb") as fh:
            blob = pickle.load(fh)
        if blob.get("cfg"):
            self.cfg = V9Config.from_dict(blob["cfg"])
            self.anchor = EndogenousAnchor(self.cat, self.cfg.anchor)
            self.scheduler = MetaScheduler(self.cfg.scheduler)
        self.scaler.mean, self.scaler.std = blob["scaler"]
        self.tree = blob["tree"]
        self.direct_tree = blob.get("direct_tree")
        if blob["neural"] is not None:
            self.neural = NeuralExpert(
                in_dim=blob["neural"]["in_dim"],
                hidden=tuple(blob["neural"]["hidden"]),
                arch=blob["neural"].get("arch", "mlp"),
                device=self.cfg.device,
            ).load_state(blob["neural"])
        else:
            self.neural = None
        self.gate_in_dim = blob["gate_in_dim"]
        if blob["gate"] is not None:
            self.gate = SoftFusionGate(
                self.gate_in_dim, tuple(self.cfg.gate.hidden),
                self.cfg.gate.alpha, self.cfg.gate.temperature,
                modulate=getattr(self.cfg.gate, "modulate", False))
            self.gate.load_state_dict(blob["gate"])
            self.gate.eval()
        sch = blob["scheduler"]
        self.scheduler.d_ood = sch["d_ood"]
        self.scheduler.disagree_tau = sch["disagree_tau"]
        self.scheduler.sigma_tau = sch["sigma_tau"]
        self.scheduler.fast_coef = sch["fast_coef"]
        self.scheduler.fast_weights = sch.get("fast_weights")
        self.z_threshold = blob.get("z_threshold")
        self.z_ood_threshold = self.z_threshold
        self.max_dev = blob.get("max_dev")
        self.oof = blob.get("oof")
        self.hist = blob.get("hist", {})
        z = np.load(os.path.join(directory, "memory.npz"), allow_pickle=True)
        st = {k: z[k] for k in z.files if k != "template_keys"}
        tkeys = [str(x) for x in z["template_keys"]]
        self.memory = SchemaRAG(self.cfg.memory).load_state(st, tkeys)
        self._refresh_runtime_caches()
        self.fitted = True
        return self

"""Two-stage sparse router (`Q1` consensus / `Q2` 1.5-entmax gate) and drift veto.

By default (``SchedulerConfig.enable_ood_override = False``), routes queries along:

===============  ==================  =========================================
support domain   experts             action
===============  ==================  =========================================
in-distribution  agree               **Q1 fast path** — calibrated convex blend
OOD or disagree  —                   **Q2 gate** — 56-d 1.5-entmax sparse gate
===============  ==================  =========================================

Legacy ``Q3`` abstention and ``Q4`` bounded memory-override paths remain gated
behind ``enable_ood_override=True`` for counterfactual ablations.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..config import SchedulerConfig

Q1_FAST = 1
Q2_GATE = 2
Q3_ABSTAIN = 3
Q4_BOUNDED = 4

ANCHOR_ONLY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _anchor_only_like(w: np.ndarray) -> np.ndarray:
    out = np.zeros(len(w), dtype=np.float64)
    out[0] = 1.0
    return out


# ---------------------------------------------------------------------------
# Drift feedback
# ---------------------------------------------------------------------------
class DriftMonitor:
    """Sliding window of realised spine residuals (log y_true - a(q))."""

    def __init__(self, cfg: SchedulerConfig):
        self.cfg = cfg
        self.window: Deque[float] = deque(maxlen=max(int(cfg.drift_window), 8))

    def update(self, residual_log: float) -> None:
        if np.isfinite(residual_log):
            self.window.append(float(residual_log))

    def state(self) -> Tuple[float, float, float]:
        """Return (level, mean, sign-consistency); level 0 none / 1 mild / 2 severe."""
        n = len(self.window)
        if n < max(int(self.cfg.drift_min_feedback), 1):
            return 0.0, 0.0, 0.0
        arr = np.fromiter(self.window, dtype=np.float64, count=n)
        mean = float(arr.mean())
        sign = float(np.mean(arr > 0)) if mean > 0 else (float(np.mean(arr < 0)) if mean < 0 else 0.0)
        level = 0.0
        if abs(mean) >= self.cfg.drift_mean_tau and sign >= self.cfg.drift_sign_consistency:
            level = 1.0
        if abs(mean) >= self.cfg.drift_severe_tau and sign >= self.cfg.drift_confirm_frac:
            level = 2.0
        return level, mean, sign

    def reset(self) -> None:
        self.window.clear()


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------
@dataclass
class Decision:
    quadrant: int
    ood: bool
    disagree: bool
    drift_level: float
    drift_mean: float
    weights: np.ndarray
    override_log: Optional[float] = None
    cap_log: Optional[float] = None
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {"quadrant": self.quadrant, "ood": self.ood, "disagree": self.disagree,
                "drift_level": self.drift_level, "drift_mean": self.drift_mean,
                "reason": self.reason, "cap_log": self.cap_log,
                "weights": [float(x) for x in self.weights],
                "override_log": self.override_log}


class MetaScheduler:
    def __init__(self, cfg: Optional[SchedulerConfig] = None):
        self.cfg = cfg or SchedulerConfig()
        self.fast_coef: Optional[np.ndarray] = None      # [intercept, dl, dn]
        self.fast_weights: Optional[np.ndarray] = None   # simplex [w_L, w_T2, w_N]
        self.d_ood: Optional[float] = None
        self.disagree_tau: Optional[float] = None
        self.sigma_tau: Optional[float] = None

    # -- calibration ------------------------------------------------------
    def calibrate(self, d_knn: np.ndarray, disagree: np.ndarray, sigma: np.ndarray,
                  extra: Optional[np.ndarray] = None) -> Dict[str, float]:
        d = np.asarray(d_knn, dtype=np.float64)
        d = d[np.isfinite(d)]
        self.d_ood = (float(np.quantile(d, self.cfg.d_quantile)) if d.size
                      else (self.cfg.d_ood if self.cfg.d_ood is not None else 1.0))
        if extra is not None and np.size(extra):
            q = float(np.quantile(np.asarray(extra, dtype=np.float64), self.cfg.d_quantile))
            self.d_ood = max(self.d_ood, q)
        self.disagree_tau = float(np.quantile(np.abs(disagree), self.cfg.disagree_quantile))
        s = np.asarray(sigma, dtype=np.float64)
        s = s[np.isfinite(s)]
        self.sigma_tau = max(float(np.quantile(s, self.cfg.sigma_quantile)), 0.05) if s.size else 0.05
        self.d_ood = max(float(self.d_ood or 0.0), 0.25)
        return {"d_ood": self.d_ood, "disagree_tau": self.disagree_tau,
                "sigma_tau": self.sigma_tau}

    def fit_fast_path(self, anchor_log: np.ndarray, l_log: np.ndarray,
                      n_or_t2_log: np.ndarray, y_log_or_n_log: np.ndarray,
                      y_log: Optional[np.ndarray] = None,
                      disagree: Optional[np.ndarray] = None) -> None:
        """Fit both legacy OLS ``fast_coef`` and Q1 simplex ``fast_weights``."""
        if y_log is None:
            # Backwards-compatible 4-arg signature: (anchor_log, l_log, n_log, y_log)
            n_log = n_or_t2_log
            target = y_log_or_n_log
            A = np.column_stack([np.ones_like(anchor_log), l_log - anchor_log, n_log - anchor_log])
            coef, *_ = np.linalg.lstsq(A, target - anchor_log, rcond=None)
            self.fast_coef = coef.astype(np.float64)
            self.fast_weights = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return

        t2_log = n_or_t2_log
        n_log = y_log_or_n_log
        A = np.column_stack([np.ones_like(anchor_log), l_log - anchor_log,
                             t2_log - anchor_log, n_log - anchor_log])
        coef, *_ = np.linalg.lstsq(A, y_log - anchor_log, rcond=None)
        self.fast_coef = coef.astype(np.float64)

        # Simplex blend [w_L, w_T2, w_N] fitted on agreeing OOF rows
        mask = np.ones(len(y_log), dtype=bool)
        if disagree is not None and self.disagree_tau is not None:
            sub = np.abs(disagree) <= self.disagree_tau
            if sub.sum() >= 64:
                mask = sub
        C3 = np.column_stack([l_log[mask], t2_log[mask], n_log[mask]])
        yt = y_log[mask]
        try:
            from scipy.optimize import minimize

            delta = 2.0
            def _huber_obj(raw):
                e = np.exp(raw - np.max(raw))
                w = e / e.sum()
                diff = C3 @ w - yt
                ad = np.abs(diff)
                return float(np.mean(np.where(ad < delta, 0.5 * diff * diff, delta * (ad - 0.5 * delta))))

            res = minimize(_huber_obj, np.zeros(3), method="BFGS")
            e = np.exp(res.x - np.max(res.x))
            self.fast_weights = (e / e.sum()).astype(np.float64)
        except Exception:  # noqa: BLE001
            self.fast_weights = np.array([0.5, 0.5, 0.0], dtype=np.float64)

    # -- decision ---------------------------------------------------------
    def signals(self, *, zmax: float, d_knn: float, coverage: bool,
                disagree: float, sigma: float) -> tuple:
        """The (ood, disagree, why) triple, shared by ``decide`` and the fast path."""
        cfg = self.cfg
        ood = False
        why: List[str] = []
        d_eff = float(d_knn) * (1.0 if coverage else cfg.structure_d_scale)
        thr = (np.inf if self.d_ood is None else self.d_ood) * max(float(cfg.ood_scale), 1.0)
        if (not np.isfinite(d_eff)) or d_eff > thr:
            ood = True
            why.append(f"d_knn {d_eff:.2f}>{thr:.2f}")
        if zmax > cfg.z_ood:
            ood = True
            why.append(f"|z| {zmax:.1f}>{cfg.z_ood:.1f}")
        if cfg.require_structure and not coverage:
            ood = True
            why.append("structure-miss")

        dis_thr = np.inf if self.disagree_tau is None else float(self.disagree_tau)
        sig_thr = np.inf if self.sigma_tau is None else float(self.sigma_tau)
        dis = bool(not ood and (abs(disagree) > dis_thr
                                or (sigma > sig_thr and sigma > 0.05)))
        if abs(disagree) > dis_thr:
            why.append(f"disagree {abs(disagree):.2f}")
        if sigma > sig_thr and sigma > 0.05:
            why.append(f"sigma {sigma:.2f}")
        return ood, dis, why

    def decide(self, *, zmax: float, d_knn: float, coverage: bool, template_hit: bool,
               disagree: float, sigma: float, gate_w: np.ndarray,
               mem_resid: float, monitor: Optional[DriftMonitor],
               use_fast_weights: bool = False) -> Decision:
        cfg = self.cfg
        ood, dis, why = self.signals(zmax=zmax, d_knn=d_knn, coverage=coverage,
                                     disagree=disagree, sigma=sigma)

        drift_level, drift_mean, _ = monitor.state() if monitor is not None else (0.0, 0.0, 0.0)
        anc = _anchor_only_like(gate_w)

        if not ood and not dis:
            w = self._fast_weights(gate_w, use_fast_weights=use_fast_weights)
            return Decision(Q1_FAST, False, False, drift_level, drift_mean, w, reason="fast")

        if not getattr(cfg, "enable_ood_override", False) or not ood:
            reason = ("gate-ood:" + ",".join(why)) if ood else "gate"
            return Decision(Q2_GATE, ood, dis, drift_level, drift_mean,
                            np.asarray(gate_w, dtype=np.float64), reason=reason)

        if ood and drift_level < 2.0:
            if not coverage and not template_hit:
                return Decision(Q3_ABSTAIN, True, dis, drift_level, drift_mean,
                                anc.copy(), cap_log=0.0,
                                reason="abstain-hard:" + ",".join(why))
            excess = 0.0
            if self.d_ood and np.isfinite(d_knn) and self.d_ood > 0:
                excess = float(np.clip((d_knn - self.d_ood) / self.d_ood, 0.0, 1.0))
            if cfg.abstain_shrink >= 1.0:
                return Decision(Q3_ABSTAIN, True, dis, drift_level, drift_mean,
                                anc.copy(), cap_log=0.0,
                                reason="abstain-hard:" + ",".join(why))
            s = float(np.clip(cfg.abstain_shrink * (0.5 + 0.5 * excess), 0.0, 1.0))
            w = (1.0 - s) * np.asarray(gate_w, dtype=np.float64) + s * anc
            return Decision(Q3_ABSTAIN, True, dis, drift_level, drift_mean, w,
                            cap_log=float(cfg.max_log_scale),
                            reason="abstain:" + ",".join(why))

        # Q4: drift confirmed - bounded, memory-only correction
        if not coverage and not template_hit:
            if (drift_level >= 2.0 and abs(mem_resid) > 1e-9
                    and sigma <= max(self.sigma_tau or 0.0, 0.05)):
                cap = float(min(cfg.quad4_nocov_cap, cfg.max_log_scale))
                corr = float(np.clip(mem_resid, -cap, cap)) * cfg.quad4_trust
                return Decision(Q4_BOUNDED, True, dis, drift_level, drift_mean,
                                anc.copy(), override_log=corr,
                                reason="bounded-nocov:" + ",".join(why))
            return Decision(Q3_ABSTAIN, True, dis, drift_level, drift_mean, anc.copy(),
                            reason="drift-but-no-support")
        cap = float(min(cfg.max_log_scale, math.log(max(cfg.max_scale_ratio, 1.0))))
        corr = float(np.clip(mem_resid, -cap, cap)) * cfg.quad4_trust
        return Decision(Q4_BOUNDED, True, dis, drift_level, drift_mean, anc.copy(),
                        override_log=corr, reason="bounded:" + ",".join(why))

    # -- evidence veto -----------------------------------------------------
    def evidence_veto(self, correction: float, monitor: Optional[DriftMonitor]) -> float:
        """Bound a correction by what the query-feedback window has actually seen."""
        cfg = self.cfg
        if monitor is None:
            return correction
        level, mean, _ = monitor.state()
        if level < 1.0:
            return float(np.clip(correction, -cfg.veto_tau, cfg.veto_tau))
        allowed = abs(mean) + cfg.veto_slack
        if correction * mean >= 0.0:                    # same direction as the bias
            mag = min(abs(correction), allowed)
            return float(np.sign(correction) * mag)
        return float(np.clip(correction, -cfg.veto_tau, cfg.veto_tau))

    def _fast_weights(self, gate_w: np.ndarray, use_fast_weights: bool = False) -> np.ndarray:
        """Return Q1 consensus simplex weights when requested, else legacy slot-3 masking."""
        if use_fast_weights:
            pol = getattr(self.cfg, "q1_policy", "convex")
            fw = getattr(self, "fast_weights", None)
            if pol == "convex" and fw is not None and len(fw) == 3:
                return np.array([0.0, float(fw[0]), float(fw[1]), float(fw[2])], dtype=np.float64)
            if pol in ("L", "tree"):
                return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        w = np.asarray(gate_w, dtype=np.float64).copy()
        if len(w) >= 4:
            w[3] = 0.0
        s = w.sum()
        return w / s if s > 1e-9 else _anchor_only_like(w)

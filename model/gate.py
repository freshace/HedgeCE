"""Minimal sparse fusion gate: 2-layer SiLU MLP + temperature-scaled 1.5-entmax.

By default (``GateConfig.modulate = False``), a compact two-hidden-layer SiLU MLP
(56 -> 64 -> 32 -> 4) maps gate features directly to logits, while the optional
element-wise sigmoid input modulation ``x * sigmoid(W_g x)`` is retained only for
counterfactual ablations (``with_sigmoid``).

The gate emits a simplex over four candidates in *log* space:

    w = entmax_{1.5}( MLP(x) / T )
    log y = w_a * a + w_L * l + w_{T2} * t2 + w_N * n

``a`` is the anchor spine, ``l`` the Huber residual GBDT, ``t2`` the L2 direct
GBDT, and ``n`` the LayerNorm-SiLU MLP direct expert. Schema-RAG signals inform
the gate via metadata features rather than competing inside the candidate simplex.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GateConfig

N_CANDIDATES = 4          # anchor, L (resid GBDT), T2 (direct L2 GBDT), N (direct LayerNorm-SiLU MLP)


# ---------------------------------------------------------------------------
# numpy kernels (used by the single-query and small-batch paths)
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32)


def entmax15_numpy(z: np.ndarray) -> np.ndarray:
    """Closed-form 1.5-entmax in numpy, identical to :func:`entmax15`."""
    z = np.asarray(z, dtype=np.float32)
    z = z - np.max(z, axis=-1, keepdims=True)
    n = z.shape[-1]
    zs = -np.sort(-z, axis=-1)                       # descending
    s1 = np.cumsum(zs, axis=-1)
    s2 = np.cumsum(zs * zs, axis=-1)
    ks = np.arange(1, n + 1, dtype=np.float32)
    disc = np.maximum(s1 * s1 + ks * (4.0 - s2), 0.0)
    tau = (-s1 + np.sqrt(disc)) / (2.0 * ks)
    feas = (0.5 * zs + tau) > 0
    rev = np.flip(feas, axis=-1)
    k_sel = np.clip(n - 1 - rev.argmax(axis=-1), 0, n - 1)
    tau_sel = np.take_along_axis(tau, k_sel[..., None], axis=-1)
    p_sorted = np.maximum(0.5 * zs + tau_sel, 0.0) ** 2
    order = np.argsort(-z, axis=-1)
    p = np.empty_like(p_sorted)
    np.put_along_axis(p, order, p_sorted, axis=-1)
    return p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)


def entmax15_1d(z: np.ndarray) -> np.ndarray:
    """Zero-alloc-heavy 1D closed-form 1.5-entmax for single-query inference."""
    z = np.asarray(z, dtype=np.float32).reshape(-1)
    n = z.shape[0]
    if n == 4:
        # Sort 4 floats in Python tuple comparisons without numpy take/put_along_axis
        z0, z1, z2, z3 = float(z[0]), float(z[1]), float(z[2]), float(z[3])
        m = max(z0, z1, z2, z3)
        z0 -= m
        z1 -= m
        z2 -= m
        z3 -= m
        items = sorted(((z0, 0), (z1, 1), (z2, 2), (z3, 3)), key=lambda t: -t[0])
        s1 = 0.0
        s2 = 0.0
        tau_sel = 0.0
        for idx in range(4):
            val = items[idx][0]
            s1 += val
            s2 += val * val
            k = float(idx + 1)
            disc = max(s1 * s1 + k * (4.0 - s2), 0.0)
            tau = (-s1 + math.sqrt(disc)) / (2.0 * k)
            if 0.5 * val + tau > 0.0:
                tau_sel = tau
        p = np.empty(4, dtype=np.float32)
        tot = 0.0
        for val, orig_idx in items:
            v = max(0.5 * val + tau_sel, 0.0)
            v2 = v * v
            p[orig_idx] = v2
            tot += v2
        inv = 1.0 / max(tot, 1e-12)
        return p * np.float32(inv)
    return entmax15_numpy(z[None, :])[0]


# ---------------------------------------------------------------------------
# alpha-entmax (Peters et al. 2019), closed form for 1.5 + reference bisection
# ---------------------------------------------------------------------------
def entmax15(z: torch.Tensor) -> torch.Tensor:
    """Closed-form 1.5-entmax: ``p_i = (0.5 z_i + tau)_+^2`` with ``sum p = 1``."""
    z = z - z.max(dim=-1, keepdim=True).values
    _, n = z.shape
    zs, idx = torch.sort(z, dim=-1, descending=True)
    s1 = torch.cumsum(zs, dim=-1)
    s2 = torch.cumsum(zs * zs, dim=-1)
    ks = torch.arange(1, n + 1, device=z.device, dtype=z.dtype)
    raw = s1 * s1 + ks * (4.0 - s2)
    pos = raw > 1e-12
    safe = torch.where(pos, raw, torch.ones_like(raw))
    tau = (-s1 + torch.where(pos, torch.sqrt(safe), torch.zeros_like(raw))) / (2.0 * ks)
    feas = (0.5 * zs + tau) > 0
    rev = torch.flip(feas, dims=[-1])
    k_sel = (n - 1 - rev.float().argmax(dim=-1)).clamp(min=0, max=n - 1)
    tau_sel = tau.gather(-1, k_sel.unsqueeze(-1))
    p_sorted = torch.clamp(0.5 * zs + tau_sel, min=0.0).pow(2)
    p = torch.zeros_like(z)
    p.scatter_(-1, idx, p_sorted)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def entmax(z: torch.Tensor, alpha: float = 1.5, n_iter: int = 24) -> torch.Tensor:
    """Generic bisection implementation — the *reference* for ``entmax15``."""
    z = z.float()
    if abs(alpha - 1.0) < 1e-6:
        return torch.softmax(z, dim=-1)
    e = 1.0 if abs(alpha - 2.0) < 1e-6 else 1.0 / (alpha - 1.0)
    zs = z * (alpha - 1.0)
    zmax = zs.max(dim=-1, keepdim=True).values
    tau_lo = zmax - 1.0
    tau_hi = zmax + 1.0
    for _ in range(n_iter):
        tau = 0.5 * (tau_lo + tau_hi)
        p = torch.clamp(zs - tau, min=0.0).pow(e)
        total = p.sum(dim=-1, keepdim=True)
        too_small = total < 1.0
        tau_lo = torch.where(too_small, tau_lo, tau)
        tau_hi = torch.where(too_small, tau, tau_hi)
    tau = 0.5 * (tau_lo + tau_hi)
    p = torch.clamp(zs - tau, min=0.0).pow(e)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SoftFusionGate(nn.Module):
    def __init__(self, in_dim: int, hidden: Tuple[int, int] = (64, 32),
                 alpha: float = 1.5, temperature: float = 1.0, dropout: float = 0.0,
                 n_candidates: int = N_CANDIDATES, modulate: bool = False):
        super().__init__()
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.n_candidates = int(n_candidates)
        h1, h2 = hidden
        self.modulate = bool(modulate)
        if self.modulate:
            self.gate = nn.Linear(in_dim, in_dim)          # optional ablation sigmoid gate
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        else:
            self.gate = None
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, self.n_candidates)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.modulate and self.gate is not None:
            mod = torch.sigmoid(self.gate(x))
            h = x * mod
        else:
            h = x
        h = self.drop(F.silu(self.fc1(h)))
        h = self.drop(F.silu(self.fc2(h)))
        logits = self.out(h)
        scaled = logits / max(self.temperature, 1e-6)
        w = entmax15(scaled) if abs(self.alpha - 1.5) < 1e-6 else entmax(scaled, self.alpha)
        return w, logits

    # ------------------------------------------------------------------
    # numpy forward (single-query and small-batch inference)
    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        self._np_ready = False
        return super().train(mode)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._np_ready = False
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _np_params(self) -> Tuple[Optional[np.ndarray], ...]:
        """Cache the weight matrices as numpy arrays without walking parameters on eval()."""
        if self.training or not getattr(self, "_np_ready", False):
            if self.modulate and self.gate is not None:
                self._np_Wg = self.gate.weight.detach().cpu().numpy().T.astype(np.float32)
                self._np_bg = self.gate.bias.detach().cpu().numpy().astype(np.float32)
            else:
                self._np_Wg = None
                self._np_bg = None
            self._np_W1 = self.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            self._np_b1 = self.fc1.bias.detach().cpu().numpy().astype(np.float32)
            self._np_W2 = self.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            self._np_b2 = self.fc2.bias.detach().cpu().numpy().astype(np.float32)
            self._np_W3 = self.out.weight.detach().cpu().numpy().T.astype(np.float32)
            self._np_b3 = self.out.bias.detach().cpu().numpy().astype(np.float32)
            self._np_ready = not self.training
        return (self._np_Wg, self._np_bg, self._np_W1, self._np_b1,
                self._np_W2, self._np_b2, self._np_W3, self._np_b3)

    def forward_numpy(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Same function as :meth:`forward`, without torch's per-op overhead."""
        Wg, bg, W1, b1, W2, b2, W3, b3 = self._np_params()
        x = np.asarray(x, dtype=np.float32)
        h = x * _sigmoid(x @ Wg + bg) if (self.modulate and Wg is not None) else x
        h = _silu(h @ W1 + b1)
        h = _silu(h @ W2 + b2)
        logits = h @ W3 + b3
        scaled = logits / max(self.temperature, 1e-6)
        if abs(self.alpha - 1.5) < 1e-6:
            w = entmax15_numpy(scaled)
        else:
            w = entmax(torch.as_tensor(scaled), self.alpha).detach().cpu().numpy()
        return w, logits

    def forward_numpy_one(self, x1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """1D single-query fast path matching ``forward_numpy(x1d[None, :])``."""
        Wg, bg, W1, b1, W2, b2, W3, b3 = self._np_params()
        x = np.asarray(x1d, dtype=np.float32).reshape(-1)
        h = x * _sigmoid(x @ Wg + bg) if (self.modulate and Wg is not None) else x
        h = _silu(h @ W1 + b1)
        h = _silu(h @ W2 + b2)
        logits = h @ W3 + b3
        scaled = logits / np.float32(max(self.temperature, 1e-6))
        if abs(self.alpha - 1.5) < 1e-6:
            w = entmax15_1d(scaled)
        else:
            w = entmax(torch.as_tensor(scaled[None, :]), self.alpha).numpy()[0]
        return w, logits

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class GateFitResult:
    model: SoftFusionGate
    history: Dict[str, list]
    best_epoch: int


def split_gate_train_val(n: int, seed: int, val_frac: float = 0.15,
                         groups: Optional[np.ndarray] = None
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically split ``n`` pool indices into (train_idx, val_idx, val_mask)."""
    rng = np.random.RandomState(seed)
    va_mask = np.zeros(n, dtype=bool)
    if groups is not None and len(groups) == n:
        uniq = np.unique(groups)
        if len(uniq) >= 2:
            n_vg = max(1, int(len(uniq) * val_frac))
            val_g = set(rng.permutation(uniq)[:n_vg])
            va_mask = np.isin(groups, list(val_g))
            if va_mask.sum() < 8 or (~va_mask).sum() < 8:
                groups = None
            else:
                return np.flatnonzero(~va_mask), np.flatnonzero(va_mask), va_mask
    perm = rng.permutation(n)
    n_val = max(int(n * val_frac), 1)
    va = perm[:n_val]
    tr = perm[n_val:]
    va_mask = np.zeros(n, dtype=bool)
    va_mask[va] = True
    return tr, va, va_mask


def train_gate(X: np.ndarray, cand: np.ndarray, y_log: np.ndarray,
               cfg: Optional[GateConfig] = None,
               val_frac: float = 0.15, verbose: bool = False,
               sample_weight: Optional[np.ndarray] = None,
               groups: Optional[np.ndarray] = None) -> GateFitResult:
    """Fit the gate on frozen candidates with optional template-grouped validation."""
    cfg = cfg or GateConfig()
    torch.manual_seed(cfg.seed)
    n = X.shape[0]
    tr, va, _ = split_gate_train_val(n, cfg.seed, val_frac=val_frac, groups=groups)

    Xt = torch.as_tensor(X, dtype=torch.float32)
    Ct = torch.as_tensor(cand, dtype=torch.float32)
    Yt = torch.as_tensor(y_log, dtype=torch.float32).reshape(-1, 1)
    if sample_weight is None:
        Wt = torch.ones(len(y_log), dtype=torch.float32).reshape(-1, 1)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1, 1)
        Wt = torch.as_tensor(sw / max(float(sw.mean()), 1e-9), dtype=torch.float32)

    n_cand = int(cand.shape[1])
    model = SoftFusionGate(X.shape[1], tuple(cfg.hidden), cfg.alpha, cfg.temperature,
                           cfg.dropout, n_candidates=n_cand,
                           modulate=getattr(cfg, "modulate", False))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist = {"train": [], "val": []}
    best = (float("inf"), -1, None)
    patience = int(getattr(cfg, "patience", 25) or 25)
    va_t = torch.as_tensor(va, dtype=torch.long)
    idx_tr = torch.as_tensor(tr, dtype=torch.long)

    for epoch in range(cfg.epochs):
        model.train()
        g = torch.Generator().manual_seed(cfg.seed + epoch)
        perm_e = idx_tr[torch.randperm(idx_tr.numel(), generator=g)]
        tot = 0.0
        for i in range(0, perm_e.numel(), cfg.batch_size):
            b = perm_e[i:i + cfg.batch_size]
            if b.numel() < 8:
                continue
            w, _ = model(Xt[b])
            y = (w * Ct[b]).sum(dim=1, keepdim=True)
            elem = F.huber_loss(y, Yt[b], delta=cfg.huber_delta, reduction="none")
            loss = (elem * Wt[b]).mean()
            if cfg.entropy_reg > 0:
                ent = -(w * torch.log(w + 1e-9)).sum(dim=1).mean()
                loss = loss + cfg.entropy_reg * ent
            if cfg.anchor_prior > 0:
                loss = loss + cfg.anchor_prior * (1.0 - w[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * b.numel()
        model.eval()
        with torch.no_grad():
            wv, _ = model(Xt[va_t])
            yv = (wv * Ct[va_t]).sum(dim=1, keepdim=True)
            ev = F.huber_loss(yv, Yt[va_t], delta=cfg.huber_delta, reduction="none")
            val = float((ev * Wt[va_t]).mean().item())
        hist["train"].append(tot / max(perm_e.numel(), 1))
        hist["val"].append(val)
        if val < best[0] - 1e-6:
            best = (val, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
        elif best[1] >= 0 and (epoch - best[1]) >= patience:
            if verbose:
                print(f"    gate early stop at epoch {epoch} (best {best[1]})", flush=True)
            break
        if verbose and (epoch % 20 == 0 or epoch == cfg.epochs - 1):
            print(f"    gate epoch {epoch:3d} train {hist['train'][-1]:.4f} val {val:.4f}", flush=True)

    if best[2] is not None:
        model.load_state_dict(best[2])
    model.eval()
    return GateFitResult(model, hist, best[1])


def predict_gate(model: SoftFusionGate, X: np.ndarray, cand: np.ndarray,
                 batch: int = 4096, numpy_threshold: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y_log, weights) for a batch of queries."""
    if X.shape[0] <= numpy_threshold and hasattr(model, "forward_numpy"):
        w, _ = model.forward_numpy(X)
        y = (w.astype(np.float64) * np.asarray(cand, dtype=np.float64)).sum(axis=1)
        return y, w.astype(np.float64)
    n_cand = getattr(model, "n_candidates", cand.shape[1])
    out_w = np.zeros((X.shape[0], n_cand), dtype=np.float64)
    out_y = np.zeros(X.shape[0], dtype=np.float64)
    with torch.no_grad():
        for i in range(0, X.shape[0], batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32)
            cb = torch.as_tensor(cand[i:i + batch], dtype=torch.float32)
            w, _ = model(xb)
            y = (w * cb).sum(dim=1)
            out_w[i:i + batch] = w.numpy()
            out_y[i:i + batch] = y.numpy()
    return out_y, out_w

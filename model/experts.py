"""Three heterogeneous cardinality experts.

Complementarity comes from *both* prediction target and loss/model family:

``L``   ``TreeExpert`` — LightGBM with Huber(0.9) on the anchor residual
        ``r = log y_true - log anchor``. Robust on common query regimes and
        sharp on threshold rules.
``T2``  ``DirectTreeExpert`` — LightGBM with L2 loss predicting ``log y_true``
        directly (no subtraction of anchor errors, quadratic tail focus).
``N``   ``NeuralExpert`` — LayerNorm + SiLU MLP (96, 48) trained with
        Huber(2.0) predicting ``log y_true`` directly (smooth inductive bias).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

try:  # torch is optional for tree-only ablations
    import torch
    import torch.nn as nn
except Exception:  # noqa: BLE001
    torch = None
    nn = None


def _fit_lgb_regressor(
    params: Dict[str, object],
    X: np.ndarray,
    y: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(**params)
    callbacks = [lgb.early_stopping(30, verbose=False)] if (X_val is not None and len(X_val)) else None
    eval_set = [(X_val, y_val)] if (X_val is not None and len(X_val)) else None
    model.fit(X, y, eval_set=eval_set, callbacks=callbacks)
    # Single-query inference: LightGBM's OpenMP fan-out costs more than the
    # tree traversal itself on a 1x45 input (~1.1 ms vs ~0.05 ms).
    try:
        model.set_params(n_jobs=1)
    except Exception:  # noqa: BLE001
        pass
    return model


def _predict_lgb_raw(model: object, X: np.ndarray) -> np.ndarray:
    """Predict through raw Booster to skip sklearn feature-name validation."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    booster = getattr(model, "booster_", None)
    if booster is not None:
        return np.asarray(booster.predict(X32), dtype=np.float64)
    return np.asarray(model.predict(X32), dtype=np.float64)


# ---------------------------------------------------------------------------
# L: Huber residual GBDT
# ---------------------------------------------------------------------------
@dataclass
class TreeExpert:
    n_estimators: int = 250
    num_leaves: int = 63
    learning_rate: float = 0.06
    min_child_samples: int = 20
    subsample: float = 0.9
    colsample: float = 0.9
    seed: int = 42
    model: object = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> "TreeExpert":
        params = dict(
            objective="huber", alpha=0.9, n_estimators=self.n_estimators,
            num_leaves=self.num_leaves, learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples, subsample=self.subsample,
            subsample_freq=1, colsample_bytree=self.colsample,
            reg_lambda=1.0, random_state=self.seed, n_jobs=max(os.cpu_count() or 1, 1),
            verbose=-1,
        )
        self.model = _fit_lgb_regressor(params, X, y, X_val=X_val, y_val=y_val)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _predict_lgb_raw(self.model, X)


# ---------------------------------------------------------------------------
# T2: Direct-target L2 GBDT
# ---------------------------------------------------------------------------
@dataclass
class DirectTreeExpert:
    n_estimators: int = 250
    num_leaves: int = 63
    learning_rate: float = 0.06
    min_child_samples: int = 15
    subsample: float = 0.85
    colsample: float = 0.75
    reg_lambda: float = 2.0
    seed: int = 142
    model: object = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> "DirectTreeExpert":
        params = dict(
            objective="regression", n_estimators=self.n_estimators,
            num_leaves=self.num_leaves, learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples, subsample=self.subsample,
            subsample_freq=1, colsample_bytree=self.colsample,
            reg_lambda=self.reg_lambda, random_state=self.seed,
            n_jobs=max(os.cpu_count() or 1, 1), verbose=-1,
        )
        self.model = _fit_lgb_regressor(params, X, y, X_val=X_val, y_val=y_val)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _predict_lgb_raw(self.model, X)


# ---------------------------------------------------------------------------
# N: Smooth LayerNorm + SiLU MLP (with cached NumPy forward for fast inference)
# ---------------------------------------------------------------------------
def _plain_mlp(in_dim: int, hidden: Tuple[int, int] = (64, 32), dropout: float = 0.0):
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def _ln_mlp(in_dim: int, hidden: Tuple[int, int] = (128, 64)):
    h1, h2 = hidden
    return nn.Sequential(
        nn.Linear(in_dim, h1),
        nn.LayerNorm(h1),
        nn.SiLU(),
        nn.Linear(h1, h2),
        nn.LayerNorm(h2),
        nn.SiLU(),
        nn.Linear(h2, 1),
    )


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _layer_norm_2d(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=1, keepdims=True)
    d = x - m
    v = (d * d).mean(axis=1, keepdims=True)
    return (d / np.sqrt(v + eps)) * g + b


class NeuralExpert:
    def __init__(self, in_dim: int, hidden: Tuple[int, int] = (96, 48),
                 lr: float = 4e-3, epochs: int = 120, batch: int = 2048,
                 weight_decay: float = 2e-4, seed: int = 7, device: str = "cpu",
                 loss: str = "huber", huber_delta: float = 2.0,
                 tail_cap: float = 8.0, arch: str = "ln_mlp"):
        self.in_dim = int(in_dim)
        self.hidden = tuple(hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch = int(batch)
        self.wd = float(weight_decay)
        self.seed = int(seed)
        self.device = device
        self.loss = loss
        self.huber_delta = float(huber_delta)
        self.tail_cap = float(tail_cap)
        self.arch = str(arch)
        self.net = None
        self.x_mean = None
        self.x_std = None
        self._np_ready = False

    def _build_net(self):
        if self.arch == "ln_mlp":
            return _ln_mlp(self.in_dim, self.hidden).to(self.device)
        return _plain_mlp(self.in_dim, self.hidden).to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray,
            groups: Optional[np.ndarray] = None) -> "NeuralExpert":
        if torch is None:
            raise RuntimeError("torch unavailable")
        torch.manual_seed(self.seed)
        self.x_mean = X.mean(0, keepdims=True)
        self.x_std = X.std(0, keepdims=True) + 1e-6
        Xs = (X - self.x_mean) / self.x_std
        self.net = self._build_net()
        self._np_ready = False
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        Xt = torch.as_tensor(Xs, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=self.device).reshape(-1, 1)
        n = Xt.shape[0]
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        huber = nn.HuberLoss(delta=self.huber_delta)

        if groups is not None and len(groups) == n:
            uniq = np.unique(groups)
            rng = np.random.RandomState(self.seed)
            val_groups = set(rng.permutation(uniq)[: max(1, int(0.1 * len(uniq)))])
            val_mask = np.isin(groups, list(val_groups))
            if val_mask.sum() < 8 or (~val_mask).sum() < 8:
                val_mask = np.zeros(n, dtype=bool)
        else:
            val_mask = np.zeros(n, dtype=bool)
        tr_idx = torch.as_tensor(np.flatnonzero(~val_mask), dtype=torch.long, device=self.device)
        va_idx = (torch.as_tensor(np.flatnonzero(val_mask), dtype=torch.long, device=self.device)
                  if val_mask.any() else None)

        def _loss(pred, target):
            if self.loss == "exp_tail":
                err = (pred - target).abs()
                return torch.exp(torch.clamp(err, max=self.tail_cap)).mean() + huber(pred, target)
            return huber(pred, target)

        best = (float("inf"), None, -1)
        patience = 0
        self.net.train()
        for epoch in range(self.epochs):
            perm = tr_idx[torch.randperm(tr_idx.numel(), generator=g).to(self.device)]
            for i in range(0, perm.numel(), self.batch):
                idx = perm[i:i + self.batch]
                if idx.numel() < 8:
                    continue
                opt.zero_grad()
                loss = _loss(self.net(Xt[idx]), yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()
            if va_idx is not None:
                self.net.eval()
                with torch.no_grad():
                    vloss = float(huber(self.net(Xt[va_idx]), yt[va_idx]).item())
                self.net.train()
                if vloss < best[0] - 1e-5:
                    best = (vloss, {k: v.detach().clone() for k, v in self.net.state_dict().items()},
                            epoch)
                    patience = 0
                else:
                    patience += 1
                    if patience >= 15:
                        break
        if best[1] is not None:
            self.net.load_state_dict(best[1])
            self.best_epoch = best[2]
        self.net.eval()
        self._np_ready = False
        self._sync_numpy()
        return self

    def _sync_numpy(self) -> Tuple[np.ndarray, ...]:
        if not getattr(self, "_np_ready", False):
            self._xm32 = np.asarray(self.x_mean, dtype=np.float32).reshape(-1)
            self._inv_xs32 = (1.0 / np.asarray(self.x_std, dtype=np.float32)).reshape(-1)
            mods = list(self.net)
            if self.arch == "ln_mlp":
                # Sequential: Linear(0), LN(1), SiLU(2), Linear(3), LN(4), SiLU(5), Linear(6)
                self._np_weights = (
                    mods[0].weight.detach().cpu().numpy().T.astype(np.float32),
                    mods[0].bias.detach().cpu().numpy().astype(np.float32),
                    mods[1].weight.detach().cpu().numpy().astype(np.float32),
                    mods[1].bias.detach().cpu().numpy().astype(np.float32),
                    mods[3].weight.detach().cpu().numpy().T.astype(np.float32),
                    mods[3].bias.detach().cpu().numpy().astype(np.float32),
                    mods[4].weight.detach().cpu().numpy().astype(np.float32),
                    mods[4].bias.detach().cpu().numpy().astype(np.float32),
                    mods[6].weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
                    float(mods[6].bias.detach().cpu().numpy().reshape(-1)[0]),
                )
            else:
                self._np_weights = (
                    mods[0].weight.detach().cpu().numpy().T.astype(np.float32),
                    mods[0].bias.detach().cpu().numpy().astype(np.float32),
                    mods[2].weight.detach().cpu().numpy().T.astype(np.float32),
                    mods[2].bias.detach().cpu().numpy().astype(np.float32),
                    mods[4].weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
                    float(mods[4].bias.detach().cpu().numpy().reshape(-1)[0]),
                )
            self._np_ready = True
        return self._np_weights

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("NeuralExpert not fitted")
        weights = self._sync_numpy()
        Xs = (np.asarray(X, dtype=np.float32) - self._xm32) * self._inv_xs32
        if self.arch == "ln_mlp":
            W1, b1, g1, ob1, W2, b2, g2, ob2, w3, b3 = weights
            h = _layer_norm_2d(Xs @ W1 + b1, g1, ob1)
            h = h * _sigmoid_np(h)
            h = _layer_norm_2d(h @ W2 + b2, g2, ob2)
            h = h * _sigmoid_np(h)
            return (h @ w3 + b3).astype(np.float64)
        W1, b1, W2, b2, w3, b3 = weights
        h = Xs @ W1 + b1
        h = h * _sigmoid_np(h)
        h = h @ W2 + b2
        h = h * _sigmoid_np(h)
        return (h @ w3 + b3).astype(np.float64)

    def predict_one(self, x1d: np.ndarray) -> float:
        """1D scalar fast path matching predict(x1d[None, :])[0] to < 1e-5."""
        if self.net is None:
            raise RuntimeError("NeuralExpert not fitted")
        weights = self._sync_numpy()
        xs = (np.asarray(x1d, dtype=np.float32).reshape(-1) - self._xm32) * self._inv_xs32
        if self.arch == "ln_mlp":
            W1, b1, g1, ob1, W2, b2, g2, ob2, w3, b3 = weights
            h = xs @ W1 + b1
            m = float(h.mean())
            d = h - m
            h = (d / math.sqrt(float(np.dot(d, d) / d.size) + 1e-5)) * g1 + ob1
            h = h * _sigmoid_np(h)
            h = h @ W2 + b2
            m = float(h.mean())
            d = h - m
            h = (d / math.sqrt(float(np.dot(d, d) / d.size) + 1e-5)) * g2 + ob2
            h = h * _sigmoid_np(h)
            return float(np.dot(h, w3) + b3)
        W1, b1, W2, b2, w3, b3 = weights
        h = xs @ W1 + b1
        h = h * _sigmoid_np(h)
        h = h @ W2 + b2
        h = h * _sigmoid_np(h)
        return float(np.dot(h, w3) + b3)

    def predict(self, X: np.ndarray, numpy_threshold: int = 64) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("NeuralExpert not fitted")
        X = np.asarray(X)
        if X.shape[0] <= numpy_threshold and self.device == "cpu":
            return self.predict_numpy(X)
        Xs = (X - self.x_mean) / self.x_std
        with torch.no_grad():
            out = self.net(torch.as_tensor(Xs, dtype=torch.float32, device=self.device))
        return out.detach().cpu().numpy().reshape(-1).astype(np.float64)

    # -- persistence -------------------------------------------------
    def state_dict(self) -> Dict:
        return {"net": self.net.state_dict() if self.net is not None else None,
                "x_mean": self.x_mean, "x_std": self.x_std,
                "in_dim": self.in_dim, "hidden": self.hidden,
                "arch": self.arch}

    def load_state(self, st: Dict) -> "NeuralExpert":
        self.in_dim = int(st["in_dim"])
        self.hidden = tuple(st["hidden"])
        self.arch = str(st.get("arch", "mlp"))
        self.x_mean, self.x_std = st["x_mean"], st["x_std"]
        self.net = self._build_net()
        self.net.load_state_dict(st["net"])
        self.net.eval()
        self._np_ready = False
        self._sync_numpy()
        return self


def expert_matrix(Z: np.ndarray, anchor_log: np.ndarray) -> np.ndarray:
    """Expert input: Z-scored features + the anchor in log space."""
    return np.concatenate([Z, anchor_log.reshape(-1, 1)], axis=1)

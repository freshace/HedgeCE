"""Typed configuration for AdaCE-v9.

Every knob that changes a reported number lives here, is serialised into the
run manifest, and is echoed into ``results/<run>/config.json`` so a reader can
reproduce a table cell from the artifact alone.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ADACEV9_DIR = os.path.dirname(os.path.abspath(__file__))
UNIVERSAL_DIR = os.path.abspath(os.path.join(ADACEV9_DIR, "..", ".."))
PROJECT_DIR = os.path.abspath(os.path.join(UNIVERSAL_DIR, ".."))

DATA_ROOT = os.environ.get("HEDGECE_DATA_ROOT") or os.path.join(PROJECT_DIR, "datas", "datas")
CSV_ROOT = os.path.join(DATA_ROOT, "datasets")
WORKLOAD_ROOT = os.path.join(DATA_ROOT, "workloads")
V9_ROOT = os.path.join(UNIVERSAL_DIR, "adace", "adacev9")
_LOCAL_CACHE = os.path.join(V9_ROOT, "baselines", "cache")
LEGACY_V8_CACHE = os.path.join(UNIVERSAL_DIR, "adace", "results", "experiments_12config")
V8_CACHE = os.environ.get("HEDGECE_CACHE_ROOT") or (
    _LOCAL_CACHE if os.path.isdir(_LOCAL_CACHE) else LEGACY_V8_CACHE
)
V8_AUDIT = os.path.join(V8_CACHE, "_audit")
CATALOG_ROOT = os.path.join(V9_ROOT, "catalog", "data")
RESULTS_ROOT = os.path.join(V9_ROOT, "results")


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------
@dataclass
class CatalogConfig:
    """Equi-depth statistics build."""

    n_bins: int = 64              # equi-depth bins (v8 used 40 equi-WIDTH bins)
    top_k_mcv: int = 64           # most-common-values kept per column
    prefix_len: int = 4           # string prefix length for LIKE / NDV slicing
    sample_rows: int = 60_000     # uniform row sample per table (anchor + hists)
    chunk_rows: int = 400_000     # CSV read chunk
    max_code_values: int = 400_000  # code-map capacity for string columns
    numeric_tol: float = 1e-12

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class AnchorConfig:
    """Endogenous anchor."""

    mode: str = "sample"          # "sample" (row sample, intra-table correlation) | "hist"
    join_mode: str = "fanout"     # "fanout" (ndv division) | "independence" (cartesian)
    hub_weight: float = 0.25      # geometric blend toward the rank-aligned hub estimate
    band_alpha: float = 100.0     # widen the feasible band on both sides
    floor: float = 1.0
    hist_blend: float = 0.0       # 0 = sample only, 1 = histogram only (used for ablation)
    cap_log_gap: float = 30.0     # numerical guard on log estimates

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class MemoryConfig:
    """Lightweight schema-RAG."""

    k: int = 8                    # neighbours inside the structural bucket
    max_slots: int = 60_000
    max_candidates: int = 8_192  # cap per retrieval (latency guard, stride subsample)
    zscore: bool = True           # mandatory fix for the v8 pg_slot scale bug
    cosine: bool = False          # euclidean on z-scored features by default
    temperature: float = 0.25     # softmax temperature on negative distance
    decay_half_life: float = 4_000.0   # in "query steps" (sliding-window decay)
    min_support: int = 3          # slots needed before w_mem is trusted
    density_k: int = 8            # k used to define local density d_self
    ood_quantile: float = 0.99    # pool quantile of d_knn used as the OOD threshold
    fallback_global: bool = True  # degrade to global kNN when the bucket is empty
    fallback_penalty: float = 1.0  # exponential trust decay penalty exp(-fallback_penalty) on global fallback
    degraded_trust: float = 0.7   # residual trust on a near-structure (coarse) hit
    degraded_distance_penalty: float = 0.35   # d_knn inflation on a coarse hit
    portable_features: str = "meta"   # "meta" | "full" (off-by-default extended portable features)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class GateConfig:
    """Minimal soft-fusion gate (no cross-expert attention, no Gumbel heads)."""

    hidden: Tuple[int, int] = (64, 32)
    alpha: float = 1.5            # alpha-entmax (1.0 = softmax, 1.5 = sparse)
    temperature: float = 2.0
    dropout: float = 0.15
    lr: float = 3e-3
    weight_decay: float = 1e-2
    epochs: int = 180
    patience: int = 25
    batch_size: int = 1024
    huber_delta: float = 2.5
    entropy_reg: float = 0.0
    anchor_prior: float = 0.0
    seed: int = 42
    candidates: str = "oof"       # "oof" (cross-fitted) | "final" (deployment experts)
    tail_weight: bool = False
    modulate: bool = False        # simplified default: plain 2-layer SiLU MLP (True = ablation)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["hidden"] = list(d["hidden"])
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "GateConfig":
        d = dict(d)
        if "hidden" in d:
            d["hidden"] = tuple(d["hidden"])
        valid = {f for f in GateConfig.__dataclass_fields__}
        return GateConfig(**{k: v for k, v in d.items() if k in valid})


@dataclass
class SchedulerConfig:
    """Four-quadrant meta-scheduler + OOD abstention."""

    # signal A — support-domain familiarity
    d_ood: Optional[float] = None      # calibrated on the pool at fit time
    d_quantile: float = 0.99
    z_ood: float = 8.0                 # |z| beyond this on any feature = OOD
    ood_scale: float = 2.0             # d_ood margin: LOO pool distance is a *lower* bound
                                       # for a genuinely new query template
    require_structure: bool = False    # bucket miss *alone* marks OOD (too aggressive)
    structure_d_scale: float = 2.0     # d_knn inflation on a structural miss

    # signal B — expert disagreement / uncertainty
    disagree_tau: Optional[float] = None   # max pairwise expert spread (log space)
    disagree_quantile: float = 0.50
    sigma_tau: Optional[float] = None      # memory residual std threshold
    sigma_quantile: float = 0.90

    # drift feedback (online sliding window of realised residuals)
    drift_window: int = 256
    drift_min_feedback: int = 64
    drift_mean_tau: float = 0.25       # |mean resid| (log) to call it drift
    drift_sign_consistency: float = 0.70
    drift_severe_tau: float = 0.60     # |mean resid| to call it severe
    drift_confirm_frac: float = 0.70   # fraction of window sharing the sign

    # safety envelope
    abstain_shrink: float = 1.0        # 1.0 = hard abstention (w_anchor = 1) in Q3
    max_log_scale: float = 1.0         # quadrant 4: |correction| <= 1.0 in log (e2.7x)
    max_scale_ratio: float = 3.0       # cap on multiplicative correction
    quad4_trust: float = 0.75          # share of the bounded correction applied
    portable_mem_weight: float = 0.75  # memory share when only the portable view exists
    # evidence veto (query feedback): the windowed realised residual bounds how far
    # a correction may move away from the spine, in *every* quadrant
    veto_tau: float = 0.0              # |correction| allowed when the window says "no bias"
    q1_policy: str = "convex"          # Q1 output: "convex" | "L" | "linear"
    veto_slack: float = 0.5            # allowed excess over |windowed mean|
    enable_ood_override: bool = False  # simplified default: two-stage Q1/Q2 + veto (True = legacy Q3/Q4 ablation)
    quad4_nocov_cap: float = 0.5       # cap when Q4 fires without structural support

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class V9Config:
    """Whole-system configuration."""

    dataset: str = "imdb"
    anchor_source: str = "endogenous"    # "endogenous" | "planner"
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    anchor: AnchorConfig = field(default_factory=AnchorConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    seeds: Tuple[int, ...] = (42, 43, 44)
    device: str = "cpu"
    n_boot: int = 2000
    catalog_dir: str = CATALOG_ROOT
    results_dir: str = RESULTS_ROOT

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "anchor_source": self.anchor_source,
            "catalog": self.catalog.to_dict(),
            "anchor": self.anchor.to_dict(),
            "memory": self.memory.to_dict(),
            "gate": self.gate.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "seeds": list(self.seeds),
            "device": self.device,
            "n_boot": self.n_boot,
        }

    def dump(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=1)

    # -- construction ------------------------------------------------------
    @staticmethod
    def load(path: str) -> "V9Config":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return V9Config.from_dict(raw)

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "V9Config":
        raw = dict(raw or {})
        cfg = V9Config()
        if "dataset" in raw:
            cfg.dataset = str(raw["dataset"])
        if "anchor_source" in raw:
            cfg.anchor_source = str(raw["anchor_source"])
        for key, cls in (("catalog", CatalogConfig), ("anchor", AnchorConfig),
                         ("memory", MemoryConfig), ("scheduler", SchedulerConfig)):
            if key in raw and raw[key]:
                cfg.__dict__[key] = cls(**{k: v for k, v in raw[key].items()
                                           if k in cls.__dataclass_fields__})
        if "gate" in raw and raw["gate"]:
            cfg.gate = GateConfig.from_dict(raw["gate"])
        if "seeds" in raw:
            cfg.seeds = tuple(int(s) for s in raw["seeds"])
        for key in ("device", "n_boot", "catalog_dir", "results_dir"):
            if key in raw:
                cfg.__dict__[key] = raw[key]
        return cfg

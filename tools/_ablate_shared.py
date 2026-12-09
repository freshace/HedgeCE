"""Shared OOF gate-variant fitting and counterfactual inference for scenario ablations."""
from __future__ import annotations

import copy
import math
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from universal.adace.adacev9.config import GateConfig, MemoryConfig
from universal.adace.adacev9.features.featurize import FeaturePack
from universal.adace.adacev9.memory.schema_rag import SchemaRAG
from universal.adace.adacev9.model.experts import expert_matrix
from universal.adace.adacev9.model.gate import predict_gate, train_gate
from universal.adace.adacev9.model.scheduler import ANCHOR_ONLY, DriftMonitor, MetaScheduler
from universal.adace.adacev9.model.system import AdaCEv9


@dataclass
class GateAblationSuite:
    gates: Dict[str, object]
    rag_raw: SchemaRAG
    sch_raw: MetaScheduler


@dataclass(frozen=True)
class VariantSpec:
    mode: str                 # "gated" | "anchor_only" | "l_only" | "t2_only" | "n_only" | "experts_equal" | "memory_only"
    gate_key: str = "full"
    rag_key: str = "z"        # "z" | "raw" | "norag"
    use_scheduler: bool = True
    hard_abstain: bool = False
    use_veto: bool = True
    use_band_clamp: bool = True
    no_q3q4: bool = False
    with_q3q4: bool = False


def _build_oof_pool_ctx(sysm: AdaCEv9, cfg, pack_pool: FeaturePack, y_pool: np.ndarray) -> dict:
    oof = getattr(sysm, "oof", None)
    if oof is None or len(oof["l"]) != len(y_pool) or "t2" not in oof:
        raise RuntimeError(
            f"OOF artifact missing or pool length mismatch ({len(oof['l']) if oof else None} vs {len(y_pool)})"
        )
    Z_pool = sysm.scaler.transform(pack_pool.X)
    a_pool = pack_pool.anchor_log
    resid_pool = y_pool - a_pool
    l_oof = np.asarray(oof["l"], dtype=np.float64)
    t2_oof = np.asarray(oof["t2"], dtype=np.float64)
    n_oof = np.asarray(oof["n"], dtype=np.float64)
    groups = oof.get("groups")
    if groups is None:
        groups = np.array(
            [zlib.crc32(t.encode()) & 0x7FFFFFFF for t in pack_pool.template_keys],
            dtype=np.int64,
        )
    loto_mask = np.ones(len(y_pool), dtype=bool)
    hits_pool = sysm._memory_hits(
        Z_pool, pack_pool, exclude_self=True, exclude_template_mask=loto_mask
    )
    l_log_g = a_pool + l_oof
    t2_log_g = a_pool + t2_oof
    n_log_g = a_pool + n_oof
    cand_pool = np.column_stack([a_pool, l_log_g, t2_log_g, n_log_g])
    Xg_pool = AdaCEv9.gate_features(
        Z_pool, a_pool, l_log_g, t2_log_g, n_log_g,
        hits_pool["mem_resid"], hits_pool["d_knn"], hits_pool["sigma"],
        hits_pool["coverage"], hits_pool["template_hit"], hits_pool["degraded"],
    )
    tail_w = 1.0 + np.abs(resid_pool) if getattr(cfg.gate, "tail_weight", False) else None
    return {
        "Z_pool": Z_pool, "a_pool": a_pool, "resid_pool": resid_pool,
        "l_log_g": l_log_g, "t2_log_g": t2_log_g, "n_log_g": n_log_g,
        "cand_pool": cand_pool, "Xg_pool": Xg_pool, "groups": groups,
        "loto_mask": loto_mask, "tail_w": tail_w,
        "dis_pool": AdaCEv9.expert_disagree(l_log_g, t2_log_g, n_log_g),
    }


def _fit_gate_from_ctx(cfg, ctx: dict, name: str, Xg_in: np.ndarray, *,
                       modulate: Optional[bool] = None, alpha_override: Optional[float] = None,
                       verbose: bool = True):
    eff_mod = cfg.gate.modulate if modulate is None else bool(modulate)
    gcfg = GateConfig(
        hidden=cfg.gate.hidden,
        alpha=float(alpha_override) if alpha_override is not None else cfg.gate.alpha,
        temperature=cfg.gate.temperature, dropout=cfg.gate.dropout,
        lr=cfg.gate.lr, weight_decay=cfg.gate.weight_decay, epochs=cfg.gate.epochs,
        patience=cfg.gate.patience, batch_size=cfg.gate.batch_size,
        huber_delta=cfg.gate.huber_delta, entropy_reg=cfg.gate.entropy_reg,
        anchor_prior=cfg.gate.anchor_prior, seed=cfg.gate.seed,
        tail_weight=cfg.gate.tail_weight, modulate=eff_mod,
    )
    if verbose:
        print(f"[ablate_shared] fitting gate={name} ({Xg_in.shape[0]}x{Xg_in.shape[1]})", flush=True)
    return train_gate(
        Xg_in, ctx["cand_pool"], ctx["a_pool"] + ctx["resid_pool"], gcfg,
        sample_weight=ctx["tail_w"], groups=ctx["groups"],
    ).model


def fit_two_gates(
    sysm: AdaCEv9,
    cfg,
    pack_pool: FeaturePack,
    y_pool: np.ndarray,
    verbose: bool = False,
) -> Dict[str, object]:
    """Fit ``full`` (plain MLP) and ``with_sigmoid`` counterfactual gate."""
    ctx = _build_oof_pool_ctx(sysm, cfg, pack_pool, y_pool)
    return {
        "full": _fit_gate_from_ctx(cfg, ctx, "full", ctx["Xg_pool"], modulate=False, verbose=verbose),
        "with_sigmoid": _fit_gate_from_ctx(cfg, ctx, "with_sigmoid", ctx["Xg_pool"], modulate=True, verbose=verbose),
    }


def fit_gate_ablation_suite(
    sysm: AdaCEv9,
    cfg,
    pack_pool: FeaturePack,
    y_pool: np.ndarray,
    verbose: bool = True,
) -> GateAblationSuite:
    """Fit all counterfactual gate networks on identical frozen LOTO OOF inputs."""
    ctx = _build_oof_pool_ctx(sysm, cfg, pack_pool, y_pool)
    Xg_pool = ctx["Xg_pool"]
    Xg_pool_nm = Xg_pool.copy()
    Xg_pool_nm[:, 48:54] = 0.0

    rag_raw = SchemaRAG(MemoryConfig(zscore=False)).fit(
        pack_pool.X, pack_pool.struct_keys, pack_pool.template_keys, ctx["resid_pool"],
        struct_coarse=pack_pool.struct_coarse,
    )
    hits_raw = sysm._memory_hits(
        pack_pool.X, pack_pool, exclude_self=True, exclude_template_mask=ctx["loto_mask"], rag=rag_raw
    )
    sch_raw = MetaScheduler(cfg.scheduler)
    sch_raw.calibrate(hits_raw["d_knn"], ctx["dis_pool"], hits_raw["sigma"])
    if sysm.scheduler.fast_weights is not None:
        sch_raw.fast_weights = sysm.scheduler.fast_weights.copy()
    if sysm.scheduler.fast_coef is not None:
        sch_raw.fast_coef = sysm.scheduler.fast_coef.copy()
    Xg_pool_raw = AdaCEv9.gate_features(
        ctx["Z_pool"], ctx["a_pool"], ctx["l_log_g"], ctx["t2_log_g"], ctx["n_log_g"],
        hits_raw["mem_resid"], hits_raw["d_knn"], hits_raw["sigma"],
        hits_raw["coverage"], hits_raw["template_hit"], hits_raw["degraded"],
    )

    gates = {
        "full": _fit_gate_from_ctx(cfg, ctx, "full", Xg_pool, modulate=False, verbose=verbose),
        "with_sigmoid": _fit_gate_from_ctx(cfg, ctx, "with_sigmoid", Xg_pool, modulate=True, verbose=verbose),
        "softmax_gate": _fit_gate_from_ctx(cfg, ctx, "softmax_gate", Xg_pool, modulate=False, alpha_override=1.0, verbose=verbose),
        "no_memory": _fit_gate_from_ctx(cfg, ctx, "no_memory", Xg_pool_nm, modulate=False, verbose=verbose),
        "memory_zscore_off": _fit_gate_from_ctx(cfg, ctx, "memory_zscore_off", Xg_pool_raw, modulate=False, verbose=verbose),
    }
    return GateAblationSuite(gates=gates, rag_raw=rag_raw, sch_raw=sch_raw)


def prepare_eval_pack_light(
    sysm: AdaCEv9,
    pack: FeaturePack,
    gates: Dict[str, object],
) -> Dict[str, object]:
    """Lightweight precomputation for ``full`` / ``no_sigmoid`` / ``simplified`` comparison."""
    st = sysm.prepare(pack, need_memory=True)
    llo = np.log(np.maximum(np.asarray(pack.lo, dtype=np.float64), 1.0))
    lhi = np.log(np.maximum(np.asarray(pack.hi, dtype=np.float64), 1.0))
    return {
        "n": len(st["a_log"]),
        "a_log": np.asarray(st["a_log"], dtype=np.float64),
        "blo": np.minimum(llo, lhi),
        "bhi": np.maximum(llo, lhi),
        "zmax": st["zmax"],
        "cand": st["cand"],
        "disagree": st["disagree"],
        "hits": {"z": st["hits"]},
        "weights": {k: predict_gate(g, st["Xg"], st["cand"])[1] for k, g in gates.items()},
    }


def prepare_eval_pack(
    sysm: AdaCEv9,
    pack: FeaturePack,
    suite: GateAblationSuite,
    need_unclamped: bool = True,
) -> Dict[str, object]:
    """Precompute experts, Schema-RAG hits, and batched gate weights for an evaluation pack."""
    Z = sysm.scaler.transform(pack.X)
    Xe = expert_matrix(Z, pack.anchor_log)
    a_log = np.asarray(pack.anchor_log, dtype=np.float64)
    llo = np.log(np.maximum(np.asarray(pack.lo, dtype=np.float64), 1.0))
    lhi = np.log(np.maximum(np.asarray(pack.hi, dtype=np.float64), 1.0))
    blo = np.minimum(llo, lhi)
    bhi = np.maximum(llo, lhi)

    l_res = sysm.tree.predict(Xe)
    cap = getattr(sysm, "max_dev", None)
    if cap is not None:
        l_res = np.clip(l_res, -cap, cap)
    l_log = a_log + l_res

    t2_raw = (sysm.direct_tree.predict(Xe) if getattr(sysm, "direct_tree", None) is not None
              else l_log.copy())
    n_raw = (sysm.neural.predict(Xe) if sysm.neural is not None else t2_raw.copy())
    t2_log = np.clip(t2_raw, blo, bhi) if getattr(sysm, "direct_tree", None) is not None else l_log.copy()
    n_log = np.clip(n_raw, blo, bhi) if sysm.neural is not None else t2_log.copy()

    hits_z = sysm._memory_hits(Z, pack, exclude_self=False)
    hits_raw = sysm._memory_hits(pack.X, pack, exclude_self=False, rag=suite.rag_raw)
    n = len(a_log)
    hits_norag = {
        "mem_resid": np.zeros(n, dtype=np.float64),
        "d_knn": np.zeros(n, dtype=np.float64),
        "sigma": np.zeros(n, dtype=np.float64),
        "coverage": np.ones(n, dtype=bool),
        "template_hit": np.zeros(n, dtype=bool),
        "degraded": np.zeros(n, dtype=bool),
    }

    cand = np.column_stack([a_log, l_log, t2_log, n_log])
    Xg = AdaCEv9.gate_features(
        Z, a_log, l_log, t2_log, n_log,
        hits_z["mem_resid"], hits_z["d_knn"], hits_z["sigma"],
        hits_z["coverage"], hits_z["template_hit"], hits_z["degraded"],
    )
    Xg_nm = Xg.copy()
    Xg_nm[:, 48:54] = 0.0
    Xg_raw = AdaCEv9.gate_features(
        Z, a_log, l_log, t2_log, n_log,
        hits_raw["mem_resid"], hits_raw["d_knn"], hits_raw["sigma"],
        hits_raw["coverage"], hits_raw["template_hit"], hits_raw["degraded"],
    )

    weights = {
        "full": predict_gate(suite.gates["full"], Xg, cand)[1],
        "with_sigmoid": predict_gate(suite.gates["with_sigmoid"], Xg, cand)[1],
        "softmax_gate": predict_gate(suite.gates["softmax_gate"], Xg, cand)[1],
        "no_memory": predict_gate(suite.gates["no_memory"], Xg_nm, cand)[1],
        "memory_zscore_off": predict_gate(suite.gates["memory_zscore_off"], Xg_raw, cand)[1],
    }

    out: Dict[str, object] = {
        "n": n,
        "a_log": a_log,
        "blo": blo,
        "bhi": bhi,
        "zmax": np.max(np.abs(Z), axis=1),
        "cand": cand,
        "disagree": AdaCEv9.expert_disagree(l_log, t2_log, n_log),
        "hits": {"z": hits_z, "raw": hits_raw, "norag": hits_norag},
        "weights": weights,
    }
    if need_unclamped:
        cand_unc = np.column_stack([a_log, l_log, t2_raw, n_raw])
        Xg_unc = AdaCEv9.gate_features(
            Z, a_log, l_log, t2_raw, n_raw,
            hits_z["mem_resid"], hits_z["d_knn"], hits_z["sigma"],
            hits_z["coverage"], hits_z["template_hit"], hits_z["degraded"],
        )
        out["cand_unclamped"] = cand_unc
        out["disagree_unclamped"] = AdaCEv9.expert_disagree(l_log, t2_raw, n_raw)
        out["weights"]["full_unclamped"] = predict_gate(suite.gates["full"], Xg_unc, cand_unc)[1]
    return out


def _q1_fast_value(
    pol: str,
    fw: Optional[np.ndarray],
    coef: Optional[np.ndarray],
    a_val: float,
    l_val: float,
    t2_val: float,
    n_val: float,
) -> float:
    if pol == "convex" and fw is not None and len(fw) == 3:
        return float(fw[0]) * l_val + float(fw[1]) * t2_val + float(fw[2]) * n_val
    if pol == "linear" and coef is not None:
        dl = min(max(l_val - a_val, -12.0), 12.0)
        dt2 = min(max(t2_val - a_val, -12.0), 12.0)
        dn = min(max(n_val - a_val, -12.0), 12.0)
        if len(coef) >= 4:
            return a_val + float(coef[0] + coef[1] * dl + coef[2] * dt2 + coef[3] * dn)
        return a_val + float(coef[0] + coef[1] * dl + coef[2] * dn)
    return l_val


def run_sequence_variant(
    spec: VariantSpec,
    ep: Dict[str, object],
    sysm: AdaCEv9,
    cfg,
    sch_raw: MetaScheduler,
    *,
    truth: Optional[np.ndarray] = None,
    feedback: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Evaluate one VariantSpec over a precomputed pack, matching ``predict_pack`` order."""
    n = int(ep["n"])
    a_log = ep["a_log"]
    blo = ep["blo"]
    bhi = ep["bhi"]
    cand = ep["cand"] if (spec.use_band_clamp or "cand_unclamped" not in ep) else ep["cand_unclamped"]
    dis_arr = (
        ep["disagree"]
        if (spec.use_band_clamp or "disagree_unclamped" not in ep)
        else ep["disagree_unclamped"]
    )
    zmax = ep["zmax"]
    hits = ep["hits"][spec.rag_key]
    sch = sch_raw if spec.rag_key == "raw" else sysm.scheduler
    if spec.with_q3q4 and not getattr(sch.cfg, "enable_ood_override", False):
        sch = copy.copy(sch)
        sch.cfg = copy.copy(sch.cfg)
        sch.cfg.enable_ood_override = True

    pol = cfg.scheduler.q1_policy
    fw = getattr(sch, "fast_weights", None)
    coef = getattr(sch, "fast_coef", None)
    can_fast = (pol != "linear") or (coef is not None)

    mon = DriftMonitor(cfg.scheduler) if (feedback and truth is not None) else None
    y_log = np.zeros(n, dtype=np.float64)
    quad_counts = [0, 0, 0, 0, 0]
    q2_zero_hits = 0

    if spec.mode != "gated":
        mem_resid = hits["mem_resid"]
        for i in range(n):
            a_i = float(a_log[i])
            if spec.mode == "anchor_only":
                yv = a_i
            elif spec.mode == "l_only":
                yv = float(cand[i, 1])
            elif spec.mode == "t2_only":
                yv = float(cand[i, 2])
            elif spec.mode == "n_only":
                yv = float(cand[i, 3])
            elif spec.mode == "experts_equal":
                yv = float((cand[i, 1] + cand[i, 2] + cand[i, 3]) / 3.0)
            elif spec.mode == "memory_only":
                yv = a_i + float(mem_resid[i])
            else:
                raise ValueError(f"Unknown mode {spec.mode}")
            if spec.use_band_clamp:
                if yv < blo[i]:
                    yv = float(blo[i])
                elif yv > bhi[i]:
                    yv = float(bhi[i])
            y_log[i] = yv
        return np.exp(y_log), {"quad_counts": quad_counts, "q2_zero_hits": 0, "n": n}

    w_key = "full_unclamped" if (not spec.use_band_clamp and spec.gate_key == "full") else spec.gate_key
    w_arr = ep["weights"][w_key]
    mem_resid = hits["mem_resid"]
    d_knn = hits["d_knn"]
    sigma = hits["sigma"]
    coverage = hits["coverage"]
    template_hit = hits["template_hit"]

    for i in range(n):
        a_i = float(a_log[i])
        if not spec.use_scheduler:
            yv = float(np.dot(w_arr[i], cand[i]))
            if spec.use_veto and mon is not None:
                yv = a_i + sch.evidence_veto(yv - a_i, mon)
            quad = 2
            q2_zero_hits += int((w_arr[i] == 0.0).any())
        else:
            ood_s, dis_s, _ = sch.signals(
                zmax=float(zmax[i]), d_knn=float(d_knn[i]),
                coverage=bool(coverage[i]), disagree=float(dis_arr[i]),
                sigma=float(sigma[i]),
            )
            if not ood_s and not dis_s and can_fast:
                raw_y = _q1_fast_value(
                    pol, fw, coef, a_i,
                    float(cand[i, 1]), float(cand[i, 2]), float(cand[i, 3]),
                )
                corr = raw_y - a_i
                yv = a_i + (sch.evidence_veto(corr, mon) if spec.use_veto else corr)
                quad = 1
            elif spec.no_q3q4:
                yv = float(np.dot(w_arr[i], cand[i]))
                if spec.use_veto:
                    yv = a_i + sch.evidence_veto(yv - a_i, mon)
                quad = 2
                q2_zero_hits += int((w_arr[i] == 0.0).any())
            else:
                dec = sch.decide(
                    zmax=float(zmax[i]), d_knn=float(d_knn[i]),
                    coverage=bool(coverage[i]), template_hit=bool(template_hit[i]),
                    disagree=float(dis_arr[i]), sigma=float(sigma[i]),
                    gate_w=w_arr[i], mem_resid=float(mem_resid[i]), monitor=mon,
                )
                quad = int(dec.quadrant)
                if spec.hard_abstain and dec.ood:
                    dec = copy.copy(dec)
                    dec.override_log = None
                    dec.weights = ANCHOR_ONLY
                    dec.cap_log = 0.0
                    quad = 3
                if dec.override_log is not None:
                    yv = a_i + float(dec.override_log)
                else:
                    yv = float(np.dot(dec.weights, cand[i]))
                if dec.cap_log is not None:
                    dev = yv - a_i
                    if dev > dec.cap_log:
                        dev = float(dec.cap_log)
                    elif dev < -dec.cap_log:
                        dev = float(-dec.cap_log)
                    yv = a_i + dev
                if spec.use_veto:
                    yv = a_i + sch.evidence_veto(yv - a_i, mon)
                if quad == 2:
                    q2_zero_hits += int((dec.weights == 0.0).any())

        if spec.use_band_clamp:
            if yv < blo[i]:
                yv = float(blo[i])
            elif yv > bhi[i]:
                yv = float(bhi[i])
        y_log[i] = yv
        quad_counts[quad] += 1
        if mon is not None:
            mon.update(math.log(float(truth[i])) - a_i)

    return np.exp(y_log), {"quad_counts": quad_counts, "q2_zero_hits": int(q2_zero_hits), "n": n}

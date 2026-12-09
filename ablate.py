"""Component ablation for simplified AdaCE-v9 (HedgeCE).

Each variant re-uses the trained anchor, experts and memory and only changes the
component under test, so the deltas are attributable:

``full``              the simplified default (plain MLP 1.5-entmax + Q1/Q2 + veto)
``with_sigmoid``      adds element-wise sigmoid input modulation back
``with_q3q4``         adds legacy Q3/Q4 OOD abstention/override back
``softmax_gate``      dense softmax (alpha=1.0) instead of sparse 1.5-entmax
``no_memory``         Schema-RAG meta features zeroed out in gate inputs
``no_rag_all``        Schema-RAG disabled in both gate inputs and router signals
``memory_zscore_off`` memory retrieval on raw features across both gate and router
``no_scheduler``      gate weights applied everywhere (no Q1 fast path)
``experts_equal``     equal mix of L / T2 / N, no gate
``l_only`` / ``t2_only`` / ``n_only`` / ``anchor_only`` / ``memory_only``

    python -m universal.adace.adacev9.ablate --dataset stats
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import zlib
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, GateConfig, MemoryConfig, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import cluster_bootstrap_delta, holm, seed_of, summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.memory.schema_rag import SchemaRAG
from universal.adace.adacev9.model.experts import expert_matrix
from universal.adace.adacev9.model.gate import predict_gate, train_gate
from universal.adace.adacev9.model.scheduler import MetaScheduler
from universal.adace.adacev9.model.system import AdaCEv9


def run(dataset: str, epochs: Optional[int] = None, results_root: str = RESULTS_ROOT,
        verbose: bool = True, pool_limit: int = 50_000, n_boot: int = 2000) -> dict:
    run_dir = os.path.join(results_root, dataset)
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = V9Config.load(cfg_path) if os.path.exists(cfg_path) else V9Config(dataset=dataset)
    eff_epochs = int(epochs if epochs is not None else cfg.gate.epochs)
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))

    pool = load_workload(dataset, "finetune")
    test = load_workload(dataset, "test")
    pool, _ = dedup_against(pool, test.specs)
    if pool_limit and len(pool) > pool_limit:
        idx = np.linspace(0, len(pool) - 1, pool_limit).astype(np.int64)
        pool = pool.subset(idx)
    truth_test = np.maximum(test.truth, 1.0)

    if verbose:
        print("[ablate] featurising pool/test", flush=True)
    pack_pool = featurize(pool.specs, cat, sysm.anchor)
    pack_test = featurize(test.specs, cat, sysm.anchor)
    Z_pool = sysm.scaler.transform(pack_pool.X)
    Z_test = sysm.scaler.transform(pack_test.X)

    Xe_pool = expert_matrix(Z_pool, pack_pool.anchor_log)
    Xe_test = expert_matrix(Z_test, pack_test.anchor_log)
    y_pool = np.log(np.maximum(pool.truth, 1.0))
    resid_pool = y_pool - pack_pool.anchor_log

    l_pool = sysm.tree.predict(Xe_pool)
    t2_pool = (sysm.direct_tree.predict(Xe_pool) - pack_pool.anchor_log
               if sysm.direct_tree is not None else l_pool)
    n_pool = (sysm.neural.predict(Xe_pool) - pack_pool.anchor_log
              if sysm.neural is not None else t2_pool)

    llo_t = np.log(np.maximum(pack_test.lo, 1.0))
    lhi_t = np.log(np.maximum(pack_test.hi, 1.0))
    blo_t, bhi_t = np.minimum(llo_t, lhi_t), np.maximum(llo_t, lhi_t)
    l_test_log = pack_test.anchor_log + np.clip(
        sysm.tree.predict(Xe_test), -getattr(sysm, "max_dev", 1e9), getattr(sysm, "max_dev", 1e9))
    t2_test_log = (np.clip(sysm.direct_tree.predict(Xe_test), blo_t, bhi_t)
                   if sysm.direct_tree is not None else l_test_log)
    n_test_log = (np.clip(sysm.neural.predict(Xe_test), blo_t, bhi_t)
                  if sysm.neural is not None else t2_test_log)

    oof = getattr(sysm, "oof", None)
    if oof is None or len(oof["l"]) != len(pool) or "t2" not in oof:
        raise RuntimeError(f"OOF artifact missing or pool length mismatch ({len(oof['l']) if oof else None} vs {len(pool)}) - rerun train.py")
    l_pool_gate = np.asarray(oof["l"], dtype=np.float64)
    t2_pool_gate = np.asarray(oof["t2"], dtype=np.float64)
    n_pool_gate = np.asarray(oof["n"], dtype=np.float64)
    groups = oof.get("groups")
    if groups is None:
        groups = np.array([zlib.crc32(t.encode()) & 0x7FFFFFFF for t in pack_pool.template_keys])
    gate_src = "oof"
    print(f"[ablate] gate candidates: {gate_src}", flush=True)

    loto_mask = np.ones(len(pool), dtype=bool)
    hits_pool = sysm._memory_hits(Z_pool, pack_pool, exclude_self=True, exclude_template_mask=loto_mask)
    hits_test = sysm._memory_hits(Z_test, pack_test, exclude_self=False)

    base_cand_pool = np.column_stack([
        pack_pool.anchor_log,
        pack_pool.anchor_log + l_pool_gate,
        pack_pool.anchor_log + t2_pool_gate,
        pack_pool.anchor_log + n_pool_gate,
    ])
    base_cand_test = np.column_stack([
        pack_test.anchor_log, l_test_log, t2_test_log, n_test_log,
    ])
    Xg_pool = AdaCEv9.gate_features(
        Z_pool, pack_pool.anchor_log,
        pack_pool.anchor_log + l_pool_gate,
        pack_pool.anchor_log + t2_pool_gate,
        pack_pool.anchor_log + n_pool_gate,
        hits_pool["mem_resid"], hits_pool["d_knn"], hits_pool["sigma"],
        hits_pool["coverage"], hits_pool["template_hit"], hits_pool["degraded"],
    )
    Xg_test = AdaCEv9.gate_features(
        Z_test, pack_test.anchor_log,
        l_test_log, t2_test_log, n_test_log,
        hits_test["mem_resid"], hits_test["d_knn"], hits_test["sigma"],
        hits_test["coverage"], hits_test["template_hit"], hits_test["degraded"],
    )
    dis_pool = AdaCEv9.expert_disagree(
        pack_pool.anchor_log + l_pool_gate,
        pack_pool.anchor_log + t2_pool_gate,
        pack_pool.anchor_log + n_pool_gate,
    )
    dis_test = AdaCEv9.expert_disagree(l_test_log, t2_test_log, n_test_log)
    tail_w = 1.0 + np.abs(resid_pool) if getattr(cfg.gate, "tail_weight", False) else None

    results: Dict[str, dict] = {}
    preds: Dict[str, np.ndarray] = {}

    def _q1_vec(sch: MetaScheduler) -> np.ndarray:
        pol = cfg.scheduler.q1_policy
        fw = getattr(sch, "fast_weights", None)
        if pol == "convex" and fw is not None and len(fw) == 3:
            return np.array([0.0, float(fw[0]), float(fw[1]), float(fw[2])], dtype=np.float64)
        return sysm._q1_weight_vector()

    def variant_gate(
        name: str, cand_pool, cand_test, Xg_pool_, Xg_test_,
        modulate: Optional[bool] = None, scheduler: str = "normal", use_fast: bool = True,
        alpha_override: Optional[float] = None,
        hits_test_override: Optional[dict] = None,
        scheduler_override: Optional[MetaScheduler] = None,
        disable_fast_path: bool = False,
    ):
        eff_mod = cfg.gate.modulate if modulate is None else bool(modulate)
        gcfg = GateConfig(
            hidden=cfg.gate.hidden,
            alpha=float(alpha_override) if alpha_override is not None else cfg.gate.alpha,
            temperature=cfg.gate.temperature, dropout=cfg.gate.dropout,
            lr=cfg.gate.lr, weight_decay=cfg.gate.weight_decay, epochs=eff_epochs,
            patience=cfg.gate.patience, batch_size=cfg.gate.batch_size,
            huber_delta=cfg.gate.huber_delta, entropy_reg=cfg.gate.entropy_reg,
            anchor_prior=cfg.gate.anchor_prior, seed=cfg.gate.seed,
            tail_weight=cfg.gate.tail_weight, modulate=eff_mod,
        )
        res = train_gate(Xg_pool_, cand_pool, y_pool, gcfg, sample_weight=tail_w, groups=groups)
        model = res.model
        _, w = predict_gate(model, Xg_test_, cand_test)
        hits_t = hits_test_override if hits_test_override is not None else hits_test
        sch = scheduler_override if scheduler_override is not None else sysm.scheduler
        if scheduler == "none":
            y_log = (w * cand_test).sum(axis=1)
        else:
            q1_w = _q1_vec(sch)
            y_log = np.zeros(len(w))
            for i in range(len(w)):
                dec = sch.decide(
                    zmax=float(np.max(np.abs(Z_test[i]))), d_knn=float(hits_t["d_knn"][i]),
                    coverage=bool(hits_t["coverage"][i]),
                    template_hit=bool(hits_t["template_hit"][i]),
                    disagree=float(dis_test[i]), sigma=float(hits_t["sigma"][i]),
                    gate_w=w[i], mem_resid=float(hits_t["mem_resid"][i]), monitor=None,
                    use_fast_weights=(use_fast and not disable_fast_path))
                if dec.override_log is not None:
                    y_log[i] = pack_test.anchor_log[i] + dec.override_log
                elif use_fast and not disable_fast_path and dec.quadrant == 1:
                    y_log[i] = float(np.dot(q1_w, cand_test[i]))
                else:
                    y_log[i] = float(np.dot(dec.weights, cand_test[i]))
                if dec.cap_log is not None:
                    dev = float(np.clip(y_log[i] - pack_test.anchor_log[i], -dec.cap_log, dec.cap_log))
                    y_log[i] = pack_test.anchor_log[i] + dev
        y_log = AdaCEv9._clamp(y_log, pack_test.lo, pack_test.hi)
        y_log = pack_test.anchor_log + np.array([
            sch.evidence_veto(float(y_log[i] - pack_test.anchor_log[i]), None)
            for i in range(len(y_log))])
        pred_y = np.exp(y_log)
        preds[name] = pred_y
        results[name] = summarize(pred_y, truth_test)
        if verbose:
            print(f"  {name:22s} median {results[name]['q_median']:7.2f} "
                  f"cvar {results[name]['cvar_log']:6.3f} "
                  f"acc50 {results[name]['acc50']:.3f}", flush=True)

    variant_gate("full", base_cand_pool, base_cand_test, Xg_pool, Xg_test)
    variant_gate("with_sigmoid", base_cand_pool, base_cand_test, Xg_pool, Xg_test, modulate=True)
    sch_q34 = copy.copy(sysm.scheduler)
    sch_q34.cfg = copy.copy(cfg.scheduler)
    sch_q34.cfg.enable_ood_override = True
    variant_gate("with_q3q4", base_cand_pool, base_cand_test, Xg_pool, Xg_test,
                 modulate=False, scheduler_override=sch_q34)
    variant_gate("softmax_gate", base_cand_pool, base_cand_test, Xg_pool, Xg_test, alpha_override=1.0)
    variant_gate("no_scheduler", base_cand_pool, base_cand_test, Xg_pool, Xg_test, scheduler="none")

    # no memory meta features (indices 48..54 in gate_features)
    Xg_pool_nm = Xg_pool.copy()
    Xg_test_nm = Xg_test.copy()
    Xg_pool_nm[:, 48:54] = 0.0
    Xg_test_nm[:, 48:54] = 0.0
    variant_gate("no_memory", base_cand_pool, base_cand_test, Xg_pool_nm, Xg_test_nm)

    # Schema-RAG disabled in both gate inputs and 4-Q scheduler (only zmax + disagree remain)
    n_test = len(truth_test)
    hits_test_norag = {
        "mem_resid": np.zeros(n_test, dtype=np.float64),
        "d_knn": np.zeros(n_test, dtype=np.float64),
        "sigma": np.zeros(n_test, dtype=np.float64),
        "coverage": np.ones(n_test, dtype=bool),
        "template_hit": np.zeros(n_test, dtype=bool),
        "degraded": np.zeros(n_test, dtype=bool),
    }
    variant_gate("no_rag_all", base_cand_pool, base_cand_test, Xg_pool_nm, Xg_test_nm,
                 hits_test_override=hits_test_norag)

    # memory without standardisation across both gate and scheduler (re-introduces v8 scale bug)
    rag_raw = SchemaRAG(MemoryConfig(zscore=False)).fit(
        pack_pool.X, pack_pool.struct_keys, pack_pool.template_keys, resid_pool,
        struct_coarse=pack_pool.struct_coarse)
    hits_pool_raw = sysm._memory_hits(
        pack_pool.X, pack_pool, exclude_self=True, exclude_template_mask=loto_mask, rag=rag_raw)
    hits_test_raw = sysm._memory_hits(pack_test.X, pack_test, exclude_self=False, rag=rag_raw)
    sch_raw = MetaScheduler(cfg.scheduler)
    sch_raw.calibrate(hits_pool_raw["d_knn"], dis_pool, hits_pool_raw["sigma"])
    sch_raw.fast_weights = (sysm.scheduler.fast_weights.copy()
                            if sysm.scheduler.fast_weights is not None else None)
    sch_raw.fast_coef = (sysm.scheduler.fast_coef.copy()
                         if sysm.scheduler.fast_coef is not None else None)
    Xg_pool_raw = AdaCEv9.gate_features(
        Z_pool, pack_pool.anchor_log,
        pack_pool.anchor_log + l_pool_gate,
        pack_pool.anchor_log + t2_pool_gate,
        pack_pool.anchor_log + n_pool_gate,
        hits_pool_raw["mem_resid"], hits_pool_raw["d_knn"], hits_pool_raw["sigma"],
        hits_pool_raw["coverage"], hits_pool_raw["template_hit"], hits_pool_raw["degraded"],
    )
    Xg_test_raw = AdaCEv9.gate_features(
        Z_test, pack_test.anchor_log, l_test_log, t2_test_log, n_test_log,
        hits_test_raw["mem_resid"], hits_test_raw["d_knn"], hits_test_raw["sigma"],
        hits_test_raw["coverage"], hits_test_raw["template_hit"], hits_test_raw["degraded"],
    )
    variant_gate("memory_zscore_off", base_cand_pool, base_cand_test, Xg_pool_raw, Xg_test_raw,
                 hits_test_override=hits_test_raw, scheduler_override=sch_raw)

    def _post(y_log):
        y = AdaCEv9._clamp(np.asarray(y_log, dtype=np.float64), pack_test.lo, pack_test.hi)
        return np.exp(pack_test.anchor_log + np.array([
            sysm.scheduler.evidence_veto(float(y[i] - pack_test.anchor_log[i]), None)
            for i in range(len(y))]))

    for k, y_arr in (
        ("anchor_only", _post(pack_test.anchor_log)),
        ("experts_equal", _post(np.column_stack([l_test_log, t2_test_log, n_test_log]).mean(axis=1))),
        ("l_only", _post(l_test_log)),
        ("t2_only", _post(t2_test_log)),
        ("n_only", _post(n_test_log)),
        ("memory_only", _post(pack_test.anchor_log + hits_test["mem_resid"])),
    ):
        preds[k] = y_arr
        results[k] = summarize(y_arr, truth_test)

    eval_path = os.path.join(run_dir, "evaluate_report.json")
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as fh:
            eval_cvar = float(json.load(fh)["AdaCE-v9"]["cvar_log"])
        if abs(float(results["full"]["cvar_log"]) - eval_cvar) >= 1e-5:
            raise RuntimeError(
                f"{dataset}: ablation full CVaR {results['full']['cvar_log']:.6f} != evaluate {eval_cvar:.6f}"
            )

    groups_test = np.array([zlib.crc32(s.template_key().encode()) & 0x7FFFFFFF for s in test.specs])
    full_y = preds["full"]
    sig_vs_full: Dict[str, dict] = {}
    non_full = [k for k in results if k != "full"]
    for name in non_full:
        rec = cluster_bootstrap_delta(
            preds[name], full_y, truth_test, groups_test, n_boot=n_boot,
            seed=seed_of(dataset, "ablate-vs-full", name), stat="cvar_log",
        )
        rec["median"] = cluster_bootstrap_delta(
            preds[name], full_y, truth_test, groups_test, n_boot=n_boot,
            seed=seed_of(dataset, "ablate-vs-full-med", name), stat="median",
        )
        rec["log_mae"] = cluster_bootstrap_delta(
            preds[name], full_y, truth_test, groups_test, n_boot=n_boot,
            seed=seed_of(dataset, "ablate-vs-full-lmae", name), stat="log_mae",
        )
        rec["q95"] = cluster_bootstrap_delta(
            preds[name], full_y, truth_test, groups_test, n_boot=n_boot,
            seed=seed_of(dataset, "ablate-vs-full-q95", name), stat="q95",
        )
        rec["q99"] = cluster_bootstrap_delta(
            preds[name], full_y, truth_test, groups_test, n_boot=n_boot,
            seed=seed_of(dataset, "ablate-vs-full-q99", name), stat="q99",
        )
        sig_vs_full[name] = rec
    adj_cvar = holm([sig_vs_full[k]["p_boot"] for k in non_full])
    adj_med = holm([sig_vs_full[k]["median"]["p_boot"] for k in non_full])
    adj_lmae = holm([sig_vs_full[k]["log_mae"]["p_boot"] for k in non_full])
    adj_q95 = holm([sig_vs_full[k]["q95"]["p_boot"] for k in non_full])
    adj_q99 = holm([sig_vs_full[k]["q99"]["p_boot"] for k in non_full])
    for k, hc, hm, hl, h95, h99 in zip(non_full, adj_cvar, adj_med, adj_lmae, adj_q95, adj_q99):
        sig_vs_full[k]["p_holm_cvar"] = float(hc)
        sig_vs_full[k]["p_holm_median"] = float(hm)
        sig_vs_full[k]["p_holm_log_mae"] = float(hl)
        sig_vs_full[k]["p_holm_q95"] = float(h95)
        sig_vs_full[k]["p_holm_q99"] = float(h99)

    out = {
        "dataset": dataset,
        "epochs": eff_epochs,
        "n_boot": int(n_boot),
        "variants": results,
        "significance_vs_full": sig_vs_full,
    }
    with open(os.path.join(run_dir, "ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--results", default=RESULTS_ROOT)
    args = ap.parse_args()
    run(args.dataset, epochs=args.epochs, results_root=args.results, n_boot=args.n_boot)


if __name__ == "__main__":
    main()

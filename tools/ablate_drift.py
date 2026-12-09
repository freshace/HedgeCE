"""End-to-end 24-tier SQL drift component ablation (47,200 WDB statements).

Evaluates 17 architectural/component variants on the frozen ``stats``
(standalone endogenous spine) or ``stats_planner`` (PostgreSQL spine) model
across both ``no-FB`` and ``+FB`` (online DriftMonitor) deployment modes.

Usage::

    python -m universal.adace.adacev9.tools.ablate_drift --run stats
    python -m universal.adace.adacev9.tools.ablate_drift --run stats_planner
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9 import drift_sql
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.data.workloads import dedup_against, load_workload
from universal.adace.adacev9.evaluate_metrics import summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql
from universal.adace.adacev9.tools._ablate_shared import (
    VariantSpec,
    fit_gate_ablation_suite,
    prepare_eval_pack,
    run_sequence_variant,
)

DRIFT_VARIANTS: "OrderedDict[str, VariantSpec]" = OrderedDict([
    ("full", VariantSpec("gated", "full", "z", True, False, True, True)),
    ("with_sigmoid", VariantSpec("gated", "with_sigmoid", "z", True, False, True, True)),
    ("with_q3q4", VariantSpec("gated", "full", "z", True, False, True, True, with_q3q4=True)),
    ("with_q3_abstain", VariantSpec("gated", "full", "z", True, True, True, True, with_q3q4=True)),
    ("softmax_gate", VariantSpec("gated", "softmax_gate", "z", True, False, True, True)),
    ("no_memory", VariantSpec("gated", "no_memory", "z", True, False, True, True)),
    ("no_rag_all", VariantSpec("gated", "no_memory", "norag", True, False, True, True)),
    ("memory_zscore_off", VariantSpec("gated", "memory_zscore_off", "raw", True, False, True, True)),
    ("no_scheduler", VariantSpec("gated", "full", "z", False, False, False, True)),
    ("no_q1_keep_veto", VariantSpec("gated", "full", "z", False, False, True, True)),
    ("no_veto", VariantSpec("gated", "full", "z", True, False, False, True)),
    ("no_band_clamp", VariantSpec("gated", "full", "z", True, False, True, False)),
    ("experts_equal", VariantSpec("experts_equal")),
    ("l_only", VariantSpec("l_only")),
    ("t2_only", VariantSpec("t2_only")),
    ("n_only", VariantSpec("n_only")),
    ("anchor_only", VariantSpec("anchor_only")),
    ("memory_only", VariantSpec("memory_only")),
])

FAMILIES = (
    ("value", lambda t: t.startswith("value__")),
    ("table", lambda t: t.startswith("table__")),
    ("column", lambda t: t.startswith("column__")),
    ("label", lambda t: t.startswith("label__")),
    ("overall", lambda t: True),
)


def _load_tier_pack(tier: str, sysm: AdaCEv9, cat: Catalog, use_planner: bool, suite) -> dict:
    rows = drift_sql.load_tier_rows(tier)
    stmts = drift_sql.load_tier_sql(tier)
    specs, truth, base_log = [], [], []
    for r in rows:
        i = int(r["i"])
        if not (0 <= i < len(stmts)):
            continue
        spec = parse_sql(stmts[i])
        if not spec.tables or r.get("truth") is None or r.get("base_log") is None:
            continue
        specs.append(spec)
        truth.append(float(r["truth"]))
        base_log.append(float(r["base_log"]))

    truth_arr = np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
    base_log_arr = np.maximum(np.asarray(base_log, dtype=np.float64), 0.0)
    ov = base_log_arr if use_planner else None
    pack = featurize(specs, cat, sysm.anchor, anchor_log_override=ov)
    ep = prepare_eval_pack(sysm, pack, suite, need_unclamped=True)
    return {
        "tier": tier,
        "n": int(len(truth_arr)),
        "truth": truth_arr,
        "base": np.exp(base_log_arr),
        "anchor": np.exp(np.asarray(pack.anchor_log, dtype=np.float64)),
        "ep": ep,
    }


def _aggregate_family(tier_recs: List[dict]) -> dict:
    n_t = max(len(tier_recs), 1)
    q1 = sum(r["quad_counts"][1] for r in tier_recs)
    q2 = sum(r["quad_counts"][2] for r in tier_recs)
    q3 = sum(r["quad_counts"][3] for r in tier_recs)
    q4 = sum(r["quad_counts"][4] for r in tier_recs)
    ntot = max(q1 + q2 + q3 + q4, 1)
    q2_z = sum(r["q2_zero_hits"] for r in tier_recs)
    return {
        "n_tiers": int(len(tier_recs)),
        "n_queries": int(sum(r["n"] for r in tier_recs)),
        "mean_cvar": float(np.mean([r["stats"]["cvar_log"] for r in tier_recs])),
        "mean_log_mae": float(np.mean([r["stats"]["log_mae"] for r in tier_recs])),
        "mean_gmean": float(np.mean([r["stats"].get("q_gmean", float(np.exp(r["stats"]["log_mae"]))) for r in tier_recs])),
        "mean_p50": float(np.mean([r["stats"]["q_p50"] for r in tier_recs])),
        "mean_p75": float(np.mean([r["stats"]["q_p75"] for r in tier_recs])),
        "mean_p90": float(np.mean([r["stats"]["q_p90"] for r in tier_recs])),
        "mean_p95": float(np.mean([r["stats"]["q_p95"] for r in tier_recs])),
        "mean_p99": float(np.mean([r["stats"]["q_p99"] for r in tier_recs])),
        "mean_acc50": float(np.mean([r["stats"]["acc50"] for r in tier_recs])),
        "wins_vs_pg": int(sum(1 for r in tier_recs if r["delta_cvar_pg"] <= 1e-6)),
        "wins_vs_anchor": int(sum(1 for r in tier_recs if r["delta_cvar_anchor"] <= 1e-6)),
        "wins_log_mae_vs_pg": int(sum(1 for r in tier_recs if r.get("delta_log_mae_pg", 0.0) <= 1e-6)),
        "wins_q95_vs_pg": int(sum(1 for r in tier_recs if r.get("delta_q95_pg", 0.0) <= 1e-6)),
        "wins_q99_vs_pg": int(sum(1 for r in tier_recs if r.get("delta_q99_pg", 0.0) <= 1e-6)),
        "q_share": {
            "1": float(q1 / ntot),
            "2": float(q2 / ntot),
            "3": float(q3 / ntot),
            "4": float(q4 / ntot),
        },
        "q2_zero_rate": (float(q2_z / q2) if q2 > 0 else None),
    }


def _check_parity(run_dir: str, out_dir: str, run_name: str, feedback: bool, mean_cvar: float) -> float:
    tag = "" if run_name == "stats" else f"_{run_name}"
    fname = ("drift_sql_report_feedback" if feedback else "drift_sql_report") + tag + ".json"
    p = os.path.join(out_dir, fname)
    if not os.path.exists(p):
        return 0.0
    with open(p, "r", encoding="utf-8") as fh:
        rows = json.load(fh)["rows"]
    ref = float(np.mean([r["v9"]["cvar_log"] for r in rows]))
    diff = abs(mean_cvar - ref)
    if diff >= 1e-4:
        raise RuntimeError(
            f"{run_name} feedback={feedback}: drift ablation full={mean_cvar:.6f} != report={ref:.6f} (diff={diff:.6f})"
        )
    return diff


def run(run_name: str = "stats", results_root: str = RESULTS_ROOT, verbose: bool = True) -> dict:
    t0 = time.time()
    dataset = "stats"
    run_dir = os.path.join(results_root, run_name)
    out_dir = os.path.join(results_root, dataset)
    cfg = V9Config.load(os.path.join(run_dir, "config.json"))
    cat = Catalog.load(os.path.join(CATALOG_ROOT, dataset))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    use_planner = getattr(cfg, "anchor_source", "endogenous") == "planner"

    pool_raw = load_workload(dataset, "finetune")
    test = load_workload(dataset, "test")
    pool, _ = dedup_against(pool_raw, test.specs)
    if len(pool) > 50_000:
        idx = np.linspace(0, len(pool) - 1, 50_000).astype(np.int64)
        pool = pool.subset(idx)
    ov_pool = (np.log(np.maximum(np.asarray(pool.ref_est, dtype=np.float64), 1.0))
               if use_planner else None)
    pack_pool = featurize(pool.specs, cat, sysm.anchor, anchor_log_override=ov_pool)
    y_pool = np.log(np.maximum(pool.truth, 1.0))

    suite = fit_gate_ablation_suite(sysm, cfg, pack_pool, y_pool, verbose=verbose)

    if verbose:
        print(f"[ablate_drift] precomputing 24 WDB tiers for {run_name}...", flush=True)
    tiers_data: List[dict] = []
    tier_base_cvar: Dict[str, Tuple[float, float]] = {}
    for tier in drift_sql.TIERS:
        td = _load_tier_pack(tier, sysm, cat, use_planner, suite)
        tiers_data.append(td)
        base_sum = summarize(td["base"], td["truth"])
        anc_sum = summarize(td["anchor"], td["truth"])
        tier_base_cvar[tier] = (base_sum, anc_sum)

    modes_out: Dict[str, dict] = {}
    for fb_key, fb_flag in (("no_fb", False), ("with_fb", True)):
        var_summaries: Dict[str, dict] = {}
        tier_cvar_map: Dict[str, List[float]] = {}
        for vname, vspec in DRIFT_VARIANTS.items():
            # Fixed single-module baselines do not consume DriftMonitor, so skip duplicate re-run on with_fb
            if fb_flag and vspec.mode != "gated":
                var_summaries[vname] = modes_out["no_fb"]["variants"][vname]
                tier_cvar_map[vname] = tier_cvar_map_nofb[vname]
                continue

            recs: List[dict] = []
            for td in tiers_data:
                pred_y, meta = run_sequence_variant(
                    vspec, td["ep"], sysm, cfg, suite.sch_raw,
                    truth=td["truth"], feedback=fb_flag,
                )
                st = summarize(pred_y, td["truth"])
                pg_st, anc_st = tier_base_cvar[td["tier"]]
                recs.append({
                    "tier": td["tier"],
                    "n": td["n"],
                    "stats": st,
                    "delta_cvar_pg": float(st["cvar_log"] - pg_st["cvar_log"]),
                    "delta_cvar_anchor": float(st["cvar_log"] - anc_st["cvar_log"]),
                    "delta_log_mae_pg": float(st["log_mae"] - pg_st["log_mae"]),
                    "delta_q95_pg": float(st["q_p95"] - pg_st["q_p95"]),
                    "delta_q99_pg": float(st["q_p99"] - pg_st["q_p99"]),
                    "quad_counts": meta["quad_counts"],
                    "q2_zero_hits": meta["q2_zero_hits"],
                })

            fam_dict = {
                fkey: _aggregate_family([r for r in recs if pred_fn(r["tier"])])
                for fkey, pred_fn in FAMILIES
            }
            var_summaries[vname] = {
                "families": fam_dict,
                "tiers": [
                    {
                        "tier": r["tier"],
                        "cvar_log": float(r["stats"]["cvar_log"]),
                        "log_mae": float(r["stats"]["log_mae"]),
                        "q_gmean": float(r["stats"].get("q_gmean", float(np.exp(r["stats"]["log_mae"])))),
                        "q_p50": float(r["stats"]["q_p50"]),
                        "q_p95": float(r["stats"]["q_p95"]),
                        "q_p99": float(r["stats"]["q_p99"]),
                        "delta_pg": r["delta_cvar_pg"],
                        "delta_log_mae_pg": r["delta_log_mae_pg"],
                    }
                    for r in recs
                ],
            }
            tier_cvar_map[vname] = [float(r["stats"]["cvar_log"]) for r in recs]

        if not fb_flag:
            tier_cvar_map_nofb = tier_cvar_map

        full_cvar = float(var_summaries["full"]["families"]["overall"]["mean_cvar"])
        parity_diff = _check_parity(run_dir, out_dir, run_name, fb_flag, full_cvar)

        full_vec = np.asarray(tier_cvar_map["full"], dtype=np.float64)
        vs_full: Dict[str, dict] = {}
        for vname in DRIFT_VARIANTS:
            if vname == "full":
                continue
            v_vec = np.asarray(tier_cvar_map[vname], dtype=np.float64)
            diff_vec = v_vec - full_vec  # >0 means variant worse than full
            vs_full[vname] = {
                "delta_overall": float(np.mean(diff_vec)),
                "full_better_tiers": int(np.sum(diff_vec > 1e-6)),
                "full_worse_tiers": int(np.sum(diff_vec < -1e-6)),
                "by_family": {
                    fkey: float(
                        var_summaries[vname]["families"][fkey]["mean_cvar"]
                        - var_summaries["full"]["families"][fkey]["mean_cvar"]
                    )
                    for fkey, _ in FAMILIES
                },
            }
            if verbose:
                ov_f = var_summaries[vname]["families"]["overall"]
                print(
                    f"[{run_name}/{fb_key}] {vname:18s} "
                    f"CVaR={ov_f['mean_cvar']:.3f} ({vs_full[vname]['delta_overall']:+.3f}) "
                    f"P50={ov_f['mean_p50']:6.2f} PG_wins={ov_f['wins_vs_pg']}/24 "
                    f"full_wins={vs_full[vname]['full_better_tiers']}/{24 - vs_full[vname]['full_worse_tiers'] - vs_full[vname]['full_better_tiers']}/{vs_full[vname]['full_worse_tiers']}",
                    flush=True,
                )

        modes_out[fb_key] = {
            "parity_diff_vs_report": float(parity_diff),
            "variants": var_summaries,
            "vs_full": vs_full,
        }

    out_name = "drift_ablation_planner.json" if use_planner else "drift_ablation_standalone.json"
    out_path = os.path.join(out_dir, out_name)
    payload = {
        "run": run_name,
        "anchor_source": cfg.anchor_source,
        "seconds": round(time.time() - t0, 1),
        "modes": modes_out,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print(f"[ablate_drift] wrote {out_path} in {payload['seconds']}s", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stats", choices=["stats", "stats_planner"])
    ap.add_argument("--results", default=RESULTS_ROOT)
    args = ap.parse_args()
    run(run_name=args.run, results_root=args.results)


if __name__ == "__main__":
    main()

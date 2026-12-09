"""Evaluate online feedback fairness and shuffled/interleaved WDB drift streams.

Addresses M2:
  1. Protocol A (Per-tier sequential, W=256, min_obs=64, reset per tier):
     - Equal-3 (w/o FB) vs Equal-3 (w/ FB, same DriftMonitor + evidence_veto)
     - PG (raw) vs PG + BiasCorr (gated: |r_bar|>=0.25, c_W>=0.70, clip +/-3)
       vs PG + BiasCorr (always: n>=64, clip +/-3)
     - HedgeCE (w/o FB) vs HedgeCE (w/ FB)
     - HedgeCE@PG (w/o FB) vs HedgeCE@PG (w/ FB)
  2. Protocol B (Single persistent DriftMonitor across all 47,200 queries, NO reset):
     - global_shuffle: uniform permutation of all 47,200 queries (seed=42)
     - block_interleaved: 500-query blocks interleaved across random tiers (seed=42)

Usage::
    python -m universal.adace.adacev9.tools.eval_drift_fairness
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9 import drift_sql
from universal.adace.adacev9.catalog.store import Catalog
from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT, V9Config
from universal.adace.adacev9.evaluate_metrics import summarize
from universal.adace.adacev9.features.featurize import featurize
from universal.adace.adacev9.model.gate import predict_gate
from universal.adace.adacev9.model.scheduler import DriftMonitor
from universal.adace.adacev9.model.system import AdaCEv9
from universal.adace.adacev9.query.spec import parse_sql


def _precompute_model_on_tiers(run_name: str, cat: Catalog, raw_tiers: List[dict]) -> dict:
    run_dir = os.path.join(RESULTS_ROOT, run_name)
    cfg = V9Config.load(os.path.join(run_dir, "config.json"))
    sysm = AdaCEv9(cfg, cat).load(os.path.join(run_dir, "model"))
    use_planner = getattr(cfg, "anchor_source", "endogenous") == "planner"

    per_tier: List[dict] = []
    for td in raw_tiers:
        ov = td["base_log"] if use_planner else None
        pack = featurize(td["specs"], cat, sysm.anchor, anchor_log_override=ov)
        st = sysm.prepare(pack, need_memory=True)
        a_log = np.asarray(st["a_log"], dtype=np.float64)
        cand = st["cand"]
        hits = st["hits"]
        zmax = st["zmax"]
        dis_arr = st["disagree"]

        llo = np.log(np.maximum(np.asarray(pack.lo, dtype=np.float64), 1.0))
        lhi = np.log(np.maximum(np.asarray(pack.hi, dtype=np.float64), 1.0))
        blo = np.minimum(llo, lhi)
        bhi = np.maximum(llo, lhi)

        # Unvetoed raw log prediction matching sysm.predict() pre-veto
        raw_hedge_log = np.empty(len(a_log), dtype=np.float64)
        fast = sysm.fast_estimate(a_log, st["l_log"], st["t2_log"], st["n_log"], hits, zmax, disagree=dis_arr)
        done = np.isfinite(fast) if fast is not None else np.zeros(len(a_log), dtype=bool)
        if done.any():
            raw_hedge_log[done] = fast[done]
        rest = ~done
        if rest.any():
            _, w = predict_gate(sysm.gate, st["Xg"][rest], cand[rest])
            idx = np.flatnonzero(rest)
            for k, i in enumerate(idx):
                dec = sysm.scheduler.decide(
                    zmax=float(zmax[i]),
                    d_knn=float(hits["d_knn"][i]),
                    coverage=bool(hits["coverage"][i]),
                    template_hit=bool(hits["template_hit"][i]),
                    disagree=float(dis_arr[i]),
                    sigma=float(hits["sigma"][i]),
                    gate_w=w[k],
                    mem_resid=float(hits["mem_resid"][i]),
                    monitor=None,
                    use_fast_weights=True,
                )
                if dec.override_log is not None:
                    yv = a_log[i] + float(dec.override_log)
                else:
                    yv = float(np.dot(dec.weights, cand[i]))
                if dec.cap_log is not None:
                    dev = float(np.clip(yv - a_log[i], -dec.cap_log, dec.cap_log))
                    yv = a_log[i] + dev
                raw_hedge_log[i] = yv

        raw_eq3_log = np.mean(cand[:, 1:4], axis=1)
        per_tier.append({
            "tier": td["tier"],
            "family": td["family"],
            "truth": td["truth"],
            "y_log": np.log(td["truth"]),
            "a_log": a_log,
            "blo": blo,
            "bhi": bhi,
            "raw_hedge_log": raw_hedge_log,
            "raw_eq3_log": raw_eq3_log,
        })
    return {"sysm": sysm, "per_tier": per_tier}


def _apply_stream_veto(
    raw_log: np.ndarray,
    a_log: np.ndarray,
    y_log: np.ndarray,
    blo: np.ndarray,
    bhi: np.ndarray,
    sch,
    feedback: bool,
) -> np.ndarray:
    if not feedback:
        return np.exp(np.clip(raw_log, blo, bhi))
    mon = DriftMonitor(sch.cfg)
    out = np.empty(len(raw_log), dtype=np.float64)
    for i in range(len(raw_log)):
        ai = float(a_log[i])
        yv = ai + sch.evidence_veto(float(raw_log[i]) - ai, mon)
        if yv < blo[i]:
            yv = float(blo[i])
        elif yv > bhi[i]:
            yv = float(bhi[i])
        out[i] = math.exp(yv)
        mon.update(float(y_log[i]) - ai)
    return out


def _apply_pg_bias_corr(
    pg_log: np.ndarray,
    y_log: np.ndarray,
    cfg,
    gated: bool,
) -> np.ndarray:
    """Pure PostgreSQL sliding-window bias correction without HedgeCE's catalog clamp."""
    mon = DriftMonitor(cfg)
    out = np.empty(len(pg_log), dtype=np.float64)
    min_obs = max(int(cfg.drift_min_feedback), 1)
    for i in range(len(pg_log)):
        ai = float(pg_log[i])
        n = len(mon.window)
        corr = 0.0
        if n >= min_obs:
            if gated:
                level, mean, _ = mon.state()
                if level >= 1.0:
                    corr = float(np.clip(mean, -3.0, 3.0))
            else:
                mean = float(np.mean(np.fromiter(mon.window, dtype=np.float64, count=n)))
                corr = float(np.clip(mean, -3.0, 3.0))
        yv = max(ai + corr, 0.0)
        out[i] = math.exp(yv)
        mon.update(float(y_log[i]) - ai)
    return out


def _agg_tiers(tier_recs: List[dict], methods: List[str]) -> dict:
    fams = ("value", "table", "column", "label", "overall")
    out: dict = {}
    for fkey in fams:
        sub = tier_recs if fkey == "overall" else [r for r in tier_recs if r["family"] == fkey]
        out[fkey] = {}
        for m in methods:
            out[fkey][m] = {
                "mean_p50": float(np.mean([r["metrics"][m]["q_p50"] for r in sub])),
                "mean_gmean": float(np.mean([r["metrics"][m]["q_gmean"] for r in sub])),
                "mean_p90": float(np.mean([r["metrics"][m]["q_p90"] for r in sub])),
                "mean_p95": float(np.mean([r["metrics"][m]["q_p95"] for r in sub])),
                "mean_p99": float(np.mean([r["metrics"][m]["q_p99"] for r in sub])),
                "mean_cvar": float(np.mean([r["metrics"][m]["cvar_log"] for r in sub])),
            }
    return out


def _build_stream_order(lengths: List[int], mode: str, seed: int = 42, block_size: int = 500) -> np.ndarray:
    rng = np.random.RandomState(seed)
    offsets = np.cumsum([0] + lengths[:-1])
    total = sum(lengths)
    if mode == "global_shuffle":
        return rng.permutation(total)
    if mode == "block_interleaved":
        blocks: List[np.ndarray] = []
        for t_idx, ln in enumerate(lengths):
            off = int(offsets[t_idx])
            perm_local = off + rng.permutation(ln)
            for start in range(0, ln, block_size):
                blocks.append(perm_local[start:min(start + block_size, ln)])
        order_blk = rng.permutation(len(blocks))
        return np.concatenate([blocks[k] for k in order_blk])
    raise ValueError(f"Unknown stream mode {mode}")


def main() -> None:
    t0 = time.time()
    cat = Catalog.load(os.path.join(CATALOG_ROOT, "stats"))

    raw_tiers: List[dict] = []
    for tier in drift_sql.TIERS:
        rows = drift_sql.load_tier_rows(tier)
        stmts = drift_sql.load_tier_sql(tier)
        specs, truth, base_log = [], [], []
        for r in rows:
            idx = int(r["i"])
            if not (0 <= idx < len(stmts)):
                continue
            sp = parse_sql(stmts[idx])
            if not sp.tables or r.get("truth") is None or r.get("base_log") is None:
                continue
            specs.append(sp)
            truth.append(float(r["truth"]))
            base_log.append(float(r["base_log"]))
        raw_tiers.append({
            "tier": tier,
            "family": tier.split("__", 1)[0],
            "specs": specs,
            "truth": np.maximum(np.asarray(truth, dtype=np.float64), 1.0),
            "base_log": np.maximum(np.asarray(base_log, dtype=np.float64), 0.0),
        })

    sa = _precompute_model_on_tiers("stats", cat, raw_tiers)
    pg_m = _precompute_model_on_tiers("stats_planner", cat, raw_tiers)

    # Parity check on first tier against sysm.predict()
    t0_specs = raw_tiers[0]["specs"]
    t0_sa = sa["per_tier"][0]
    p_ref = sa["sysm"].predict_pack(featurize(t0_specs, cat, sa["sysm"].anchor))
    p_fast = _apply_stream_veto(
        t0_sa["raw_hedge_log"], t0_sa["a_log"], t0_sa["y_log"],
        t0_sa["blo"], t0_sa["bhi"], sa["sysm"].scheduler, feedback=False,
    )
    assert np.allclose(p_ref.y, p_fast, rtol=1e-9, atol=1e-9), "Precompute parity mismatch!"

    # Protocol A: Per-tier sequential (reset monitor per tier)
    proto_a_methods = [
        "PG_raw", "PG_BiasCorr_gated", "PG_BiasCorr_always",
        "Equal3_nofb", "Equal3_fb",
        "HedgeCE_nofb", "HedgeCE_fb",
        "HedgeCE_PG_nofb", "HedgeCE_PG_fb",
    ]
    tier_recs_a: List[dict] = []
    for td, st_sa, st_pg in zip(raw_tiers, sa["per_tier"], pg_m["per_tier"]):
        tr = td["truth"]
        pg_log = td["base_log"]
        y_log = st_sa["y_log"]
        preds_a = {
            "PG_raw": np.exp(pg_log),
            "PG_BiasCorr_gated": _apply_pg_bias_corr(pg_log, y_log, pg_m["sysm"].cfg.scheduler, gated=True),
            "PG_BiasCorr_always": _apply_pg_bias_corr(pg_log, y_log, pg_m["sysm"].cfg.scheduler, gated=False),
            "Equal3_nofb": _apply_stream_veto(st_sa["raw_eq3_log"], st_sa["a_log"], y_log, st_sa["blo"], st_sa["bhi"], sa["sysm"].scheduler, feedback=False),
            "Equal3_fb": _apply_stream_veto(st_sa["raw_eq3_log"], st_sa["a_log"], y_log, st_sa["blo"], st_sa["bhi"], sa["sysm"].scheduler, feedback=True),
            "HedgeCE_nofb": _apply_stream_veto(st_sa["raw_hedge_log"], st_sa["a_log"], y_log, st_sa["blo"], st_sa["bhi"], sa["sysm"].scheduler, feedback=False),
            "HedgeCE_fb": _apply_stream_veto(st_sa["raw_hedge_log"], st_sa["a_log"], y_log, st_sa["blo"], st_sa["bhi"], sa["sysm"].scheduler, feedback=True),
            "HedgeCE_PG_nofb": _apply_stream_veto(st_pg["raw_hedge_log"], st_pg["a_log"], y_log, st_pg["blo"], st_pg["bhi"], pg_m["sysm"].scheduler, feedback=False),
            "HedgeCE_PG_fb": _apply_stream_veto(st_pg["raw_hedge_log"], st_pg["a_log"], y_log, st_pg["blo"], st_pg["bhi"], pg_m["sysm"].scheduler, feedback=True),
        }
        tier_recs_a.append({
            "tier": td["tier"],
            "family": td["family"],
            "n": int(len(tr)),
            "metrics": {m: summarize(preds_a[m], tr) for m in proto_a_methods},
        })
    agg_a = _agg_tiers(tier_recs_a, proto_a_methods)

    # Concatenate all 47,200 queries for Protocol B (persistent monitor, NO per-tier reset)
    lengths = [len(td["truth"]) for td in raw_tiers]
    tier_idx_all = np.concatenate([np.full(ln, i, dtype=np.int32) for i, ln in enumerate(lengths)])
    truth_all = np.concatenate([td["truth"] for td in raw_tiers])
    pg_log_all = np.concatenate([td["base_log"] for td in raw_tiers])
    y_log_all = np.concatenate([x["y_log"] for x in sa["per_tier"]])

    sa_a = np.concatenate([x["a_log"] for x in sa["per_tier"]])
    sa_blo = np.concatenate([x["blo"] for x in sa["per_tier"]])
    sa_bhi = np.concatenate([x["bhi"] for x in sa["per_tier"]])
    sa_h = np.concatenate([x["raw_hedge_log"] for x in sa["per_tier"]])
    sa_eq = np.concatenate([x["raw_eq3_log"] for x in sa["per_tier"]])

    pg_a = np.concatenate([x["a_log"] for x in pg_m["per_tier"]])
    pg_blo = np.concatenate([x["blo"] for x in pg_m["per_tier"]])
    pg_bhi = np.concatenate([x["bhi"] for x in pg_m["per_tier"]])
    pg_h = np.concatenate([x["raw_hedge_log"] for x in pg_m["per_tier"]])

    proto_b_out: dict = {}
    stream_seeds = (42, 43, 44)
    for smode in ("global_shuffle", "block_interleaved"):
        seed_tier_overalls: Dict[int, dict] = {}
        seed42_pooled = None
        seed42_tier_avg = None
        for sd in stream_seeds:
            order = _build_stream_order(lengths, smode, seed=sd, block_size=500)
            tr_s = truth_all[order]
            yl_s = y_log_all[order]
            pgl_s = pg_log_all[order]
            t_s = tier_idx_all[order]

            preds_s = {
                "PG_raw": np.exp(pgl_s),
                "PG_BiasCorr_gated": _apply_pg_bias_corr(pgl_s, yl_s, pg_m["sysm"].cfg.scheduler, gated=True),
                "PG_BiasCorr_always": _apply_pg_bias_corr(pgl_s, yl_s, pg_m["sysm"].cfg.scheduler, gated=False),
                "Equal3_nofb": _apply_stream_veto(sa_eq[order], sa_a[order], yl_s, sa_blo[order], sa_bhi[order], sa["sysm"].scheduler, feedback=False),
                "Equal3_fb": _apply_stream_veto(sa_eq[order], sa_a[order], yl_s, sa_blo[order], sa_bhi[order], sa["sysm"].scheduler, feedback=True),
                "HedgeCE_nofb": _apply_stream_veto(sa_h[order], sa_a[order], yl_s, sa_blo[order], sa_bhi[order], sa["sysm"].scheduler, feedback=False),
                "HedgeCE_fb": _apply_stream_veto(sa_h[order], sa_a[order], yl_s, sa_blo[order], sa_bhi[order], sa["sysm"].scheduler, feedback=True),
                "HedgeCE_PG_nofb": _apply_stream_veto(pg_h[order], pg_a[order], yl_s, pg_blo[order], pg_bhi[order], pg_m["sysm"].scheduler, feedback=False),
                "HedgeCE_PG_fb": _apply_stream_veto(pg_h[order], pg_a[order], yl_s, pg_blo[order], pg_bhi[order], pg_m["sysm"].scheduler, feedback=True),
            }

            tier_recs_b: List[dict] = []
            for ti, td in enumerate(raw_tiers):
                mask = t_s == ti
                tier_recs_b.append({
                    "tier": td["tier"],
                    "family": td["family"],
                    "n": int(mask.sum()),
                    "metrics": {m: summarize(preds_s[m][mask], tr_s[mask]) for m in proto_a_methods},
                })
            tier_avg_sd = _agg_tiers(tier_recs_b, proto_a_methods)
            seed_tier_overalls[sd] = tier_avg_sd["overall"]
            if sd == 42:
                seed42_pooled = {m: summarize(preds_s[m], tr_s) for m in proto_a_methods}
                seed42_tier_avg = tier_avg_sd

        multi_seed_3: dict = {}
        for m in proto_a_methods:
            multi_seed_3[m] = {}
            for k in ("mean_p50", "mean_gmean", "mean_p95", "mean_p99", "mean_cvar"):
                vals = [float(seed_tier_overalls[sd][m][k]) for sd in stream_seeds]
                multi_seed_3[m][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                    "per_seed": {str(sd): v for sd, v in zip(stream_seeds, vals)},
                }

        proto_b_out[smode] = {
            "pooled": seed42_pooled,
            "tier_averaged": seed42_tier_avg,
            "multi_seed_3": multi_seed_3,
        }

    print("=== Protocol A (Per-tier sequential, overall 24-tier mean) ===")
    for m, s in agg_a["overall"].items():
        print(f"  {m:20s}: Q50={s['mean_p50']:6.2f} GM-Q={s['mean_gmean']:6.2f} Q95={s['mean_p95']:9.1f} Q99={s['mean_p99']:12.1f}")
    for smode in ("global_shuffle", "block_interleaved"):
        print(f"=== Protocol B ({smode}, tier-averaged overall) ===")
        for m, s in proto_b_out[smode]["tier_averaged"]["overall"].items():
            print(f"  {m:20s}: Q50={s['mean_p50']:6.2f} GM-Q={s['mean_gmean']:6.2f} Q95={s['mean_p95']:9.1f} Q99={s['mean_p99']:12.1f}")

    out_path = os.path.join(RESULTS_ROOT, "drift_fairness_report.json")
    payload = {
        "seconds": round(time.time() - t0, 1),
        "protocol_a_per_tier": {"overall_by_family": agg_a, "tiers": tier_recs_a},
        "protocol_b_persistent_stream": proto_b_out,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out_path} in {payload['seconds']}s")


if __name__ == "__main__":
    main()

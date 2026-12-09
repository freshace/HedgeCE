# HedgeCE

Official implementation and reproducibility package for **"HedgeCE: Risk-Hedged Sparse Gating over Heterogeneous Experts for Drift-Resilient Cardinality Estimation"**.

**HedgeCE** is a risk-hedged sparse gating framework over heterogeneous experts supporting both **self-contained standalone deployment (`HedgeCE`)** and **non-intrusive plug-in mounting atop existing estimators (`HedgeCE@X`)**.

- Main Manuscript PDF: [`paper/main.pdf`](paper/main.pdf) (16 pages)
- Supplementary Material PDF: [`paper/supplementary.pdf`](paper/supplementary.pdf) (11 pages, Sections S1--S9)
- Step-by-Step Reproducibility Guide: [`REPRODUCE.md`](REPRODUCE.md)

---

## 1. Architecture Overview

1. **Unified Dual-Spine Interface `(a(q), [lo(q), hi(q)])`** (`catalog/`, `anchor/`)
   - **Standalone Mode (Catalog Spine)**: Schema-driven offline profiling (`ANALYZE` over base relation snapshots without inspecting test SQLs) builds 64-bin equi-depth histograms, top-64 MCVs, 4-character prefix NDVs, Chao1 bias-corrected NDVs, rank-aligned frequency quantiles on non-unique join keys (`w_hub = 0.25`), and up to 60,000 i.i.d. sampled rows per table. Intra-table filter conjunctions evaluate over row samples to preserve column correlations, multi-table fanout uses greedy minimum-growth containment, and wide feasible bounds `[1, 100 * prod(f_i)]` provide explicit scale features plus a zero-overhead safety clamp.
   - **Plug-In Mode (`HedgeCE@X`)**: Preserves the same local synopses and 44-dimensional schema/anchor features while substituting `a_X(q) = log max(ŷ_X(q), 1)` from any frozen base estimator `X` (PostgreSQL, PRICE, MSCN, or FactorJoin).

2. **44-d Feature Vector & Cross-Fitted Heterogeneous Experts** (`features/`, `model/experts.py`)
   - Deterministic canonicalized alias traversal extracts 22 schema-topology features and 22 anchor-statistics features (standardized via pool z-score), training three complementary experts on `X_e = [Z, a(q)] ∈ ℝ^45` using 5-fold template-grouped `GroupKFold` cross-fitting (`CRC32(template_key)`):
     - **`L`**: Huber ($\delta = 0.9$) LightGBM residual tree over `y_log - a(q)` (250 trees, 63 leaves, lr 0.06)
     - **`T2`**: $L_2$ ($\lambda_2 = 2.0$) LightGBM direct tree over `y_log` (250 trees, 63 leaves)
     - **`N`**: Smooth `LayerNorm + SiLU` MLP (`45 -> 96 -> 48 -> 1`, Huber $\delta = 2.0$, cached NumPy CPU inference)

3. **Two-Level z-Scored `Schema-RAG` Reliability Memory** (`memory/schema_rag.py`)
   - Indexes up to 60,000 historical pool queries (up to 8,192 per bucket) across exact join-subgraph, coarse table-set, and global fallback buckets with distance kernel ($\tau_{\text{mem}} = 0.25$) and recency decay ($H_{1/2} = 4{,}000$).
   - Uses symmetric leave-one-template-out (LOTO) masking during gate calibration and supplies 6-d reliability signals strictly as gating context (never as an unguarded simplex candidate).

4. **Two-Stage Sparse Router (`Q1` / `Q2`) & Online Drift Guard** (`model/gate.py`, `model/scheduler.py`)
   - **`Q1` Consensus Path**: Bypasses neural gate assembly on 42.6%--55.8% of in-distribution low-spread queries using pre-calibrated consensus weights `w_fast`.
   - **`Q2` $1.5$-Entmax Sparse Gate**: Maps 56-d gate context via a compact `56 -> 64 -> 32 -> 4` SiLU MLP and temperature-scaled $1.5$-entmax ($T = 2.0$), pruning at least one candidate to exact zero on 86.9%--98.1% of gated queries.
   - **Online Feedback Guard (`DriftMonitor` / `evidence_veto`)**: Tracks the latest $W = 256$ realized log-residuals ($\ge 64$ observations) and constrains net adjustments when systematic bias is confirmed ($|\bar{r}_W| \ge 0.25 \land c_W \ge 0.70$).

---

## 2. Verified Key Results (Canonical SQL Deduplicated)

| Evaluation Track | Benchmark / Scope | Verified Summary |
|---|---|---|
| **Standalone (`HedgeCE`)** | STATS (`2,749`), IMDB (`766`), ERGAST-F1 (`1,422`) | Best median Q-error (**1.68 / 1.45 / 1.38**) and $\mathrm{GM\text{-}Q}$ (**2.749 / 1.776 / 1.766**) vs. PG, PRICE, MSCN, FactorJoin ($p_{\text{Holm}} = 0.006$ vs. PRICE on STATS, $<0.001$ across all 11 other pairs); leads all quantiles on IMDB ($Q_{95}=6.64$) & ERGAST-F1 ($Q_{95}=6.54$). |
| **Plug-In (`HedgeCE@X`)** | 4 bases (`PG / PRICE / MSCN / FactorJoin`) × 3 schemas (12 configs) | vs. Base `X`: **11/12** lower $Q_{50}$, $\mathrm{GM\text{-}Q}$, and $Q_{95}$, and **10/12** lower $Q_{99}$ (**11/12** $p_{\text{Holm}} \le 0.004$). Highlights: `STATS@FactorJoin` cuts $Q_{95}$ `79.50 -> 18.13` & $Q_{99}$ `1,077 -> 233.8`; `ERGAST-F1@FactorJoin` cuts $Q_{95}$ `54.83 -> 6.09` & $Q_{99}$ `371.5 -> 21.38`. Two honest boundary cases: `IMDB@PRICE` ($w_{\text{anchor}} \to 0$ lowers $Q_{95}/Q_{99}$ `16.15 -> 11.28`) and `IMDB@FactorJoin` (`11.2%` schema-supported pool `5,586/49,974` improves $Q_{50}$ `2.84 -> 1.38` & $\mathrm{GM\text{-}Q}$ `3.312 -> 2.368` while raising $Q_{95}/Q_{99}$). |
| **Zero-Retrain SQL Drift** | 24-tier WDB (`47,200` SQLs + `46,851` strict disjoint check) | `HedgeCE (w/ FB)` reaches 24-tier mean $Q_{95}=2{,}324$ ($\log_{10} Q_{95} = 2.74$ vs. `3.04` for FactorJoin, `3.19` for MSCN, `3.29` for PRICE, `3.86` for PG), $Q_{99}=41{,}721$, beating PG (**23/24**), PRICE (**22/24**), MSCN (**20/24**), and FactorJoin (**16/24**) on $Q_{95}$ (**21/24**, **21/24**, **23/24**, **21/24** on $\mathrm{GM\text{-}Q}$); outperforms fair `PG+BiasCorr` (`63,766 / 32,288`) even with `w/o FB` (`6,890`); preserves $Q_{95}=2{,}641$ under persistent `block_interleaved` streams (disable `w/ FB` under i.i.d. `global_shuffle`). |
| **Stacking & Ablation** | `Ridge` / `Huber` / `LGBM` + `Oracle` & Component Ablation | Outperforms all three 4-candidate OOF meta-stackers on STATS ($p_{\text{Holm}} \le 0.004$) and ERGAST-F1 ($p_{\text{Holm}} < 0.001$), while tying fair 250-tree `LGBMStacking` on IMDB ($1.776$ vs. $1.754$, $p_{\text{Holm}} = 0.477$); `w/o Schema-RAG` and `Dense Softmax` edge `Full` solely on `Value Shift` when $\mathbb{I}_{\text{cov}}=0$, while `Full` leads structural/label shifts and `@PG` drift. |
| **CPU Latency & Footprint** | Full-workload single-subplan (`batch=1`), multi-subplan full queries, 3 seeds | Bundle size **10.80--11.21 MB**; full-workload single-subplan $P_{50}$ latency **0.532--0.709 ms** (mean **0.547--0.729 ms**); complete multi-subplan per-query CPU latency across all 3,021+67 queries **1.51--2.17 ms** batched (**1.81--3.58 ms** sequential across 3--7 median subplans, up to 48 max); seeds `{42,43,44}` beat single `L`/`T2` on 9/9 runs. |
| **PG 16.6 `P-error` & Runtime** | `3,021` multi-table queries + `67` JOB-Light `EXPLAIN ANALYZE` | Under 5-way Holm correction vs. PG16, `HedgeCE` significantly improves STATS (`0.016`), IMDB (`<0.001`), and JOB-Light (`<0.001`; ERGAST-F1 $p_{\text{boot}}=0.018$, $p_{\text{Holm}}=0.054$), and both `HedgeCE` and `HedgeCE@PG` significantly beat FactorJoin on all 4 workloads ($p_{\text{Holm}} \le 0.010$); `HedgeCE@PG` cuts $P_{99}$ vs. PG16 by **55%** (ERGAST-F1) and **72%** (JOB-Light) ($p_{\text{Holm}} < 0.001$, beating PRICE). Real JOB-Light PG16 runtime clusters within `411.7--457.3s` across all 7 sources including `TrueCard` (`426.3s`, $p_{\text{boot}}=0.037$, 6-way $p_{\text{Holm}} = 0.222$; 5-way non-oracle $p_{\text{Holm}} \ge 0.955$; `FactorJoin` `457.3s`, 7 timeouts). |

---

## 3. Repository Structure

```text
adacev9/
├── config.py                     Typed configuration (Catalog / Anchor / Memory / Gate / Scheduler)
├── requirements.txt / LICENSE    Dependencies and MIT license
├── REPRODUCE.md                  Full end-to-end reproduction and artifact generation guide
├── baselines/                    Consolidated external & native baseline checkpoints/caches (<100 MB/file for GitHub: factorjoin/, price/, mscn/, pg/)
├── catalog/                      Equi-depth histograms, MCVs, 4-char prefixes, 60k-row synopses
├── query/                        sqlglot AST parsing, canonical SQL signatures & template keys
├── anchor/                       Endogenous sample-and-fanout Catalog Spine & feasible bounds
├── features/                     Deterministic 44-d schema-topology and anchor-statistics extractor
├── memory/                       Two-level z-scored Schema-RAG memory with symmetric LOTO masking
├── model/                        Experts (L, T2, N), 1.5-entmax gate, Q1/Q2 router & DriftMonitor
├── data/                         Workload loaders and canonical SQL deduplication
├── train.py / evaluate.py        Core training, OOF cross-fitting, and bootstrap significance
├── ablate.py / drift.py / drift_sql.py   Static ablations and 24-tier WDB SQL drift evaluation
├── tools/                        Catalog builder, plug-in trainer, FactorJoin integration, stacking/fairness/PG16 P-error & latency audits, LaTeX table/figure generators
├── docker/                       Isolated PostgreSQL 16.6 + pg_hint_plan 1.6.3 container setup
├── paper/                        Manuscript (main.tex/pdf), Supplementary Material (supplementary.tex/pdf), figures & tables
├── results/                      Verified evaluation reports, checkpoints, P-error & latency logs
└── tests/                        72 unit & regression tests
```

---

## 4. Quick Start & Verification

Install dependencies (`pip install -r requirements.txt`) and run from the parent directory containing the `universal` package (`PYTHONPATH` pointing to the repository root above `universal/`, with `PYTHONHASHSEED=42`):

```powershell
# PowerShell (from universal/)
$env:PYTHONPATH = (Resolve-Path ..).Path
$env:PYTHONHASHSEED = "42"
python -m pytest adace/adacev9/tests -v   # 72 passed, 0 warnings
```

```bash
# Linux / macOS (from universal/)
export PYTHONPATH="$(cd .. && pwd)"
export PYTHONHASHSEED=42
python -m pytest adace/adacev9/tests -v   # 72 passed, 0 warnings
```

See [`REPRODUCE.md`](REPRODUCE.md) for commands covering catalog building, model training, plug-in experiments, drift fairness audits, PostgreSQL 16.6 `P-error` / execution timing, and LaTeX asset regeneration.

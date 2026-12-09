# Reproducibility Guide

All commands below assume your working directory is `universal/` inside the workspace root, with `PYTHONPATH` set to the parent repository root containing `universal/` and `PYTHONHASHSEED=42` for deterministic hash/tie behavior.

### Environment Setup

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = (Resolve-Path ..).Path
$env:PYTHONHASHSEED = "42"
```

**Linux / macOS (Bash):**
```bash
export PYTHONPATH="$(cd .. && pwd)"
export PYTHONHASHSEED=42
```

Install core Python dependencies via `pip install -r adace/adacev9/requirements.txt`. To run live FactorJoin training or inference scripts (`baselines/factorjoin/*.py`, `--step augment-fj`, `--augment-factorjoin`), additionally install `pip install -r adace/adacev9/baselines/factorjoin/requirements.txt` (verified under Python 3.9). Prebuilt catalogs live under `adace/adacev9/catalog/data/`, and consolidated baseline checkpoints/caches (FactorJoin, PRICE, MSCN, PG, expert caches, and WDB drift stores; every file `< 100 MB` for GitHub) live inside `adace/adacev9/baselines/`. External raw datasets (`datasets/` and `workloads/`) default to `../datas/datas/` and WDB SQL files default to `third_party/wdb/stats-drift/`; when hosting `adacev9/` standalone, set the optional environment variables below if those external directories live elsewhere:

- `HEDGECE_DATA_ROOT`: path containing `datasets/` and `workloads/` (defaults to `<repo_root>/datas/datas`)
- `HEDGECE_DATASETS_DIR`: CSV dataset directory mounted by `docker/docker-compose.yml` (defaults to `../../../../datas/datas/datasets`)
- `HEDGECE_WDB_ROOT`: path containing the 24 WDB `stats-drift` SQL directories (defaults to `universal/third_party/wdb/stats-drift`)
- `HEDGECE_CACHE_ROOT`: override path for baseline `expert_cache` and `_audit` stores (defaults to `adace/adacev9/baselines/cache`)

All reported numbers come from clean post-Phase-B models (`0` canonical pool--test overlaps, `0` NaNs, `0` P-error negative-regret anomalies, and `72/72` pytest unit/regression tests passing). Pinning `PYTHONHASHSEED` guarantees bit-identical cross-process execution (`0.000e+00` max log-prediction diff across seeds `0` vs. `1337`).

---

## 1. Core Training & Evaluation Pipeline

### 1.1 Schema-Driven Equi-Depth Catalog Construction (optional if `catalog/data/` already exists)
Scans base-table CSV snapshots directly (`--mode schema`, retaining all numeric columns and short categorical strings with `p90 <= 64`) without inspecting any test workload:
```bash
python -m universal.adace.adacev9.tools.build_catalog --dataset stats    --mode schema --sample-rows 60000 --bins 64
python -m universal.adace.adacev9.tools.build_catalog --dataset imdb     --mode schema --sample-rows 60000 --bins 64
python -m universal.adace.adacev9.tools.build_catalog --dataset ergastf1 --mode schema --sample-rows 60000 --bins 64
```

### 1.2 Main System Training (`train.py`)
```bash
python -m universal.adace.adacev9.train --dataset stats    --pool-limit 50000 --seeds 42 --anchor endogenous
python -m universal.adace.adacev9.train --dataset stats    --pool-limit 50000 --seeds 42 --anchor planner
python -m universal.adace.adacev9.train --dataset imdb     --pool-limit 50000 --seeds 42 --anchor endogenous
python -m universal.adace.adacev9.train --dataset ergastf1 --pool-limit 50000 --seeds 42 --anchor endogenous
```
*(Pass `--results <dir>` to write artifacts to a separate directory without overwriting `results/`.)*

### 1.3 Main Benchmark Evaluation (`evaluate.py`, 2,000-Draw Cluster Bootstrap + Holm)
```bash
python -m universal.adace.adacev9.evaluate --dataset stats    --n-boot 2000
python -m universal.adace.adacev9.evaluate --dataset stats    --run stats_planner --n-boot 2000
python -m universal.adace.adacev9.evaluate --dataset imdb     --n-boot 2000
python -m universal.adace.adacev9.evaluate --dataset ergastf1 --n-boot 2000
```

### 1.4 Static Ablations, Multi-Seed Stability, Latency, Stacking & Oracle Audits
```bash
# Component ablations across 3 benchmarks (2,000-draw template-cluster bootstrap)
python -m universal.adace.adacev9.ablate --dataset stats    --n-boot 2000
python -m universal.adace.adacev9.ablate --dataset imdb     --n-boot 2000
python -m universal.adace.adacev9.ablate --dataset ergastf1 --n-boot 2000

# 3-seed stability ({42, 43, 44})
python -m universal.adace.adacev9.tools.seed_study --dataset stats    --seeds 42,43,44
python -m universal.adace.adacev9.tools.seed_study --dataset imdb     --seeds 42,43,44
python -m universal.adace.adacev9.tools.seed_study --dataset ergastf1 --seeds 42,43,44

# Single-subplan CPU inference latency (batch=1, full test workload: --n-queries 0)
python -m universal.adace.adacev9.tools.profile_latency stats --n-queries 0 --reps 3
python -m universal.adace.adacev9.tools.profile_latency imdb --n-queries 0 --reps 3
python -m universal.adace.adacev9.tools.profile_latency ergastf1 --n-queries 0 --reps 3

# Equal-3 operational boundary, OOF Stacking (Ridge/Huber/LGBM) & Oracle routing bounds (Table S7)
python -m universal.adace.adacev9.tools.compare_experts_equal
python -m universal.adace.adacev9.tools.eval_stacking_oracle

# 24-tier SQL drift component ablations (Table S5)
python -m universal.adace.adacev9.tools.ablate_drift --run stats
python -m universal.adace.adacev9.tools.ablate_drift --run stats_planner
```

---

## 2. 24-Tier WDB SQL Drift & Fair Online Adaptation Audits (47,200 Queries)

```bash
# Feature-store replay
python -m universal.adace.adacev9.drift --dataset stats

# Full SQL replay (standalone & PG-anchored, w/o FB vs. w/ FB)
python -m universal.adace.adacev9.drift_sql --dataset stats --limit 0
python -m universal.adace.adacev9.drift_sql --dataset stats --limit 0 --feedback
python -m universal.adace.adacev9.drift_sql --dataset stats --limit 0 --run stats_planner
python -m universal.adace.adacev9.drift_sql --dataset stats --limit 0 --run stats_planner --feedback

# Fair online PG+BiasCorr, Equal-3+Veto, and unbroken mixed streams (Table S8)
python -m universal.adace.adacev9.tools.eval_drift_fairness
```

---

## 3. Twelve-Configuration Plug-In Mounting (`results/plugin/`) & External Drift Baselines

```bash
# Cache FactorJoin predictions on STATS / IMDB / ERGAST-F1 pools & test splits
python -m universal.adace.adacev9.tools.cache_factorjoin_plugin

# Train / evaluate 12 plug-in configurations (4 bases x 3 datasets: PG, PRICE, MSCN, FactorJoin)
python -m universal.adace.adacev9.tools.train_plugin --dataset stats
python -m universal.adace.adacev9.tools.train_plugin --dataset imdb
python -m universal.adace.adacev9.tools.train_plugin --dataset ergastf1
python -m universal.adace.adacev9.tools.train_plugin --aggregate

# External baselines (PRICE / MSCN / FactorJoin) parity gates & 24-tier WDB zero-shot drift
python -m universal.adace.adacev9.tools.drift_baselines --parity-only
python -m universal.adace.adacev9.tools.drift_baselines
python -m universal.adace.adacev9.tools.drift_baselines --merge-factorjoin
```

---

## 4. End-to-End PostgreSQL 16.6 `P-error`, JOB-Light Execution & Subplan Latency (`results/perror/`)

Runs inside an isolated Docker PostgreSQL 16.6 + `pg_hint_plan 1.6.3` container (`hedgece-pg16`, port `55433`) under `max_parallel_workers_per_gather=0`, `geqo=off`, `work_mem=64MB`, and the minimal-hint three-stage shape replay protocol (`Leading + Scan` -> negative join exclusions -> positive fallback):

```bash
# Start isolated PG 16.6 container
docker compose -f adace/adacev9/docker/docker-compose.yml up -d --build

# Run parity gates + connected subplan cache/truth + batch scoring + PG16 P-error (Table 5)
python -m universal.adace.adacev9.tools.eval_perror --dataset joblight --step all --port 55433
python -m universal.adace.adacev9.tools.eval_perror --dataset imdb     --step all --port 55433
python -m universal.adace.adacev9.tools.eval_perror --dataset ergastf1 --step all --port 55433
python -m universal.adace.adacev9.tools.eval_perror --dataset stats    --step all --port 55433

# Or augment existing P-error & JOB-Light execution reports with FactorJoin:
for ds in stats ergastf1 imdb joblight; do
  python -m universal.adace.adacev9.tools.eval_perror --dataset $ds --step augment-fj --port 55433
done
python -m universal.adace.adacev9.tools.eval_exec_latency --skip-subplan --augment-factorjoin --port 55433

# Full-query multi-subplan CPU inference latency (3,021+67 queries) & JOB-Light PG16 wall-clock latency
python -m universal.adace.adacev9.tools.eval_exec_latency --port 55433 --timeout-ms 30000 --reps 1 --max-subplan-queries 0 --subplan-reps 3
```

---

## 5. Paper Tables, Figures, Unit Tests & LaTeX Compilation

```powershell
# Regenerate LaTeX tables & figures (figures script writes PDFs directly to paper/figures/ and SVGs to paper_assets/figures/)
python -m universal.adace.adacev9.tools.generate_paper_tables
python -m universal.adace.adacev9.tools.generate_paper_figures
Copy-Item -Force adace/adacev9/paper_assets/tables/*.tex adace/adacev9/paper/tables/

# Secondary overlap & P-error diagnostics audit + full unit test suite (72 passed)
python -m universal.adace.adacev9.tools.audit_repro_claims
python -m pytest adace/adacev9/tests -v

# Compile manuscript and supplementary PDFs (requires TeX Live / pdfLaTeX + BibTeX)
cd adace/adacev9/paper
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode supplementary.tex && pdflatex -interaction=nonstopmode supplementary.tex
```

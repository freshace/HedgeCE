# External Baseline Artifacts Consolidated for HedgeCE

This directory consolidates all external baseline models, inference code, schemas, and cached evaluation outputs used by **HedgeCE** inside `adacev9/` so the repository is self-contained and every file remains under 100 MB for GitHub hosting.

## Subdirectories

| Directory | Baseline (Paper Reference) | Contents & Storage Notes | Verification Status |
|---|---|---|---|
| [`factorjoin/`](factorjoin/) | **FactorJoin** (Wu et al., SIGMOD 2023) | Repaired upstream code (`code/`), runtime requirements (`requirements.txt`), training/eval scripts (`train_*.py`, `eval_full_suite.py`), compacted official-spec (`n_dim_dist=2, n_bins=200`) checkpoints (`model_stats_greedy_200.pkl` 12.03 MiB, `model_imdb-light_fixed_start_key_200.pkl` 90.20 MiB via `int32/uint16/uint32` `key_bin_maps`, `model_ergastf1_greedy_200.pkl` 11.57 MiB), cached plug-in pool/test predictions (`cache/`), and full 3-suite report (`results/factorjoin_full_eval_20261208.json`). | `0.000e+00` max abs diff after compaction; 100% coverage across STATS (2,749), IMDB (766), ERGAST-F1 (1,422), 24-tier WDB Drift (47,200), and PG16 P-error (3,021 + 67). |
| [`price/`](price/) | **PRICE** (Zeng et al., VLDB 2024) | Pretrained 26-DB checkpoint (`models/model_params.pth`, 41.1 MB) and Python model/feature inference source (`code/`). | Verified parity against `expert_cache` (`max_abs_diff <= 1.15e-5` on expanded 14-predicate wrapper). |
| [`mscn/`](mscn/) | **MSCN** (Kipf et al., CIDR 2019) | Per-benchmark trained PyTorch models, vocabulary metadata, 1,000-row table sample bitmaps, held-out splits (`models/{stats,imdb,ergastf1}/`), column min/max metadata (`data/`), evaluation workloads (`workloads/`), and model source (`mscn/`). | Verified parity against `expert_cache` across all 3 benchmarks (`max_abs_diff <= 1e-3`). |
| [`pg/`](pg/) | **PostgreSQL 16.6** | Cached native optimizer cardinality estimates for `train` and `test` splits (`{stats,imdb,ergastf1}/{train,test}.pkl`). | Verified against live Docker `pg16` (`127.0.0.1:55433`). |
| [`cache/`](cache/) | **Consolidated Expert & Drift Caches** | Self-contained copies of `expert_cache_{pg,price,mscn}_{stats,imdb,ergastf1}.npz` (18.76 MiB) and 24-tier WDB ground-truth stores (`_audit/drift/*.jsonl` + `store/*.npz`, 7.34 MiB). | Auto-resolved as default `V8_CACHE` / `V8_AUDIT` (override via `HEDGECE_CACHE_ROOT`). |

*Note*: SPN-based `DeepDB` is excluded from main baseline comparisons because its frozen ensemble leaves large portions of multi-table benchmarks uncovered below the 80% applicability threshold; instead, **FactorJoin** serves as the full-coverage modern data-driven join estimator across all static, drift, plug-in mounting, and end-to-end PostgreSQL 16.6 benchmarks.

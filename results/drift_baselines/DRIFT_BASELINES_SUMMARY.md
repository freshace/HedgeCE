# 24-Tier WDB SQL Drift Baselines Summary (47,200 Queries)

- **Notes**: Short aliases -> st_*, lowercase, YYYY-MM-DD HH:MM:SS::timestamp -> UTC Unix int. | RegressionModel instantiated locally with max_n_filter_col=14 (J=12, F=14, T=8, C=14); weights untouched and static parity verified (max_abs_diff <= 1.15e-5).
- **DeepDB**: Reported only on tiers with >=80% coverage on covered subset; others marked N/A due to SPN join-graph limitations without retraining.
- **MSCN**: Evaluated with corrected op regex (>=,<=,!=,<>,=,>,<), full-table alias.col bounds, zero-leakage keep_mask training, and live 1000-row sample bitmaps from table_samples.pkl.

## Family Summary: Mean Tier CVaR90 (Mean Tier Median Q-error)

| Family | PG | PRICE | MSCN | Static Equal-3 (Self) | Self (no-FB) | Self (+FB) | Wins Self(+FB) vs {PG / PRICE / MSCN / Eq-3(Self)} |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Value (8) | 10.72 (550.7) | 7.81 (21.8) | 6.72 (21.1) | 5.89 (6.8) | 6.38 (9.7) | 6.64 (10.4) | 8/8 / 8/8 / 4/8 / 0/8 |
| Table (5) | 9.53 (14.5) | 9.12 (8.7) | 8.71 (6.9) | 7.73 (5.4) | 7.89 (5.3) | 7.19 (6.7) | 4/5 / 5/5 / 5/5 / 4/5 |
| Column (9) | 8.59 (4.8) | 7.97 (3.7) | 8.04 (5.3) | 7.18 (2.5) | 7.17 (2.5) | 6.64 (2.7) | 9/9 / 9/9 / 9/9 / 7/9 |
| Label (2) | 9.06 (4.5) | 9.46 (3.9) | 10.00 (22.3) | 7.36 (2.5) | 7.25 (2.4) | 6.53 (2.5) | 2/2 / 2/2 / 2/2 / 1/2 |
| Overall (24) | 9.54 (188.8) | 8.28 (10.8) | 7.90 (12.3) | 6.88 (4.5) | 7.06 (5.5) | 6.75 (6.1) | 23/24 / 24/24 / 20/24 / 12/24 |

## Per-Tier Coverage & DeepDB Supported Subset (>=80% coverage)

| Tier | PG CVaR | PRICE CVaR (Cov%) | MSCN CVaR (Cov%) | DeepDB Cov% | DeepDB CVaR | Self+FB on DeepDB Cov |
|---|---:|---:|---:|---:|---:|---:|
| table__queries_2_tables | 3.11 | 3.44 (100.0%) | 4.54 (100.0%) | 34.8% | N/A (SPN unsupported) | - |
| table__queries_3_tables | 5.95 | 4.97 (100.0%) | 7.10 (100.0%) | 26.0% | N/A (SPN unsupported) | - |
| table__queries_4_tables | 8.64 | 7.41 (100.0%) | 8.30 (100.0%) | 8.9% | N/A (SPN unsupported) | - |
| table__queries_5_tables | 17.28 | 15.69 (99.5%) | 13.01 (100.0%) | 14.7% | N/A (SPN unsupported) | - |
| table__queries_6_tables | 12.68 | 14.07 (100.0%) | 10.60 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| column__queries_1_columns | 5.10 | 5.48 (100.0%) | 6.05 (100.0%) | 10.6% | N/A (SPN unsupported) | - |
| column__queries_2_columns | 6.00 | 5.91 (100.0%) | 6.79 (100.0%) | 18.0% | N/A (SPN unsupported) | - |
| column__queries_3_columns | 6.74 | 6.46 (99.9%) | 7.25 (100.0%) | 21.5% | N/A (SPN unsupported) | - |
| column__queries_4_columns | 7.92 | 7.28 (99.8%) | 7.76 (100.0%) | 25.4% | N/A (SPN unsupported) | - |
| column__queries_5_columns | 8.97 | 8.38 (99.9%) | 8.36 (100.0%) | 24.5% | N/A (SPN unsupported) | - |
| column__queries_6_columns | 9.60 | 8.51 (99.9%) | 8.33 (100.0%) | 25.4% | N/A (SPN unsupported) | - |
| column__queries_7_columns | 10.16 | 9.08 (99.9%) | 9.02 (100.0%) | 23.7% | N/A (SPN unsupported) | - |
| column__queries_8_columns | 10.74 | 9.73 (99.9%) | 9.19 (100.0%) | 20.8% | N/A (SPN unsupported) | - |
| column__queries_9_columns | 12.13 | 10.91 (100.0%) | 9.57 (100.0%) | 19.6% | N/A (SPN unsupported) | - |
| value__value_distribution_1_1 | 10.81 | 7.88 (100.0%) | 6.69 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_2_2 | 10.71 | 7.79 (100.0%) | 6.63 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_2_3 | 10.66 | 7.77 (100.0%) | 6.63 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_2_5 | 10.66 | 7.70 (100.0%) | 6.91 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_2_7 | 10.71 | 7.79 (100.0%) | 6.65 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_3_2 | 10.64 | 7.75 (100.0%) | 6.90 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_5_2 | 10.85 | 7.85 (100.0%) | 6.63 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| value__value_distribution_7_2 | 10.75 | 7.92 (100.0%) | 6.70 (100.0%) | 0.0% | N/A (SPN unsupported) | - |
| label__small_label_queries | 8.99 | 10.23 (100.0%) | 11.56 (100.0%) | 25.8% | N/A (SPN unsupported) | - |
| label__large_label_queries | 9.13 | 8.70 (100.0%) | 8.44 (100.0%) | 13.1% | N/A (SPN unsupported) | - |

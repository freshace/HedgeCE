"""评估 FactorJoin 在 IMDB 766 条测试集上的表现。

使用训练好的 FactorJoin 模型 (Bound_ensemble) 进行评估。
"""

import os
import re
import sys
import pickle
import numpy as np

code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code_dir)


def preprocess_query(query_str):
    """Remove SQL comments and normalize keywords for FactorJoin compatibility."""
    # Strip leading block comments like '/* (imdb_mc, imdb_t) */'
    query_str = re.sub(r'/\*.*?\*/\s*', '', query_str).strip()
    # Remove AS between table name and alias: "table AS alias" -> "table alias"
    query_str = re.sub(r'\bAS\s+(\w+)\b', r' \1', query_str, flags=re.IGNORECASE)
    # Normalize keywords to uppercase for FactorJoin parser
    for kw in ['from', 'where', 'and', 'or', 'as', 'on', 'join', 'select', 'count']:
        query_str = re.sub(r'\b' + kw + r'\b', kw.upper(), query_str, flags=re.IGNORECASE)
    return query_str


def main():
    model_path = os.path.join(base_dir, "models", "model_imdb-light_fixed_start_key_200.pkl")
    data_root = os.environ.get("HEDGECE_DATA_ROOT") or os.path.abspath(
        os.path.join(base_dir, "..", "..", "..", "..", "..", "datas", "datas")
    )
    workload_path = os.path.join(data_root, "workloads", "test", "imdb", "workloads.sql")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load model
    print("Loading FactorJoin model...")
    with open(model_path, "rb") as f:
        bound_ensemble = pickle.load(f)

    # Initialize BN inference if available
    if hasattr(bound_ensemble, 'bns') and bound_ensemble.bns is not None:
        for table in bound_ensemble.bns:
            bn = bound_ensemble.bns[table]
            bn.init_inference_method()
        print(f"  Loaded {len(bound_ensemble.bns)} Bayesian networks")
    else:
        print("  Warning: No BNs in model, using table_buckets only")

    # Load test queries
    print("Loading test queries...")
    queries = []
    true_cards = []
    with open(workload_path, 'r') as f:
        for line in f:
            parts = line.strip().split("||")
            if len(parts) >= 2 and int(float(parts[1])) > 0:
                queries.append(preprocess_query(parts[0].strip()))
                true_cards.append(int(float(parts[1])))
    print(f"  {len(queries)} queries")

    # Evaluate
    print("Evaluating...")
    preds = []
    jit_failed = 0
    errors = 0
    for i, query_str in enumerate(queries):
        if i % 100 == 0:
            print(f"  {i}/{len(queries)}...")
        try:
            est_card = bound_ensemble.get_cardinality_bound_one(query_str)
            if est_card is None or est_card < 1:
                jit_failed += 1
                preds.append(1)  # ponytail: clamp to 1, don't exclude
            else:
                preds.append(float(est_card))
        except Exception:
            errors += 1
            preds.append(1)

    # Compute q-error (all queries, failed ones clamped to 1)
    preds = np.array(preds, dtype=np.float64)
    true_valid = np.array(true_cards, dtype=np.float64)
    qerrors = np.maximum(preds / true_valid, true_valid / preds)

    print(f"\n{'='*50}")
    print(f"FactorJoin IMDB 766 Results")
    print(f"{'='*50}")
    print(f"  Total: {len(queries)}, JIT-failed(clamped): {jit_failed}, Errors(clamped): {errors}")
    for p in [30, 50, 80, 90, 95, 99]:
        print(f"  q{p}: {np.percentile(qerrors, p):.2f}")
    print(f"  Mean: {qerrors.mean():.2f}")

    # Save results
    result_path = os.path.join(results_dir, "factorjoin_imdb766_results.txt")
    with open(result_path, 'w') as f:
        f.write("FactorJoin IMDB 766 Results\n")
        f.write(f"{'='*40}\n")
        f.write(f"Model: {os.path.basename(model_path)}\n")
        f.write(f"Total: {len(queries)}, JIT-failed(clamped): {jit_failed}, Errors(clamped): {errors}\n\n")
        for p in [30, 50, 80, 90, 95, 99]:
            f.write(f"q{p}: {np.percentile(qerrors, p):.2f}\n")
        f.write(f"Mean: {qerrors.mean():.2f}\n")
    print(f"\nResults saved to {result_path}")

    pred_path = os.path.join(results_dir, "factorjoin_imdb766_predictions.csv")
    with open(pred_path, 'w') as f:
        f.write("est_card,true_card\n")
        for p, t in zip(preds, true_cards):
            f.write(f"{int(p)},{int(t)}\n")
    print(f"Predictions saved to {pred_path}")


if __name__ == "__main__":
    main()

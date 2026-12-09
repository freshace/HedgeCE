"""评估 FactorJoin 在 ErgastF1 测试集上的表现。"""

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
    query_str = re.sub(r'/\*.*?\*/\s*', '', query_str).strip()
    query_str = re.sub(r'\bAS\s+(\w+)\b', r' \1', query_str, flags=re.IGNORECASE)
    for kw in ['from', 'where', 'and', 'or', 'as', 'on', 'join', 'select', 'count']:
        query_str = re.sub(r'\b' + kw + r'\b', kw.upper(), query_str, flags=re.IGNORECASE)
    return query_str


def count_tables(query_str):
    query_clean = re.sub(r'/\*.*?\*/\s*', '', query_str).strip()
    from_match = re.search(r'FROM\s+(.+?)\s+WHERE', query_clean, re.IGNORECASE)
    if from_match:
        return from_match.group(1).count(',') + 1
    return 0


def main():
    # Find the latest ErgastF1 model
    model_dir = os.path.join(base_dir, "models")
    model_files = [f for f in os.listdir(model_dir) if f.startswith('model_ergastf1') and f.endswith('.pkl')]
    if not model_files:
        print("Error: No ErgastF1 model found.")
        return
    model_path = os.path.join(model_dir, sorted(model_files)[-1])

    data_root = os.environ.get("HEDGECE_DATA_ROOT") or os.path.abspath(
        os.path.join(base_dir, "..", "..", "..", "..", "..", "datas", "datas")
    )
    workload_path = os.path.join(data_root, "workloads", "test", "ergastf1", "workloads.sql")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load model
    print(f"Loading FactorJoin model from {model_path}...")
    with open(model_path, "rb") as f:
        bound_ensemble = pickle.load(f)

    # Initialize BN inference if available
    if hasattr(bound_ensemble, 'bns') and bound_ensemble.bns:
        for table in bound_ensemble.bns:
            bn = bound_ensemble.bns[table]
            bn.init_inference_method()
        print(f"  Loaded {len(bound_ensemble.bns)} Bayesian networks")
    else:
        print("  Warning: No BNs in model")

    # Load test queries
    print("Loading test queries...")
    all_queries = []
    all_true_cards = []
    with open(workload_path, 'r') as f:
        for line in f:
            parts = line.strip().split("||")
            if len(parts) >= 2 and int(float(parts[1])) > 0:
                all_queries.append(parts[0].strip())
                all_true_cards.append(int(float(parts[1])))
    print(f"  {len(all_queries)} total queries")

    # Evaluate only 2-3 table queries
    print("Evaluating 2-3 table queries...")
    preds = []
    valid_indices = []
    jit_failed = 0
    errors = 0
    skipped_4plus = 0
    for i, (raw_query, true_card) in enumerate(zip(all_queries, all_true_cards)):
        n_tables = count_tables(raw_query)
        if n_tables >= 4:
            skipped_4plus += 1
            continue
        query_str = preprocess_query(raw_query)
        try:
            est_card = bound_ensemble.get_cardinality_bound_one(query_str)
            if est_card is None or est_card < 1:
                jit_failed += 1
                continue
            preds.append(float(est_card))
            valid_indices.append(i)
        except Exception:
            errors += 1
        if len(preds) % 200 == 0 and len(preds) > 0:
            print(f"  {len(preds)} evaluated... (jit_failed: {jit_failed}, errors: {errors})")
            sys.stdout.flush()

    # Compute q-error (excluding JIT-failed queries)
    preds = np.array(preds, dtype=np.float64)
    true_valid = np.array([all_true_cards[i] for i in valid_indices], dtype=np.float64)
    qerrors = np.maximum(preds / true_valid, true_valid / preds)

    print(f"\n{'='*50}")
    print(f"FactorJoin ErgastF1 Results")
    print(f"{'='*50}")
    print(f"  Total: {len(all_queries)}, Valid: {len(preds)}, JIT-failed: {jit_failed}, Errors: {errors}")
    print(f"  Skipped (4+ tables): {skipped_4plus}")
    for p in [30, 50, 80, 90, 95, 99]:
        print(f"  q{p}: {np.percentile(qerrors, p):.2f}")
    print(f"  Mean: {qerrors.mean():.2f}")

    # Save results
    result_path = os.path.join(results_dir, "factorjoin_ergastf1_results.txt")
    with open(result_path, 'w') as f:
        f.write("FactorJoin ErgastF1 Results\n")
        f.write(f"{'='*40}\n")
        f.write(f"Model: {os.path.basename(model_path)}\n")
        f.write(f"Total: {len(all_queries)}, Valid: {len(preds)}, JIT-failed: {jit_failed}, Skipped: {skipped_4plus}\n\n")
        for p in [30, 50, 80, 90, 95, 99]:
            f.write(f"q{p}: {np.percentile(qerrors, p):.2f}\n")
        f.write(f"Mean: {qerrors.mean():.2f}\n")
    print(f"\nResults saved to {result_path}")


if __name__ == "__main__":
    main()

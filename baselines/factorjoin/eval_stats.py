"""评估 FactorJoin 在 Stats 测试集上的表现。"""

import os
import re
import sys
import pickle
import numpy as np

code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code_dir)


# Stats column name mapping: lowercase -> camelCase (matching schema)
COLUMN_NAME_MAP = {
    'id': 'Id',
    'userid': 'UserId', 'postid': 'PostId', 'votetypeid': 'VoteTypeId',
    'creationdate': 'CreationDate', 'bountyamount': 'BountyAmount',
    'posthistorytypeid': 'PostHistoryTypeId',
    'posttypeid': 'PostTypeId', 'score': 'Score', 'viewcount': 'ViewCount',
    'owneruserid': 'OwnerUserId', 'answercount': 'AnswerCount',
    'commentcount': 'CommentCount', 'favoritecount': 'FavoriteCount',
    'lasteditoruserid': 'LastEditorUserId',
    'reputation': 'Reputation', 'views': 'Views', 'upvotes': 'UpVotes',
    'downvotes': 'DownVotes',
    'relatedpostid': 'RelatedPostId', 'linktypeid': 'LinkTypeId',
    'excerptpostid': 'ExcerptPostId', 'count': 'Count',
    'date': 'Date',
}


def preprocess_query(query_str):
    """Remove SQL comments and normalize keywords for FactorJoin compatibility."""
    query_str = re.sub(r'/\*.*?\*/\s*', '', query_str).strip()
    query_str = re.sub(r'\bAS\s+(\w+)\b', r' \1', query_str, flags=re.IGNORECASE)
    for kw in ['from', 'where', 'and', 'or', 'as', 'on', 'join', 'select', 'count']:
        query_str = re.sub(r'\b' + kw + r'\b', kw.upper(), query_str, flags=re.IGNORECASE)
    # Normalize column names to camelCase (schema uses camelCase, SQL uses lowercase)
    for lower_name, camel_name in COLUMN_NAME_MAP.items():
        query_str = re.sub(r'\.' + lower_name + r'\b', '.' + camel_name, query_str, flags=re.IGNORECASE)
    return query_str


def main():
    # Find the latest Stats model
    model_dir = os.path.join(base_dir, "models")
    model_files = [f for f in os.listdir(model_dir) if f.startswith('model_stats') and f.endswith('.pkl')]
    if not model_files:
        print("Error: No Stats model found. Please run train_stats.py first.")
        return
    model_path = os.path.join(model_dir, sorted(model_files)[-1])

    data_root = os.environ.get("HEDGECE_DATA_ROOT") or os.path.abspath(
        os.path.join(base_dir, "..", "..", "..", "..", "..", "datas", "datas")
    )
    workload_path = os.path.join(data_root, "workloads", "test", "stats", "workloads.sql")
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
    print(f"FactorJoin Stats Results")
    print(f"{'='*50}")
    print(f"  Total: {len(queries)}, JIT-failed(clamped): {jit_failed}, Errors(clamped): {errors}")
    for p in [30, 50, 80, 90, 95, 99]:
        print(f"  q{p}: {np.percentile(qerrors, p):.2f}")
    print(f"  Mean: {qerrors.mean():.2f}")

    # Save results
    result_path = os.path.join(results_dir, "factorjoin_stats_results.txt")
    with open(result_path, 'w') as f:
        f.write("FactorJoin Stats Results\n")
        f.write(f"{'='*40}\n")
        f.write(f"Model: {os.path.basename(model_path)}\n")
        f.write(f"Total: {len(queries)}, JIT-failed(clamped): {jit_failed}, Errors(clamped): {errors}\n\n")
        for p in [30, 50, 80, 90, 95, 99]:
            f.write(f"q{p}: {np.percentile(qerrors, p):.2f}\n")
        f.write(f"Mean: {qerrors.mean():.2f}\n")
    print(f"\nResults saved to {result_path}")


if __name__ == "__main__":
    main()

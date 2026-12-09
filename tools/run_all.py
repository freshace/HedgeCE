"""One command per dataset: build catalog -> train -> evaluate -> drift -> ablate.

    python -m universal.adace.adacev9.tools.run_all --dataset stats
    python -m universal.adace.adacev9.tools.run_all --dataset imdb --skip-build

Everything lands in ``results/<dataset>/``; the run is reproducible from
``config.json`` plus the frozen CSV snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from universal.adace.adacev9.config import CATALOG_ROOT, RESULTS_ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-ablate", action="store_true")
    ap.add_argument("--skip-drift", action="store_true")
    ap.add_argument("--pool-limit", type=int, default=50_000)
    ap.add_argument("--epochs", type=int, default=180)
    args = ap.parse_args()

    from universal.adace.adacev9.ablate import run as ablate_run
    from universal.adace.adacev9.drift_sql import run as drift_run
    from universal.adace.adacev9.evaluate import evaluate
    from universal.adace.adacev9.train import train
    from universal.adace.adacev9.tools.build_catalog import main as build_main

    t0 = time.time()
    if not args.skip_build:
        sys.argv = ["build_catalog", "--dataset", args.dataset]
        build_main()
        print(f"[run_all] catalog built in {time.time() - t0:.0f}s", flush=True)

    report = train(args.dataset, pool_limit=args.pool_limit)
    print(f"[run_all] trained in {time.time() - t0:.0f}s", flush=True)

    evaluate(args.dataset)
    if not args.skip_drift:
        drift_run(dataset=args.dataset if args.dataset != "imdb" else "stats")
    if not args.skip_ablate:
        ablate_run(args.dataset, epochs=args.epochs)

    print(f"[run_all] {args.dataset} complete in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

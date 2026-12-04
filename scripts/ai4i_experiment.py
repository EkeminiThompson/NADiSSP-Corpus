#!/usr/bin/env python
"""Independent AI4I 2020 static-tabular classification experiment (not part of temporal NADiP)."""
import argparse
from pathlib import Path

import _boot  # noqa: F401
from src.ai4i_experiment import run_ai4i_experiment


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--output", default="results/ai4i_tabular.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--estimators", type=int, default=500)
    args = ap.parse_args()
    result = run_ai4i_experiment(
        Path(args.raw_dir), Path(args.output), seed=args.seed, n_bootstrap=args.bootstrap, n_estimators=args.estimators
    )
    test = result["test"]
    print(
        f"AI4I tabular test: n={test['n_test']} AUPRC={test['auprc']:.3f} "
        f"F1={test['f1']:.3f} ROC-AUC={test['roc_auc']:.3f}"
    )
    print(f"wrote {args.output}")

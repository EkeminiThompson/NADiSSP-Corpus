#!/usr/bin/env python
"""Run matched-seed baselines and ablations; validation-only by default."""
import argparse
import _boot  # noqa: F401
from src.config import add_common_args, load_config
from src.pipeline import run_ablation
from src.training.variants import VARIANTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--variants", nargs="*", default=None, choices=sorted(VARIANTS))
    ap.add_argument("--seeds", type=int, default=None, help="default: n_seeds from the config")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate held-out test data; use only after the complete protocol and model choices are frozen",
    )
    a = ap.parse_args()
    run_ablation(
        load_config(a.config, a.overrides), a.variants, a.seeds, a.force,
        evaluate_test=a.evaluate_test,
    )
    if a.evaluate_test:
        print("wrote results/ablation_results.json and results/tables.md")
    else:
        print("wrote results/validation_ablation_results.json and results/validation_ablation_tables.md")

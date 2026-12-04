#!/usr/bin/env python
"""Baselines + ablations x n seeds (Tables 3.4 / 4.3 / 4.4) -> results/ablation_results.json, results/tables.md."""
import argparse
import _boot  # noqa: F401
from src.config import add_common_args, load_config
from src.pipeline import run_ablation
from src.training.variants import VARIANTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--variants", nargs="*", default=None, choices=sorted(VARIANTS))
    ap.add_argument("--seeds", type=int, default=None, help="default: n_seeds from the config (10)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--evaluate-test",
        action="store_true",
        help="required to run this legacy aggregate ablation workflow; evaluates held-out test data and must only be used after protocol and model choices are frozen",
    )
    a = ap.parse_args()
    if not a.evaluate_test:
        ap.error(
            "The aggregate ablation workflow currently evaluates the held-out test split. "
            "It is blocked by default to protect test data. Use scripts/train.py for "
            "validation-only development; run this script with --evaluate-test only "
            "once the complete experiment protocol is frozen."
        )
    run_ablation(load_config(a.config, a.overrides), a.variants, a.seeds, a.force)
    print("wrote results/ablation_results.json and results/tables.md")

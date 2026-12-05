#!/usr/bin/env python
"""Read-only multi-seed input-space domain-shift report.

Does not train. Does not modify the corpus. Fails if the corpus is missing.
Preserves per-dataset, per-channel and per-stressor distinctions from
input_space_report. Target domain is simulated stressor data, not Nigerian field telemetry.

Usage (when corpus is present):
    python scripts/report_input_space_shift.py \\
        --config configs/mac_cpu_experiment.yaml \\
        --seeds 42 43 44 \\
        --set paths.processed_dir=data/processed_candidate_v5 \\
        --set paths.results_dir=results/nadip_mac_cpu_multiseed

Writes <results_dir>/input_space_shift.json.
"""
import argparse
import json
import sys

import numpy as np

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation.diagnostics import input_space_report
from src.evaluation.stats import summarise
from src.pipeline import dump, get_bundle


def _collect_per_seed_reports(bundle, cfg, seeds):
    """Collect input-space reports on the held-out test split only."""
    per_seed = []
    for seed in seeds:
        cfg_s = dict(cfg)
        cfg_s["seed"] = seed
        rep = input_space_report(bundle, cfg_s, splits=("test",))
        per_seed.append({"seed": seed, "report": rep})
    return per_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    try:
        bundle, meta = get_bundle(cfg)
    except Exception as e:
        print(json.dumps({
            "measured": False,
            "blocker": f"corpus not loadable: {type(e).__name__}: {e}",
            "note": "No input-space numbers were produced. Do not invent them.",
        }))
        sys.exit(2)

    # Objective 1 reports the held-out test population only.
    per_seed = _collect_per_seed_reports(bundle, cfg, a.seeds)

    # Aggregate overall MMD on the test split across seeds, if present.
    def _mmd(rep):
        try:
            return rep["report"]["composite"]["mmd"]
        except Exception:
            return float("nan")

    mmds = [_mmd(r) for r in per_seed]
    result = {
        "measured": True,
        "seeds": a.seeds,
        "analysis_split": "test",
        "provenance": {
            "source": "clean public-benchmark windows",
            "target": "same windows after NigerianAugmentor stressors",
            "not": "Nigerian field telemetry",
            "corpus": str(resolve_path(cfg, "processed_dir")),
        },
        "per_seed": per_seed,
        "composite_mmd": summarise(mmds),
        "note": "Input-space only. Embedding-shift requires checkpoints and is not computed here.",
    }
    path = resolve_path(cfg, "results_dir") / "input_space_shift.json"
    dump(result, path)
    print(json.dumps({"wrote": str(path), "seeds": a.seeds, "composite_mmd": result["composite_mmd"]}))


if __name__ == "__main__":
    main()

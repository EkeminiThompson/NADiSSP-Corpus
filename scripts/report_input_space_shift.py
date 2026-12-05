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

    # The composite and per-dataset measurements use fixed corpus rows.
    # They are therefore one descriptive corpus measurement, NOT independent
    # measurements across the requested seeds.
    fixed_composite_mmd = _mmd(per_seed[0]) if per_seed else float("nan")

    composite_summary = {
        "n": 1,
        "mean": fixed_composite_mmd,
        "sd": None,
        "ci95_low": None,
        "ci95_high": None,
        "interpretation": (
            "Single descriptive measurement on the fixed corpus. "
            "Not a multi-seed uncertainty estimate."
        ),
    }

    # Summarise only the quantities that actually vary with the analysis seed:
    # the single-stressor counterfactual sample selection and augmentation.
    stressor_values = {}
    stressor_metrics = ("mmd", "w1_sinkhorn", "w1_1d_mean")

    for seed_report in per_seed:
        seed = seed_report["seed"]
        rows = seed_report["report"].get("per_stressor", [])

        for row in rows:
            key = (row["dataset"], row["stressor"])
            entry = stressor_values.setdefault(key, {})
            for metric in stressor_metrics:
                value = row.get(metric)
                if value is not None:
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(value):
                        entry.setdefault(metric, []).append({
                            "seed": seed,
                            "value": value,
                        })

    stressor_seed_summary = []
    for (dataset, stressor), metric_values in sorted(stressor_values.items()):
        item = {
            "dataset": dataset,
            "stressor": stressor,
            "method": "single_stressor_counterfactual",
            "metrics": {},
        }
        for metric, observations in metric_values.items():
            values = [x["value"] for x in observations]
            item["metrics"][metric] = {
                **summarise(values),
                "seed_values": observations,
                "interpretation": (
                    "Sensitivity to analysis seed, source-window sampling "
                    "and augmentation randomness; not independent field replicates."
                ),
            }
        stressor_seed_summary.append(item)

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
        "composite_mmd": composite_summary,
        "stressor_seed_sensitivity": stressor_seed_summary,
        "interpretation": {
            "composite": (
                "Fixed-corpus descriptive measurement; not a multi-seed estimate."
            ),
            "per_dataset": (
                "Fixed-corpus source-versus-target measurements; repeated "
                "across seeds and not independent replications."
            ),
            "per_stressor": (
                "Seed-sensitive single-stressor counterfactual estimates. "
                "Their variation describes analysis sensitivity, not Nigerian "
                "field variability."
            ),
        },
        "note": "Input-space only. Embedding-shift requires checkpoints and is not computed here.",
    }
    path = resolve_path(cfg, "results_dir") / "input_space_shift.json"
    dump(result, path)
    print(json.dumps({"wrote": str(path), "seeds": a.seeds, "composite_mmd": result["composite_mmd"]}))


if __name__ == "__main__":
    main()

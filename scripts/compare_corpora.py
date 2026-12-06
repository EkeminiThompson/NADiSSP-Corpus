#!/usr/bin/env python
"""Side-by-side comparison of the same paired contrasts across corpora (legacy / v7 / v7c).

Reads only aggregate.json files (and optional group_bootstrap.json files) produced by run_experiment.py /
analyse_group_bootstrap.py. Refuses incomplete experiments unless --allow-incomplete. Reports effect sizes
with across-seed 95% intervals and Holm-adjusted p (single-factor contrasts); never ranks corpora by score.

    python scripts/compare_corpora.py --aggregate legacy=exp1/aggregate.json --aggregate v7=exp2/aggregate.json \
        [--bootstrap v7:w3=boot/group_bootstrap.json] --out experiments/<new>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _boot  # noqa: F401

from src.experiment.provenance import write_checksums, write_json

SCOPES = ("overall", "target", "cmapss_target", "w3_target", "w3_simulated", "w3_real")
METRICS = ("auprc", "f1", "rul_rmse")
RULE4 = "full_vs_source_only_transformer"


def cell(agg, contrast, scope, metric):
    return agg["contrasts"].get(contrast, {}).get("results", {}).get(scope, {}).get(metric)


def fmt(c):
    if not c:
        return "n/a"
    star = "*" if c["ci95_low"] > 0 or c["ci95_high"] < 0 else ""
    holm = f", Holm p={c['p_holm']:.3f}" if "p_holm" in c and c["p_holm"] == c["p_holm"] else ""
    return f"{c['mean_diff']:+.3f} [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]{star}{holm}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aggregate", action="append", required=True, help="label=path/to/aggregate.json")
    ap.add_argument("--bootstrap", action="append", default=[], help="label:scope=path/to/group_bootstrap.json")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--allow-same-experiment", action="store_true", help="tests only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    aggs = {}
    for spec in a.aggregate:
        label, path = spec.split("=", 1)
        aggs[label] = json.loads(Path(path).read_text())
    fps = [g["experiment_fingerprint"] for g in aggs.values()]
    if len(set(fps)) != len(fps) and not a.allow_same_experiment:
        raise SystemExit("two labels point at the same experiment fingerprint")
    incomplete = {k: {v: m["seeds_incomplete"] for v, m in g["variants"].items() if m.get("seeds_incomplete")}
                  for k, g in aggs.items()}
    incomplete = {k: v for k, v in incomplete.items() if v}
    if incomplete and not a.allow_incomplete:
        raise SystemExit(f"incomplete experiments (use --allow-incomplete to report them as such): {incomplete}")
    boots = {}
    for spec in a.bootstrap:
        key, path = spec.split("=", 1)
        boots[key] = json.loads(Path(path).read_text())
    names = list(next(iter(aggs.values()))["contrasts"])
    table = {}
    for n in names:
        table[n] = {"single_factor": next(iter(aggs.values()))["contrasts"][n]["single_factor"], "scopes": {}}
        for sc in SCOPES:
            table[n]["scopes"][sc] = {m: {lab: cell(g, n, sc, m) for lab, g in aggs.items()} for m in METRICS}
    # rule 4 of docs/PREPROCESSING_CORRECTION_20261206.md: 3W target AUPRC, full vs source-only transformer
    rule = {}
    for lab, g in aggs.items():
        c = cell(g, RULE4, "w3_target", "auprc")
        across = bool(c) and (c["ci95_low"] > 0 or c["ci95_high"] < 0)
        b = boots.get(f"{lab}:w3")
        bres = b["contrasts"][RULE4]["results"]["auprc"] if b else None
        boot_ok = None if bres is None else bool(bres["ci95_low"] > 0 or bres["ci95_high"] < 0)
        rule[lab] = {"across_seed_ci_excludes_zero": across, "group_bootstrap_ci_excludes_zero": boot_ok,
                     "survives": (across and boot_ok) if boot_ok is not None else "undetermined: group bootstrap (3W only) not supplied",
                     "across_seed": c, "group_bootstrap_3w": bres}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    result = {"labels": list(aggs), "experiment_fingerprints": {k: g["experiment_fingerprint"] for k, g in aggs.items()},
              "corpus_fingerprints": {k: g["corpus_fingerprint"] for k, g in aggs.items()},
              "incomplete": incomplete, "rule4_3w_auprc": rule, "contrasts": table,
              "convention": "mean difference, positive favours treatment (RUL sign-flipped); * = across-seed 95% CI excludes zero"}
    write_json(result, out / "comparison.json")
    lines = []
    for metric in METRICS:
        lines += [f"## {metric}", "", "| contrast | scope | " + " | ".join(aggs) + " |", "|---|---|" + "---|" * len(aggs)]
        for n in names:
            for sc in ("target", "cmapss_target", "w3_target"):
                lines.append(f"| {n}{'' if table[n]['single_factor'] else ' (multi-factor)'} | {sc} | " +
                             " | ".join(fmt(table[n]["scopes"][sc][metric][lab]) for lab in aggs) + " |")
        lines.append("")
    (out / "comparison.md").write_text("\n".join(lines))
    write_checksums(out)
    print(json.dumps({k: v["survives"] for k, v in rule.items()}, indent=1))


if __name__ == "__main__":
    main()

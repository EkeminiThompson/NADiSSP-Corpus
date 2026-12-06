#!/usr/bin/env python
"""Test-set (group-resampling) uncertainty of seed-averaged paired contrasts, from saved predictions.

Across-seed intervals (aggregate.json) say how much training randomness moves an effect; they hold the
test assets fixed. Here the test assets/wells are resampled instead: each replicate draws groups with
replacement (within dataset), computes every seed's metric difference on the drawn rows and averages
over seeds. The two intervals answer different questions and are reported separately.
No model is trained or loaded.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import _boot  # noqa: F401
import numpy as np
from sklearn.metrics import average_precision_score

from src.config import ROOT
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.experiment.aggregate import CONTRASTS
from src.experiment.provenance import git_state, verify_checksums, write_checksums, write_json
from src.training.data import Bundle


def f1(y, pred):
    tp = np.sum(pred & y)
    denom = pred.sum() + y.sum()
    return float(2 * tp / denom) if denom else 0.0


def metrics(y, prob, pred, rul_true, rul_pred, has_rul):
    out = {"auprc": float(average_precision_score(y, prob)) if y.any() else np.nan, "f1": f1(y, pred)}
    out["rul_rmse"] = (float(np.sqrt(np.mean((rul_pred[has_rul] - rul_true[has_rul]) ** 2)))
                       if has_rul.any() else np.nan)
    return out


def bootstrap_summary(point, samples):
    """Summarise finite bootstrap draws; encode unsupported metrics as strict JSON nulls."""
    values = np.asarray(samples, dtype=float)
    finite = values[np.isfinite(values)]
    if not np.isfinite(point):
        return {
            "point": None, "ci95_low": None, "ci95_high": None,
            "valid_replicates": int(len(finite)), "total_replicates": int(len(values)),
            "status": "not_applicable",
        }
    if len(finite) == 0:
        return {
            "point": float(point), "ci95_low": None, "ci95_high": None,
            "valid_replicates": 0, "total_replicates": int(len(values)),
            "status": "insufficient_valid_replicates",
        }
    low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "point": float(point), "ci95_low": float(low), "ci95_high": float(high),
        "valid_replicates": int(len(finite)), "total_replicates": int(len(values)),
        "status": "ok",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--rng-seed", type=int, default=20261205)
    ap.add_argument("--dataset", default=None, choices=["cmapss", "w3"],
                    help="restrict to one dataset's simulated-target test rows (default: all datasets pooled)")
    a = ap.parse_args()
    exp, out = Path(a.experiment_dir), Path(a.output_dir)
    if (out / "group_bootstrap.json").exists():
        raise SystemExit(f"{out} already holds a result; choose a new --output-dir")
    if verify_checksums(exp):
        raise SystemExit("experiment directory fails checksum verification")
    manifest = json.loads((exp / "manifest.json").read_text())
    raw = load_corpus(a.processed_dir)
    bundle = Bundle(raw["corpus"], raw["meta"])
    if corpus_fingerprint(raw["corpus"], raw["meta"]) != manifest["corpus_fingerprint"]:
        raise SystemExit("corpus differs from the experiment's corpus")

    rows = bundle.idx("test", domain=1, datasets=[a.dataset] if a.dataset else None)
    y = bundle.fail[rows].numpy().astype(bool)
    rul_true = bundle.rul[rows].numpy()
    has_rul = bundle.has_rul[rows].numpy().astype(bool)
    keys = np.asarray([f"{bundle.dataset[i]}:{bundle.group[i]}" for i in rows])
    members = {k: np.flatnonzero(keys == k) for k in np.unique(keys)}
    by_dataset = {}
    for k in members:
        by_dataset.setdefault(k.split(":")[0], []).append(k)

    def load(variant, seed):
        record = json.loads((exp / "runs" / variant / f"seed{seed}.json").read_text())
        with gzip.open(exp / "predictions" / variant / f"seed{seed}.json.gz", "rt") as handle:
            p = json.load(handle)
        where = {r: i for i, r in enumerate(p["rows"])}
        sel = np.asarray([where[int(r)] for r in rows])
        prob = np.asarray(p["fail_prob"])[sel]
        return prob, prob >= record["threshold"], np.nan_to_num(np.asarray(p["rul"], dtype=float)[sel])

    seeds = manifest["seeds"]
    needed = {v for _, t, r, single, _ in CONTRASTS if single for v in (t, r)} | {"full_nadip", "source_only_transformer"}
    preds = {(v, s): load(v, s) for v in needed for s in seeds}

    rng = np.random.default_rng(a.rng_seed)
    draws = [np.concatenate([members[k] for names in by_dataset.values()
                             for k in rng.choice(names, size=len(names), replace=True)])
             for _ in range(a.replicates)]
    cache = {}

    def vals(variant, seed, d, idx):
        if (variant, seed, d) not in cache:
            prob, pred, rul = preds[(variant, seed)]
            cache[(variant, seed, d)] = metrics(y[idx], prob[idx], pred[idx], rul_true[idx], rul[idx], has_rul[idx])
        return cache[(variant, seed, d)]

    contrasts = [c for c in CONTRASTS if c[3] or c[0] == "full_vs_source_only_transformer"]
    everything = np.arange(len(rows))
    result = {}
    for name, treatment, reference, single, differs in contrasts:
        entry = {"treatment": treatment, "reference": reference, "single_factor": single, "results": {}}
        diffs = {m: [] for m in ("auprc", "f1", "rul_rmse")}
        for d, idx in enumerate([everything] + draws):
            for m in diffs:
                sign = -1.0 if m == "rul_rmse" else 1.0
                diffs[m].append(sign * np.mean([vals(treatment, s, d, idx)[m] - vals(reference, s, d, idx)[m]
                                                for s in seeds]))
        for m, values in diffs.items():
            entry["results"][m] = bootstrap_summary(values[0], values[1:])
        result[name] = entry
        print(name, {
            m: tuple(round(v[k], 4) if v[k] is not None else None
                     for k in ("point", "ci95_low", "ci95_high"))
            for m, v in entry["results"].items()
        }, flush=True)

    write_json({"scope": "simulated target domain, held-out test" + (f", {a.dataset} only" if a.dataset else ", all datasets pooled"), "n_rows": int(len(rows)),
                "n_groups": int(len(members)), "replicates": a.replicates, "rng_seed": a.rng_seed,
                "resampling": "groups within dataset, with replacement; statistic averaged over training seeds",
                "sign_convention": "positive favours treatment; not multiplicity-adjusted",
                "seeds": seeds, "experiment_fingerprint": manifest["experiment_fingerprint"],
                "corpus_fingerprint": manifest["corpus_fingerprint"], "git": git_state(ROOT),
                "contrasts": result}, out / "group_bootstrap.json")
    write_checksums(out)


if __name__ == "__main__":
    main()

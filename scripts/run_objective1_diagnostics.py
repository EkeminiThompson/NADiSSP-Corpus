#!/usr/bin/env python
"""Objective 1 diagnostics, persisted as JSON with provenance.

Part A (corpus only): per-dataset / per-channel / per-stressor shift over several diagnostic seeds,
controlled single-stressor counterfactuals, stressor co-occurrence, label prevalence and missingness.
Part B (needs trained checkpoints from scripts/run_experiment.py): representation shift and
domain-classifier diagnostics per training seed, source-only versus adapted.

The target domain is simulated stressor data derived from public benchmarks, not Nigerian telemetry.
AI4I (static rows) and ESPset (spectra) are not part of this temporal corpus; nothing temporal is built for them.
"""
from __future__ import annotations

import argparse
import collections
import copy
from pathlib import Path

import _boot  # noqa: F401
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, add_common_args, load_config, resolve_path
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.data.schema import DATASET_ID, STRESSORS
from src.evaluation.diagnostics import embedding_shift, input_space_report
from src.evaluation.stats import paired_comparison, summarise
from src.experiment.provenance import (environment, experiment_fingerprint, git_state, portable_config,
                                       write_checksums, write_json)
from src.training.data import Bundle, SPLITS
from src.training.runner import train_variant
from src.training.variants import VARIANTS

# (label, reference, adapted, what differs)
REPRESENTATION_PAIRS = (
    ("full_vs_source_only", "source_only_transformer", "full_nadip", "all framework components (descriptive)"),
    ("grl_isolated", "source_pretrained_transformer", "grl_only", "domain-adversarial alignment only"),
    ("simclr_isolated", "source_pretrained_transformer", "simclr_only", "SimCLR only"),
)


def corpus_summaries(bundle, meta) -> dict:
    prevalence, cooccurrence = [], {}
    for name in bundle.present_datasets():
        for domain, dname in ((0, "source"), (1, "target")):
            for split in SPLITS:
                rows = bundle.idx(split, domain, [name])
                if not len(rows):
                    continue
                prevalence.append({
                    "dataset": name, "domain": dname, "split": split, "windows": int(len(rows)),
                    "groups": int(len(np.unique(bundle.group[rows].astype(str)))),
                    "failure_prevalence": float(bundle.fail[rows].numpy().mean()),
                    "rul_available_fraction": float(bundle.has_rul[rows].numpy().mean()),
                    "label_available_fraction": float(bundle.label_avail[rows].mean()),
                    "event_class_counts": {str(k): int(v) for k, v in
                                           sorted(collections.Counter(bundle.c["event"][rows].astype(int)).items())},
                })
        rows = bundle.idx(domain=1, datasets=[name])
        flags = bundle.c["flags"][rows].astype(bool)
        combos = collections.Counter("+".join(s for s, on in zip(STRESSORS, f) if on) or "none" for f in flags)
        cooccurrence[name] = {
            "n_target_windows": int(len(rows)),
            "exact_combinations": dict(sorted(combos.items())),
            "mean_stressors_per_window": float(flags.sum(1).mean()),
        }
    missingness = {
        name: {
            "raw_missing_fraction_by_channel": info.get("raw_missing_fraction_by_channel") or None,
            "all_missing_series_count_by_channel": info.get("all_missing_series_count_by_channel") or None,
            "note": None if info.get("raw_missing_fraction_by_channel") else
                    "loader records no raw missingness for this dataset",
            "target_windows_with_simulated_gaps": int((bundle.n_gaps[bundle.idx(domain=1, datasets=[name])] > 0).sum()),
        }
        for name, info in meta["datasets"].items()
    }
    return {"label_prevalence": prevalence, "stressor_cooccurrence_all_splits": cooccurrence,
            "missingness": missingness,
            "not_in_temporal_corpus": {"ai4i": "static product rows; no temporal diagnostics",
                                       "espset": "frequency spectra; no temporal diagnostics"}}


def grouped_domain_accuracy(Z, domain, groups) -> float:
    """Balanced accuracy of a linear source/target probe; no asset (or augmented parent) spans two folds."""
    if len(np.unique(domain)) < 2 or len(np.unique(groups)) < 5:
        return float("nan")
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    return float(cross_val_score(probe, Z, domain, groups=groups, cv=GroupKFold(5), scoring="balanced_accuracy").mean())


def representation(trained, bundle, cfg, seed) -> dict:
    out = {}
    for scope in ["pooled"] + bundle.present_datasets():
        rows = bundle.idx("test", datasets=None if scope == "pooled" else [scope])
        z = trained.predict(bundle.X[rows], bundle.dataset[rows])["z"]
        domain = bundle.domain[rows]
        groups = np.asarray([f"{bundle.dataset[i]}:{bundle.group[i]}" for i in rows])
        res = embedding_shift(z, domain, cfg, seed=seed, tsne=False)
        res.pop("discriminator_accuracy", None)  # its folds are not group-disjoint
        res["domain_probe_balanced_accuracy"] = grouped_domain_accuracy(z, domain, groups)
        if trained.variant.use_grl:
            with torch.no_grad():
                device = next(trained.model.parameters()).device
                logit = trained.model.domain_disc(torch.from_numpy(z).to(device)).squeeze(-1).cpu().numpy()
            pred = logit > 0
            res["model_discriminator_balanced_accuracy"] = float(
                0.5 * (pred[domain == 1].mean() + (~pred[domain == 0]).mean()))
        out[scope] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--checkpoint-dir", default=None, help="checkpoints of a finished experiment (enables part B)")
    ap.add_argument("--experiment-dir", default=None, help="that experiment's result directory (enables part B)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    ap.add_argument("--skip-input-space", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    raw = load_corpus(Path(a.processed_dir) if a.processed_dir else resolve_path(cfg, "processed_dir"))
    meta, bundle = raw["meta"], Bundle(raw["corpus"], raw["meta"])
    fingerprint = corpus_fingerprint(raw["corpus"], meta)
    if fingerprint != meta.get("fingerprint"):
        raise SystemExit("corpus content does not match its recorded fingerprint")
    torch.set_num_threads(int(cfg["training"].get("cpu_threads", 0)) or torch.get_num_threads())
    out = Path(a.output_dir).resolve()
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds diagnostics; choose a new --output-dir")
    write_json({"corpus_fingerprint": fingerprint, "experiment_fingerprint": experiment_fingerprint(cfg, fingerprint),
                "git": git_state(ROOT), "environment": environment(), "config": portable_config(cfg),
                "seeds": a.seeds, "corpus_meta": meta}, out / "manifest.json")
    write_json(corpus_summaries(bundle, meta), out / "corpus_summaries.json")

    if not a.skip_input_space:
        reports = []
        for seed in a.seeds:
            c = copy.deepcopy(cfg)
            c["seed"] = seed
            rep = input_space_report(bundle, c, splits=("test",))
            write_json(rep, out / "input_space" / f"seed{seed}.json")
            reports.append(rep)
            print(f"input space seed {seed}: composite MMD {rep['composite']['mmd']:.6f}", flush=True)
        keys = ("mmd", "w1_sinkhorn", "w1_1d_mean")
        agg = {"note": "one fixed corpus. Composite, per-dataset and per-channel estimators use a fixed subsampling seed "
                       "(src/evaluation/diagnostics.py), so they are identical across seeds and their zero-width "
                       "intervals are NOT uncertainty estimates; only the single-stressor counterfactuals vary",
               "composite": {k: summarise([r["composite"][k] for r in reports]) for k in keys},
               "per_dataset": {d: {k: summarise([r["per_dataset"][d][k] for r in reports]) for k in keys}
                               for d in reports[0]["per_dataset"]},
               "per_channel": [{"dataset": row["dataset"], "channel": row["channel"], "role": row["role"],
                                **{k: summarise([r["per_channel"][i][k] for r in reports]) for k in keys}}
                               for i, row in enumerate(reports[0]["per_channel"])],
               "per_stressor": []}
        by = collections.defaultdict(list)
        for r in reports:
            for row in r["per_stressor"]:
                by[(row["dataset"], row["stressor"])].append(row)
        for (d, s), rows in sorted(by.items()):
            agg["per_stressor"].append({"dataset": d, "stressor": s, "channels": rows[0]["channels"],
                                        **{k: summarise([x[k] for x in rows]) for k in keys}})
        write_json(agg, out / "input_space_aggregate.json")

    if a.checkpoint_dir and a.experiment_dir:
        results = {label: {} for label, *_ in REPRESENTATION_PAIRS}
        cache = {}
        for seed in a.seeds:
            for label, ref, adapted, _ in REPRESENTATION_PAIRS:
                pair = {}
                for role, name in (("reference", ref), ("adapted", adapted)):
                    if (name, seed) not in cache:
                        # require a completed, recorded run: never train silently inside a diagnostic
                        if not (Path(a.experiment_dir) / "runs" / name / f"seed{seed}.json").exists():
                            raise SystemExit(f"no completed run for {name} seed {seed}")
                        messages = []
                        t = train_variant(portable_config(cfg), bundle, meta, VARIANTS[name], seed,
                                          ckpt_root=Path(a.checkpoint_dir).resolve(), log=messages.append)
                        if any(": done in" in m or "] epoch" in m for m in messages):
                            raise SystemExit(f"{name} seed {seed} had missing checkpoints and retrained")
                        cache[(name, seed)] = representation(t, bundle, cfg, seed)
                    pair[role] = cache[(name, seed)]
                results[label][seed] = pair
                write_json(pair, out / "representation" / label / f"seed{seed}.json")
            print(f"representation seed {seed} done", flush=True)
        agg = {}
        metrics = ("mmd", "w1_sinkhorn", "w1_1d_mean", "domain_probe_balanced_accuracy",
                   "model_discriminator_balanced_accuracy")
        for label, ref, adapted, differs in REPRESENTATION_PAIRS:
            entry = {"reference": ref, "adapted": adapted, "what_differs": differs, "scopes": {}}
            for scope in ["pooled"] + bundle.present_datasets():
                block = {}
                for m in metrics:
                    pre = [results[label][s]["reference"][scope].get(m, np.nan) for s in a.seeds]
                    post = [results[label][s]["adapted"][scope].get(m, np.nan) for s in a.seeds]
                    cell = {"reference": summarise(pre), "adapted": summarise(post)}
                    if np.isfinite(pre).all() and np.isfinite(post).all():
                        cell["paired_adapted_minus_reference"] = paired_comparison(post, pre)
                    if cell["reference"]["n"] or cell["adapted"]["n"]:
                        block[m] = cell
                entry["scopes"][scope] = block
            agg[label] = entry
        write_json(agg, out / "representation_aggregate.json")

    write_checksums(out)
    print(f"diagnostics written to {out}")


if __name__ == "__main__":
    main()

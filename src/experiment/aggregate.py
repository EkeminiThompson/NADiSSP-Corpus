"""Aggregate per-seed records: across-seed intervals, matched paired contrasts, effect sizes."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..evaluation.stats import paired_comparison, summarise

METRICS = ("auprc", "f1", "rul_rmse")
LOWER_IS_BETTER = {"rul_rmse"}

# (name, treatment, reference, single_factor, what differs)
CONTRASTS = (
    ("grl_removed_from_full", "full_nadip", "no_grl", True,
     "domain-adversarial alignment (binary and dataset discriminators behind the GRL)"),
    ("simclr_removed_from_full", "full_nadip", "no_simclr", True,
     "SimCLR: stage-2 pretraining and the stage-3 contrastive term"),
    ("weibull_removed_from_full", "full_nadip", "no_weibull", True,
     "Weibull-PH: survival loss, stage-4 fit and Weibull RUL read-out (linear head instead)"),
    ("xgboost_removed_from_full", "full_nadip", "no_xgb", True, "stage-5 XGBoost ensemble"),
    ("pretraining_removed_from_full", "full_nadip", "no_pretrain", True,
     "stage-1 source self-supervised pretraining (including the early lower-layer freeze it enables)"),
    ("w3_removed_from_training", "full_nadip", "no_3w_espset", True,
     "3W training and target rows (CMAPSS-only training; ESPset is not in this corpus)"),
    ("pretraining_added_to_source_only", "source_pretrained_transformer", "source_only_transformer", True,
     "stage-1 source self-supervised pretraining (including the early lower-layer freeze it enables)"),
    ("grl_added_to_pretrained", "grl_only", "source_pretrained_transformer", True,
     "domain-adversarial alignment (brings unlabelled target rows into stage 3)"),
    ("simclr_added_to_pretrained", "simclr_only", "source_pretrained_transformer", True,
     "SimCLR on unlabelled target rows"),
    ("weibull_added_to_grl", "grl_weibull", "grl_only", True, "Weibull-PH head"),
    ("full_vs_source_only_transformer", "full_nadip", "source_only_transformer", False,
     "all framework components at once"),
    ("full_vs_source_only_xgboost", "full_nadip", "source_only_xgboost", False,
     "model family and all framework components"),
    ("full_vs_source_only_lstm", "full_nadip", "source_only_lstm", False,
     "model family and all framework components"),
)


def scopes_of(test: Dict) -> Dict[str, Dict]:
    """Flatten the evaluation record into named scopes."""
    out = {"overall": test.get("overall", {})}
    for name, value in test.get("by_domain", {}).items():
        out[name] = value
    for dataset, domains in test.get("by_dataset_domain", {}).items():
        for domain, value in domains.items():
            out[f"{dataset}_{domain}"] = value
    for provenance, value in test.get("by_provenance", {}).items():
        out[f"w3_{provenance}"] = value
    return out


def _value(record: Dict, scope: str, metric: str) -> float:
    value = scopes_of(record["test"]).get(scope, {}).get(metric)
    return float("nan") if value is None else float(value)


def holm(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (NaNs stay NaN and do not count toward the family)."""
    adjusted = [float("nan")] * len(p_values)
    order = sorted((i for i, p in enumerate(p_values) if np.isfinite(p)), key=lambda i: p_values[i])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def aggregate_records(records: Dict[str, Dict[int, Dict]], seeds: List[int]) -> Dict:
    """`records[variant][seed]` -> aggregate. Incomplete seeds are listed, never dropped silently."""
    ok = {v: {s: r for s, r in by.items() if r.get("status") == "ok" and s in seeds} for v, by in records.items()}
    scopes = sorted({sc for by in ok.values() for r in by.values() for sc in scopes_of(r["test"])})
    out: Dict = {"seeds_requested": list(seeds), "variants": {}, "contrasts": {},
                 "sign_convention": "positive mean_diff favours the treatment (RUL RMSE differences are negated)",
                 "interval": "two-sided 95% t interval across training seeds; corpus and split are fixed"}
    for variant, by in records.items():
        done = ok[variant]
        entry = {
            "seeds_completed": sorted(done),
            "seeds_incomplete": {str(s): by.get(s, {}).get("status", "not_run") for s in seeds if s not in done},
            "metrics": {},
        }
        for scope in scopes:
            block = {m: summarise([_value(done[s], scope, m) for s in sorted(done)]) for m in METRICS}
            block = {m: v for m, v in block.items() if v["n"]}
            if block:
                entry["metrics"][scope] = block
        out["variants"][variant] = entry

    for name, treatment, reference, single, differs in CONTRASTS:
        if treatment not in ok or reference not in ok:
            continue
        common = sorted(set(ok[treatment]) & set(ok[reference]))
        entry = {"treatment": treatment, "reference": reference, "single_factor": single,
                 "what_differs": differs, "paired_seeds": common, "results": {}}
        for scope in scopes:
            block = {}
            for metric in METRICS:
                a = [_value(ok[treatment][s], scope, metric) for s in common]
                b = [_value(ok[reference][s], scope, metric) for s in common]
                if metric in LOWER_IS_BETTER:
                    a, b = [-x for x in a], [-x for x in b]
                if sum(np.isfinite(x) and np.isfinite(y) for x, y in zip(a, b)) >= 2:
                    block[metric] = paired_comparison(a, b)
            if block:
                entry["results"][scope] = block
        out["contrasts"][name] = entry

    # Holm correction over all single-factor contrasts, separately for each (scope, metric).
    singles = [n for n, e in out["contrasts"].items() if e["single_factor"]]
    for scope in scopes:
        for metric in METRICS:
            cells = [out["contrasts"][n]["results"].get(scope, {}).get(metric) for n in singles]
            adjusted = holm([c.get("p", float("nan")) if c else float("nan") for c in cells])
            for cell, p in zip(cells, adjusted):
                if cell:
                    cell["p_holm"] = p
    return out

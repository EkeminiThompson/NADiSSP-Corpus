"""Orchestration shared by the scripts: corpus, multi-seed runs, ablation tables, final evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import resolve_path
from .data import build_corpus, load_corpus
from .evaluation.metrics import evaluate, validation_threshold, validation_rows
from .evaluation.stats import paired_comparison, summarise
from .training.data import Bundle
from .training.runner import Trained, train_variant
from .training.variants import ABLATIONS, TABLE_4_3, VARIANTS
from .protocol import PROTOCOL_VERSION


def config_fingerprint(cfg: Dict, meta: Optional[Dict] = None) -> str:
    """Stable identifier so changed configs or corpus metadata cannot silently reuse old results."""
    payload = json.dumps({"protocol_version": PROTOCOL_VERSION, "config": cfg, "corpus_meta": meta},
                          sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def prepare(cfg: Dict, raw_dir: Optional[Path] = None) -> Dict:
    raw = Path(raw_dir) if raw_dir else resolve_path(cfg, "raw_dir")
    return build_corpus(cfg, raw, resolve_path(cfg, "processed_dir"))


def get_bundle(cfg: Dict):
    r = load_corpus(resolve_path(cfg, "processed_dir"))
    return Bundle(r["corpus"], r["meta"]), r["meta"]


def seeds_for(cfg: Dict, n: Optional[int] = None) -> List[int]:
    return [int(cfg["seed"]) + i for i in range(int(n or cfg["n_seeds"]))]


def run_one(cfg: Dict, bundle: Bundle, meta: Dict, variant_name: str, seed: int, force: bool = False, log=print,
            evaluate_test: bool = True) -> Dict:
    """Train one variant; test evaluation is optional and uses a separate result cache."""
    cache_name = "runs" if evaluate_test else "training_only"
    res_dir = resolve_path(cfg, "results_dir") / cache_name / variant_name
    path = res_dir / f"seed{seed}.json"
    fingerprint = config_fingerprint(cfg, meta)
    if path.exists() and not force:
        cached = json.load(open(path))
        if cached.get("config_fingerprint") == fingerprint:
            return cached
        log(f"[{variant_name}|seed {seed}] cached result has a different config fingerprint; recomputing")
    v = VARIANTS[variant_name]
    stage1_enabled = cfg["training"].get("stage1_industrial_pretrain", {}).get("enabled", False)
    if variant_name == "no_pretrain" and not cfg["model"].get("pretrained_init") and not stage1_enabled:
        rec = {"variant": variant_name, "seed": seed, "status": "not_applicable", "config_fingerprint": fingerprint,
               "reason": "Neither a compatible external checkpoint nor industrial self-supervised pretraining is configured; "
                         "the no_pretrain ablation would be identical to full_nadip."}
        dump(rec, path)
        return rec
    if v.datasets is not None:
        present = {n for n, m in meta.get("datasets", {}).items() if m.get("n_source", 0) > 0}
        if not (present & set(v.datasets)):
            rec = {"variant": variant_name, "seed": seed, "status": "not_applicable", "config_fingerprint": fingerprint,
                   "reason": f"none of this variant's datasets {list(v.datasets)} is present in the corpus "
                             f"(present: {sorted(present)})."}
            dump(rec, path)
            return rec
    t0 = time.time()
    t = train_variant(cfg, bundle, meta, v, seed, ckpt_root=resolve_path(cfg, "checkpoint_dir"), force=force, log=log)
    source_threshold = validation_threshold(t, bundle, source_only=True)
    target_threshold = validation_threshold(t, bundle, source_only=False, target_only=True)
    rec = {
        "variant": variant_name, "seed": seed, "status": "ok", "config_fingerprint": fingerprint,
        "evaluation_mode": "test" if evaluate_test else "training_only",
        "train_seconds": time.time() - t0, "info": t.info,
        "thresholds": {
            "primary_source_validation": float(source_threshold),
            "secondary_target_label_calibrated": float(target_threshold),
            "target_validation_fraction": float(cfg["data"].get("target_label_fraction", 0.0)),
            "n_source_validation_labels": int(len(validation_rows(bundle, source_only=True))),
            "n_target_validation_labels": int(len(validation_rows(bundle, target_only=True))),
        },
        "val": (evaluate(t, bundle, "val", threshold=source_threshold, bootstrap_reps=0)
                if not evaluate_test else evaluate(t, bundle, "val", threshold=source_threshold)["overall"]),
        "history_tail": {k: (h[-1] if h else None) for k, h in t.history.items()},
    }
    if evaluate_test:
        rec["test"] = evaluate(t, bundle, "test", threshold=source_threshold)
        rec["test_target_calibrated"] = evaluate(t, bundle, "test", threshold=target_threshold)
    dump(rec, path)
    return rec


def aggregate(runs: Dict[str, List[Dict]]) -> Dict:
    """Aggregate seed results and compare models separately on source and target domains."""
    metrics = ("auprc", "f1", "rul_rmse")
    datasets = ("cmapss", "ai4i", "w3", "espset")
    out: Dict = {"variants": {}, "paired": {}}
    for name, recs in runs.items():
        ok = [r for r in recs if r.get("status") == "ok"]
        if not ok:
            out["variants"][name] = {"status": recs[0].get("status", "missing"), "reason": recs[0].get("reason")}
            continue
        v: Dict = {"status": "ok", "n_seeds": len(ok)}
        for scope, getter in (("overall", lambda r: r["test"]["overall"]),
                              ("target", lambda r: r["test"]["by_domain"].get("target", {})),
                              ("source", lambda r: r["test"]["by_domain"].get("source", {}))):
            v[scope] = {m: summarise([getter(r).get(m, np.nan) for r in ok]) for m in metrics}
        v["by_dataset"] = {
            d: {m: summarise([r["test"]["by_dataset"].get(d, {}).get(m, np.nan) for r in ok]) for m in metrics}
            for d in datasets
        }
        v["by_dataset_domain"] = {
            d: {
                scope: {
                    m: summarise([
                        r["test"].get("by_dataset_domain", {}).get(d, {}).get(scope, {}).get(m, np.nan)
                        for r in ok
                    ]) for m in metrics
                } for scope in ("source", "target")
            } for d in datasets
        }

        calibrated = [r for r in ok if "test_target_calibrated" in r]
        if calibrated:
            v["target_calibrated"] = {
                "n_seeds": len(calibrated),
                "overall": {
                    m: summarise([r["test_target_calibrated"]["overall"].get(m, np.nan) for r in calibrated])
                    for m in metrics
                },
                "target": {
                    m: summarise([
                        r["test_target_calibrated"].get("by_domain", {}).get("target", {}).get(m, np.nan)
                        for r in calibrated
                    ]) for m in metrics
                },
                "source": {
                    m: summarise([
                        r["test_target_calibrated"].get("by_domain", {}).get("source", {}).get(m, np.nan)
                        for r in calibrated
                    ]) for m in metrics
                },
                "by_dataset": {
                    d: {
                        m: summarise([
                            r["test_target_calibrated"].get("by_dataset", {}).get(d, {}).get(m, np.nan)
                            for r in calibrated
                        ]) for m in metrics
                    } for d in datasets
                },
            }
        v["train_seconds_mean"] = float(np.mean([r["train_seconds"] for r in ok]))
        out["variants"][name] = v

    def by_seed(name, metric, scope):
        result = {}
        for r in runs.get(name, []):
            if r.get("status") != "ok":
                continue
            test = r["test"]
            values = test["overall"] if scope == "overall" else test.get("by_domain", {}).get(scope, {})
            result[r["seed"]] = values.get(metric, np.nan)
        return result

    for ref in ("full_nadip", "source_only_transformer"):
        for name in runs:
            if name == ref or ref not in runs:
                continue
            for metric in metrics:
                comparisons = {}
                for scope in ("overall", "target", "source"):
                    a, b = by_seed(ref, metric, scope), by_seed(name, metric, scope)
                    common = sorted(set(a) & set(b))
                    if len(common) >= 2:
                        comparisons[scope] = paired_comparison([a[s] for s in common], [b[s] for s in common])
                if comparisons:
                    entry = out["paired"].setdefault(f"{ref}_vs_{name}", {})
                    entry[metric] = comparisons.get("overall", {"note": "overall comparison unavailable"})
                    for scope in ("target", "source"):
                        if scope in comparisons:
                            entry.setdefault(scope, {})[metric] = comparisons[scope]
    return out


def markdown_table(agg: Dict, names: List[str], title: str, scope: str = "overall", protocol: str = "primary") -> str:
    def fmt(s):
        if not s or s.get("n", 0) == 0 or np.isnan(s.get("mean", np.nan)):
            return "n/a"
        return f"{s['mean']:.3f} ± {s['sd']:.3f}"

    lines = [f"### {title}", "", "| Variant | AUPRC | RUL RMSE (cycles) | F1 | seeds |", "|---|---|---|---|---|"]
    for n in names:
        v = agg["variants"].get(n)
        if not v or v.get("status") != "ok":
            status = v.get("status", "not run") if v else "not run"
            lines.append(f"| {n} | — | — | — | {status} |")
            continue
        selected = v if protocol == "primary" else v.get("target_calibrated", {})
        o = selected.get(scope, {})
        lines.append(f"| {n} | {fmt(o.get('auprc'))} | {fmt(o.get('rul_rmse'))} | {fmt(o.get('f1'))} | {selected.get('n_seeds', v['n_seeds'])} |")
    return "\n".join(lines) + "\n"



def aggregate_validation(runs: Dict[str, List[Dict]]) -> Dict:
    """Aggregate validation-only metrics across matched seeds; never reads held-out test results."""
    metrics = ("auprc", "f1", "rul_rmse")
    out: Dict = {"evaluation_mode": "validation_only", "variants": {}}
    for name, recs in runs.items():
        ok = [r for r in recs if r.get("status") == "ok" and r.get("evaluation_mode") == "training_only"]
        if not ok:
            first = recs[0] if recs else {}
            out["variants"][name] = {"status": first.get("status", "missing"), "reason": first.get("reason")}
            continue
        scopes = {
            m: summarise([r["val"].get("overall", {}).get(m, np.nan) for r in ok])
            for m in metrics
        }
        domains = sorted({d for r in ok for d in r["val"].get("by_domain", {})})
        by_domain = {
            d: {m: summarise([r["val"].get("by_domain", {}).get(d, {}).get(m, np.nan) for r in ok])
                for m in metrics}
            for d in domains
        }
        out["variants"][name] = {
            "status": "ok", "n_seeds": len(ok), "overall": scopes, "by_domain": by_domain,
            "train_seconds_mean": float(np.mean([r["train_seconds"] for r in ok])),
            "seeds": [int(r["seed"]) for r in ok],
        }
    return out


def validation_markdown_table(agg: Dict, names: List[str], title: str) -> str:
    def fmt(summary):
        if not summary or summary.get("n", 0) == 0 or not np.isfinite(summary.get("mean", np.nan)):
            return "n/a"
        sd = summary.get("sd", np.nan)
        return f"{summary['mean']:.3f} ± {sd:.3f}" if np.isfinite(sd) else f"{summary['mean']:.3f} (n=1)"

    lines = [f"### {title}", "", "| Variant | Validation AUPRC | Validation RUL RMSE | Validation F1 | seeds |",
             "|---|---:|---:|---:|---:|"]
    for name in names:
        item = agg["variants"].get(name, {})
        if item.get("status") != "ok":
            lines.append(f"| {name} | — | — | — | {item.get('status', 'not run')} |")
            continue
        overall = item.get("overall", {})
        lines.append(
            f"| {name} | {fmt(overall.get('auprc'))} | {fmt(overall.get('rul_rmse'))} | "
            f"{fmt(overall.get('f1'))} | {item.get('n_seeds', 0)} |"
        )
    return "\n".join(lines) + "\n"


def run_ablation(cfg: Dict, variants: Optional[List[str]] = None, n_seeds: Optional[int] = None,
                 force: bool = False, log=print, evaluate_test: bool = False) -> Dict:
    """Run matched-seed ablations; validation-only by default, test evaluation requires explicit opt-in."""
    bundle, meta = get_bundle(cfg)
    names = variants or sorted(set(TABLE_4_3 + ABLATIONS + ["source_only_lstm"]))
    if "full_nadip" not in names:
        names = ["full_nadip"] + names
    runs: Dict[str, List[Dict]] = {n: [] for n in names}
    for n in names:
        for s in seeds_for(cfg, n_seeds):
            log(f"=== {n} | seed {s}")
            runs[n].append(run_one(cfg, bundle, meta, n, s, force, log, evaluate_test=evaluate_test))
    res = resolve_path(cfg, "results_dir")
    if not evaluate_test:
        agg = aggregate_validation(runs)
        dump(agg, res / "validation_ablation_results.json")
        selected = [n for n in TABLE_4_3 + ABLATIONS + ["source_only_lstm"] if n in names]
        (res / "validation_ablation_tables.md").write_text(
            validation_markdown_table(agg, selected, "Validation-only ablation comparison")
        )
        return agg

    agg = aggregate(runs)
    dump(agg, res / "ablation_results.json")
    (res / "tables.md").write_text(
        markdown_table(agg, [n for n in TABLE_4_3 if n in names], "Table 4.3 analogue (all test rows)")
        + "\\n" + markdown_table(agg, [n for n in TABLE_4_3 if n in names], "Table 4.3 analogue (target domain only)", "target")
        + "\\n" + markdown_table(agg, ["full_nadip"] + [n for n in ABLATIONS if n in names], "Table 4.4 analogue (all test rows)")
        + "\\n" + markdown_table(agg, ["full_nadip"] + [n for n in ABLATIONS if n in names], "Table 4.4 analogue (target domain only)", "target")
        + "\\n" + markdown_table(agg, ["full_nadip"] + [n for n in ABLATIONS if n in names],
                                  "Target-calibrated threshold sensitivity (target domain)", "target",
                                  protocol="target_calibrated")
    )
    return agg

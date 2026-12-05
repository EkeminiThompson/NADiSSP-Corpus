#!/usr/bin/env python
"""Resumable paired-seed confirmatory evaluation of full NADIP vs source-only Transformer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))
from src.config import add_common_args, load_config, resolve_path
from src.data import load_corpus
from src.evaluation.metrics import evaluate, validation_threshold
from src.evaluation.stats import paired_comparison, summarise
from src.pipeline import config_fingerprint
from src.training.data import Bundle
from src.training.runner import train_variant
from src.training.variants import VARIANTS

VARIANTS_TO_COMPARE = ("full_nadip", "source_only_transformer")
METRICS = ("auprc", "f1", "rul_rmse")


def _read_json(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(value: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _metric(record: Dict, scope: str, metric: str) -> float:
    test = record.get("test", {})
    values = test.get("overall", {}) if scope == "overall" else test.get("by_domain", {}).get(scope, {})
    value = values.get(metric, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def aggregate_seed_records(records: Dict[str, List[Dict]], requested_seeds: Iterable[int]) -> Dict:
    """Aggregate matched seeds; positive paired effects are defined to favour full NADIP."""
    requested = [int(seed) for seed in requested_seeds]
    by_variant = {
        name: {int(r["seed"]): r for r in records.get(name, []) if r.get("status") == "ok"}
        for name in VARIANTS_TO_COMPARE
    }
    common = sorted(set(by_variant[VARIANTS_TO_COMPARE[0]]) & set(by_variant[VARIANTS_TO_COMPARE[1]]))
    aggregate = {
        "protocol": "paired_across_seed_confirmatory",
        "requested_seeds": requested,
        "n_requested": len(requested),
        "completed_seeds": common,
        "n_completed_paired": len(common),
        "ten_seed_confirmatory_complete": len(requested) == 10 and len(common) == 10,
        "variants": {},
        "paired_full_minus_source": {"overall": {}, "target": {}},
        "paired_effects_favouring_full_nadip": {"overall": {}, "target": {}},
        "interpretation": (
            "Across-seed intervals describe variation across matched training seeds. "
            "They are distinct from within-seed group-bootstrap intervals."
        ),
    }
    for name in VARIANTS_TO_COMPARE:
        aggregate["variants"][name] = {}
        for scope in ("overall", "target"):
            aggregate["variants"][name][scope] = {
                metric: summarise([_metric(by_variant[name][s], scope, metric) for s in sorted(by_variant[name])])
                for metric in METRICS
            }
        aggregate["variants"][name]["seeds"] = sorted(by_variant[name])
        aggregate["variants"][name]["n_completed"] = len(by_variant[name])

    for scope in ("overall", "target"):
        for metric in METRICS:
            full_values = [_metric(by_variant["full_nadip"][s], scope, metric) for s in common]
            source_values = [_metric(by_variant["source_only_transformer"][s], scope, metric) for s in common]
            aggregate["paired_full_minus_source"][scope][metric] = paired_comparison(full_values, source_values)
            if metric == "rul_rmse":
                # Lower RMSE is better, so source minus full is the positive-benefit convention.
                aggregate["paired_effects_favouring_full_nadip"][scope][metric] = paired_comparison(
                    source_values, full_values
                )
            else:
                aggregate["paired_effects_favouring_full_nadip"][scope][metric] = paired_comparison(
                    full_values, source_values
                )
    return aggregate


def _result_path(output_dir: Path, variant: str, seed: int) -> Path:
    return output_dir / variant / f"seed{seed}.json"


def _load_existing(path: Path, fingerprint: str):
    if not path.exists():
        return None
    record = _read_json(path)
    if record.get("config_fingerprint") != fingerprint:
        raise RuntimeError(
            f"Refusing to reuse or overwrite {path}: config/corpus fingerprint mismatch. "
            "Choose a new --output-dir to preserve the prior record."
        )
    return record if record.get("status") == "ok" else None


def _run_one(cfg: Dict, bundle: Bundle, meta: Dict, variant_name: str, seed: int,
             fingerprint: str, output_dir: Path) -> Dict:
    path = _result_path(output_dir, variant_name, seed)
    existing = _load_existing(path, fingerprint)
    if existing is not None:
        print(f"[{variant_name}|seed {seed}] completed result reused: {path}")
        return existing

    print(f"=== {variant_name} | seed {seed} ===")
    try:
        trained = train_variant(
            cfg, bundle, meta, VARIANTS[variant_name], seed,
            ckpt_root=resolve_path(cfg, "checkpoint_dir"), force=False, log=print,
        )
        threshold = validation_threshold(trained, bundle, source_only=True, target_only=False)
        result = evaluate(trained, bundle, "test", threshold=threshold, bootstrap_reps=0)
        record = {
            "variant": variant_name,
            "seed": int(seed),
            "status": "ok",
            "config_fingerprint": fingerprint,
            "corpus_fingerprint": meta.get("fingerprint"),
            "threshold_protocol": "frozen source-validation best-F1; target-test labels not used for selection",
            "threshold": float(threshold),
            "model_info": trained.info,
            "test": result,
        }
    except Exception as exc:
        record = {
            "variant": variant_name,
            "seed": int(seed),
            "status": "failed",
            "config_fingerprint": fingerprint,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_json(record, path)
        raise
    _write_json(record, path)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="explicit seed IDs; default is seed through seed+n_seeds-1 from config")
    parser.add_argument("--output-dir", default=None,
                        help="new result directory; defaults to <results_dir>/ten_seed_confirmatory")
    parser.add_argument("--status-only", action="store_true",
                        help="inspect existing per-seed outputs without training")
    parser.add_argument("--max-new-seeds", type=int, default=None,
                        help="limit this invocation to the first N seed IDs needing work")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    raw = load_corpus(resolve_path(cfg, "processed_dir"))
    bundle, meta = Bundle(raw["corpus"], raw["meta"]), raw["meta"]
    seeds = args.seeds if args.seeds is not None else [
        int(cfg["seed"]) + i for i in range(int(cfg["n_seeds"]))
    ]
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must not contain duplicates")
    if args.max_new_seeds is not None and args.max_new_seeds < 1:
        parser.error("--max-new-seeds must be >= 1")

    output_dir = Path(args.output_dir) if args.output_dir else (
        resolve_path(cfg, "results_dir") / "ten_seed_confirmatory"
    )
    if not output_dir.is_absolute():
        output_dir = Path(cfg["_root"]) / output_dir
    fingerprint = config_fingerprint(cfg, meta)
    records = {name: [] for name in VARIANTS_TO_COMPARE}
    pending_seeds = []

    for seed in seeds:
        seed_complete = True
        for variant in VARIANTS_TO_COMPARE:
            path = _result_path(output_dir, variant, seed)
            try:
                existing = _load_existing(path, fingerprint)
            except RuntimeError:
                raise
            if existing is None:
                seed_complete = False
            else:
                records[variant].append(existing)
        if not seed_complete:
            pending_seeds.append(seed)

    print(f"Corpus fingerprint: {meta.get('fingerprint')}")
    print(f"Config fingerprint: {fingerprint}")
    print(f"Output directory: {output_dir}")
    print(f"Requested seeds: {seeds}")
    print(f"Completed paired seeds: {len(seeds) - len(pending_seeds)}")
    print(f"Seeds needing work: {pending_seeds}")
    if args.status_only:
        for seed in seeds:
            statuses = []
            for variant in VARIANTS_TO_COMPARE:
                path = _result_path(output_dir, variant, seed)
                statuses.append(f"{variant}={'complete' if _load_existing(path, fingerprint) else 'missing'}")
            print(f"seed {seed}: " + "; ".join(statuses))
        return

    selected = pending_seeds[:args.max_new_seeds] if args.max_new_seeds else pending_seeds
    for seed in selected:
        for variant in VARIANTS_TO_COMPARE:
            if any(int(r["seed"]) == seed for r in records[variant]):
                continue
            record = _run_one(cfg, bundle, meta, variant, seed, fingerprint, output_dir)
            records[variant].append(record)
        _write_json(
            aggregate_seed_records(records, seeds),
            output_dir / "aggregate.partial.json",
        )

    # Reload all valid outputs, including seeds completed in earlier invocations.
    complete_records = {name: [] for name in VARIANTS_TO_COMPARE}
    for variant in VARIANTS_TO_COMPARE:
        for seed in seeds:
            record = _load_existing(_result_path(output_dir, variant, seed), fingerprint)
            if record is not None:
                complete_records[variant].append(record)
    aggregate = aggregate_seed_records(complete_records, seeds)
    _write_json(aggregate, output_dir / "aggregate.json")
    print(json.dumps({
        "n_requested": aggregate["n_requested"],
        "n_completed_paired": aggregate["n_completed_paired"],
        "ten_seed_confirmatory_complete": aggregate["ten_seed_confirmatory_complete"],
        "aggregate": str(output_dir / "aggregate.json"),
    }, indent=2))


if __name__ == "__main__":
    main()

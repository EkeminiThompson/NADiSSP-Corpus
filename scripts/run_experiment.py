#!/usr/bin/env python
"""Run, resume and aggregate a matched-seed experiment (all variants on one corpus and split).

Every (variant, seed) writes runs/<variant>/seed<k>.json. A completed record is reused only when its
experiment fingerprint (protocol + path-independent config + corpus content) matches; anything else is
refused, never overwritten. Failures are recorded with their traceback and the remaining runs continue.

    python scripts/run_experiment.py --config configs/dissertation_full.yaml \
        --processed-dir data/processed_candidate_v5 --output-dir experiments/<new-dir> \
        --checkpoint-dir checkpoints/<new-dir>
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.config import ROOT, add_common_args, load_config, resolve_path
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.evaluation.metrics import evaluate, validation_threshold
from src.experiment.aggregate import aggregate_records
from src.experiment.provenance import (environment, experiment_fingerprint, git_state, portable_config,
                                       sha256_file, write_checksums, write_json)
from src.protocol import PROTOCOL_VERSION
from src.training.data import Bundle
from src.training.runner import train_variant
from src.training.variants import VARIANTS

DEFAULT_VARIANTS = (
    "full_nadip", "no_grl", "no_simclr", "no_weibull", "no_xgb", "no_pretrain", "no_3w_espset",
    "grl_only", "simclr_only", "grl_weibull", "source_pretrained_transformer",
    "source_only_transformer", "source_only_xgboost", "source_only_lstm",
)


def parse_shard(value: str) -> tuple[int, int]:
    """Parse and validate a shard as a zero-based index and positive shard count."""
    try:
        parts = value.split("/")
        if len(parts) != 2:
            raise ValueError
        shard, n_shards = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shard must be written as i/n using integers") from exc
    if n_shards < 1:
        raise argparse.ArgumentTypeError("shard count n must be at least 1")
    if shard < 0 or shard >= n_shards:
        raise argparse.ArgumentTypeError("shard index i must satisfy 0 <= i < n")
    return shard, n_shards


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_record(path: Path, fingerprint: str):
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("experiment_fingerprint") != fingerprint:
        raise SystemExit(f"Refusing to reuse or overwrite {path}: it belongs to a different config/corpus. "
                         "Use a new --output-dir.")
    return record


def checkpoint_manifest(root: Path, variant: str, seed: int) -> list:
    base = root / variant / f"seed{seed}"
    if not base.exists():
        return []
    return [{"file": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in sorted(base.rglob("*"))
            if p.suffix in (".pt", ".joblib") and ".progress" not in p.name]


def save_predictions(trained, bundle, path: Path) -> None:
    """Held-out test outputs, so intervals and extra metrics can be recomputed without retraining."""
    rows = bundle.idx("test")
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])
    payload = {"rows": rows.tolist(),
               "fail_prob": [round(float(v), 6) for v in out["fail_prob"]],
               "rul": [round(float(v), 4) for v in out["rul"]]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as handle:
        handle.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def run_one(cfg, bundle, meta, variant_name, seed, ids, ckpt_root, out_dir, log) -> dict:
    variant = VARIANTS[variant_name]
    record = {"variant": variant_name, "seed": int(seed), "description": variant.description,
              **ids, "git": git_state(ROOT), "started_utc": now()}
    if variant.datasets is not None:
        present = {n for n, m in meta["datasets"].items() if m.get("n_source", 0) > 0}
        if not present & set(variant.datasets) or present <= set(variant.datasets):
            record.update(status="not_applicable",
                          reason=f"restricting to {list(variant.datasets)} does not change corpus {sorted(present)}")
            return record
    t0 = time.time()
    try:
        # path-free config => checkpoint identity is the same on every machine
        trained = train_variant(portable_config(cfg), bundle, meta, variant, seed, ckpt_root=ckpt_root, log=log)
        threshold = validation_threshold(trained, bundle, source_only=True)
        test = evaluate(trained, bundle, "test", threshold=threshold, bootstrap_reps=0)
        save_predictions(trained, bundle, out_dir / "predictions" / variant_name / f"seed{seed}.json.gz")
        record.update(status="ok", threshold=float(threshold),
                      threshold_protocol="source-validation best-F1, frozen before test",
                      test=test, model_info=trained.info, history=trained.history,
                      checkpoints=checkpoint_manifest(ckpt_root, variant_name, seed))
    except Exception as exc:  # recorded and reported; the process exits non-zero at the end
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    record.update(seconds=time.time() - t0, finished_utc=now())
    return record


def collect(out_dir: Path, variants, seeds, fingerprint):
    records = {v: {} for v in variants}
    for v in variants:
        for s in seeds:
            rec = read_record(out_dir / "runs" / v / f"seed{s}.json", fingerprint)
            if rec is not None:
                records[v][s] = rec
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--output-dir", required=False, help="new versioned result directory (required)")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    ap.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS), choices=sorted(VARIANTS))
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), help="i/n: run only every n-th (variant, seed) job, offset i")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many new runs")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="permit uncommitted source (smoke runs only)")
    a = ap.parse_args()
    shard, n_shards = a.shard
    if not a.output_dir:
        ap.error("--output-dir is required")
    if len(set(a.seeds)) != len(a.seeds):
        ap.error("--seeds must not contain duplicates")

    cfg = load_config(a.config, a.overrides)
    processed = Path(a.processed_dir) if a.processed_dir else resolve_path(cfg, "processed_dir")
    raw = load_corpus(processed)
    meta = raw["meta"]
    actual = corpus_fingerprint(raw["corpus"], meta)
    if meta.get("fingerprint") != actual:
        raise SystemExit(f"Corpus content does not match its recorded fingerprint ({actual} != {meta.get('fingerprint')})")
    bundle = Bundle(raw["corpus"], meta)
    fingerprint = experiment_fingerprint(cfg, actual)
    ids = {"experiment_fingerprint": fingerprint, "corpus_fingerprint": actual, "protocol_version": PROTOCOL_VERSION}
    out_dir = Path(a.output_dir).resolve()
    ckpt_root = Path(a.checkpoint_dir).resolve() if a.checkpoint_dir else resolve_path(cfg, "checkpoint_dir")

    jobs = [(v, s) for s in a.seeds for v in a.variants]
    existing = collect(out_dir, a.variants, a.seeds, fingerprint)
    if a.status_only:
        for v in a.variants:
            states = [f"{s}:{existing[v].get(s, {}).get('status', 'not_run')}" for s in a.seeds]
            print(f"{v:32s} " + " ".join(states))
        return

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["experiment_fingerprint"] != fingerprint:
            raise SystemExit(f"{out_dir} was created for a different config/corpus. Use a new --output-dir.")
    else:
        test_rows = bundle.idx("test")
        manifest = {
            **ids, "created_utc": now(), "git": git_state(ROOT), "environment": environment(),
            "config_file": a.config, "overrides": a.overrides, "config": portable_config(cfg),
            "seeds": a.seeds, "variants": a.variants,
            "split_rows": {k: int(len(bundle.idx(k))) for k in ("train", "val", "test")},
            "test_rows_sha256": __import__("hashlib").sha256(np.asarray(test_rows, np.int64).tobytes()).hexdigest(),
            "corpus_meta": meta,
        }
        write_json(manifest, manifest_path)

    if not a.aggregate_only:
        git = git_state(ROOT)
        if git["dirty"] and not a.allow_dirty:
            raise SystemExit("Uncommitted changes under src/, scripts/ or configs/: commit first so results "
                             "can be tied to a commit (or pass --allow-dirty for a smoke run).")
        new = 0
        for i, (v, s) in enumerate(jobs):
            if i % n_shards != shard:
                continue
            path = out_dir / "runs" / v / f"seed{s}.json"
            rec = read_record(path, fingerprint)
            if rec is not None and not (a.retry_failed and rec["status"] == "failed"):
                continue
            if a.max_runs is not None and new >= a.max_runs:
                break
            if rec is not None:  # keep the failed attempt
                path.rename(path.with_name(f"seed{s}.failed-{int(time.time())}.json"))
            print(f"=== {v} | seed {s}", flush=True)
            rec = run_one(cfg, bundle, meta, v, s, ids, ckpt_root, out_dir, log=lambda m: print(m, flush=True))
            write_json(rec, path)
            print(f"=== {v} | seed {s}: {rec['status']} {rec.get('seconds', 0):.0f}s {rec.get('error', '')}", flush=True)
            new += 1
        if n_shards > 1:
            return  # aggregate once, after all shards finish (--aggregate-only)

    records = collect(out_dir, a.variants, a.seeds, fingerprint)
    agg = {**ids, **aggregate_records(records, a.seeds), "generated_utc": now()}
    write_json(agg, out_dir / "aggregate.json")
    completion = {v: {str(s): records[v].get(s, {}).get("status", "not_run") for s in a.seeds} for v in a.variants}
    write_json(completion, out_dir / "seed_completion.json")
    write_checksums(out_dir)
    bad = [(v, s, st) for v, by in completion.items() for s, st in by.items() if st in ("failed", "not_run")]
    print(f"aggregate: {out_dir / 'aggregate.json'}; incomplete runs: {len(bad)}")
    if bad:
        for v, s, st in bad[:40]:
            print(f"  {v} seed {s}: {st}")
        sys.exit(1)


if __name__ == "__main__":
    main()

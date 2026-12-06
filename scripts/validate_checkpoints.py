#!/usr/bin/env python
"""Reload archived checkpoints and reproduce recorded test metrics.

For every run record of an experiment: (1) each checkpoint file is hashed against the record, (2) the full
variant is reloaded from the checkpoint directory (no stage may retrain: any new or modified file is an error),
(3) test metrics are recomputed with the recorded threshold protocol and compared with the record.

    python scripts/validate_checkpoints.py --config configs/reduced_cpu_ablation.yaml \
        --processed-dir <corpus> --experiment-dir experiments/<dir> --checkpoint-dir <restored dir> \
        --output-dir experiments/<new dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.config import add_common_args, load_config
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.evaluation.metrics import evaluate, validation_threshold
from src.experiment.provenance import experiment_fingerprint, portable_config, sha256_file, write_checksums, write_json
from src.training.data import Bundle
from src.training.runner import train_variant
from src.training.variants import VARIANTS

KEYS = ("auprc", "f1", "rul_rmse")


def tree_state(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    raw = load_corpus(Path(a.processed_dir))
    fp_corpus = corpus_fingerprint(raw["corpus"], raw["meta"])
    bundle = Bundle(raw["corpus"], raw["meta"])
    fp = experiment_fingerprint(cfg, fp_corpus)
    root = Path(a.checkpoint_dir)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=False)
    rows, t0 = [], time.time()
    recs = sorted(Path(a.experiment_dir, "runs").glob("*/seed*.json"))
    recs = [r for r in recs if "failed" not in r.name][: a.limit]
    for path in recs:
        rec = json.loads(path.read_text())
        row = {"variant": rec["variant"], "seed": rec["seed"], "status": rec["status"]}
        if rec["status"] != "ok":
            row["result"] = "not_applicable"; rows.append(row); continue
        if rec.get("experiment_fingerprint") != fp:
            row.update(result="fingerprint_mismatch"); rows.append(row); continue
        bad = [c["file"] for c in rec["checkpoints"]
               if not (root / c["file"]).exists() or sha256_file(root / c["file"]) != c["sha256"]]
        row["n_checkpoint_files"] = len(rec["checkpoints"])
        if bad:
            row.update(result="checkpoint_hash_mismatch", bad_files=bad); rows.append(row); continue
        before = tree_state(root)
        try:
            trained = train_variant(portable_config(cfg), bundle, raw["meta"], VARIANTS[rec["variant"]], rec["seed"],
                                    ckpt_root=root, log=lambda m: None)
            thr = validation_threshold(trained, bundle, source_only=True)
            test = evaluate(trained, bundle, "test", threshold=thr, bootstrap_reps=0)
        except Exception as exc:
            row.update(result="reload_failed", error=f"{type(exc).__name__}: {exc}"); rows.append(row); continue
        changed = sorted(k for k, v in tree_state(root).items() if before.get(k) != v)
        diffs = {}
        for scope, rs in (("overall", rec["test"]["overall"]), ):
            for k in KEYS:
                x, y = rs.get(k), test["overall"].get(k)
                if x is None or y is None or (isinstance(x, float) and np.isnan(x) and np.isnan(y)):
                    continue
                diffs[k] = float(abs(x - y))
        diffs["threshold"] = float(abs(rec["threshold"] - thr))
        worst = max(diffs.values()) if diffs else 0.0
        row.update(retrained_or_modified=changed, max_abs_diff=worst, diffs=diffs,
                   result="reproduced" if (not changed and worst <= a.tolerance) else
                   ("modified_checkpoints" if changed else "metric_discrepancy"))
        rows.append(row)
        print(f"{rec['variant']:32s} seed{rec['seed']} {row['result']} max|d|={worst:.2e}", flush=True)
    counts = {}
    for r in rows:
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    write_json({"experiment_dir": a.experiment_dir, "experiment_fingerprint": fp, "corpus_fingerprint": fp_corpus,
                "tolerance": a.tolerance, "counts": counts, "seconds": time.time() - t0, "rows": rows},
               out / "checkpoint_reproducibility.json")
    write_checksums(out)
    print(counts)
    sys.exit(0 if set(counts) <= {"reproduced", "not_applicable"} else 1)


if __name__ == "__main__":
    main()

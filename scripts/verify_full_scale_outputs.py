#!/usr/bin/env python3
"""Inventory and integrity check of a finished (or partial) run_experiment.py output.

Reads files only; reports observed facts, never computes or invents results. Checks:
manifest fingerprints, per-(variant, seed) run-record status, per-run checkpoint files
against the hashes stored in the record, and SHA256SUMS of the output directory (written
after aggregation). Writes FULL_SCALE_OUTPUT_INVENTORY.json into --experiment-dir.
Exit code 1 if anything expected is missing, failed or changed.

  python scripts/verify_full_scale_outputs.py --experiment-dir EXP --checkpoint-dir CKPT \
      [--expect-corpus d32870e9...] [--seeds 42 ... 51]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment.provenance import sha256_file, verify_checksums  # noqa: E402

DEFAULT_VARIANTS = (
    "full_nadip", "no_grl", "no_simclr", "no_weibull", "no_xgb", "no_pretrain", "no_3w_espset",
    "grl_only", "simclr_only", "grl_weibull", "source_pretrained_transformer",
    "source_only_transformer", "source_only_xgboost", "source_only_lstm",
)


def inventory(exp: Path, ckpt: Path, seeds, variants, expect_corpus=None):
    problems, runs = [], {}
    manifest = {}
    if (exp / "manifest.json").exists():
        manifest = json.loads((exp / "manifest.json").read_text())
    else:
        problems.append("manifest.json missing")
    fp = manifest.get("experiment_fingerprint")
    if expect_corpus and manifest.get("corpus_fingerprint") != expect_corpus:
        problems.append(f"corpus fingerprint {manifest.get('corpus_fingerprint')} != expected {expect_corpus}")
    counts = {}
    for v in variants:
        for s in seeds:
            key = f"{v}/seed{s}"
            path = exp / "runs" / v / f"seed{s}.json"
            if not path.exists():
                runs[key] = {"status": "not_run"}
            else:
                rec = json.loads(path.read_text())
                info = {"status": rec.get("status"), "seconds": rec.get("seconds")}
                if fp and rec.get("experiment_fingerprint") != fp:
                    info["status"] = "fingerprint_mismatch"
                    problems.append(f"{key}: record fingerprint differs from manifest")
                if rec.get("status") == "ok":
                    missing = bad = 0
                    for item in rec.get("checkpoints", []):
                        f = ckpt / item["file"]
                        if not f.exists():
                            missing += 1
                        elif sha256_file(f) != item["sha256"]:
                            bad += 1
                    info.update(checkpoints_missing=missing, checkpoints_changed=bad)
                    if missing or bad:
                        problems.append(f"{key}: {missing} checkpoint(s) missing, {bad} changed")
                elif rec.get("status") not in ("not_applicable",):
                    problems.append(f"{key}: status {rec.get('status')}")
                runs[key] = info
            counts[runs[key]["status"]] = counts.get(runs[key]["status"], 0) + 1
            if runs[key]["status"] == "not_run":
                problems.append(f"{key}: not run")
    if (exp / "SHA256SUMS").exists():
        problems += [f"SHA256SUMS {p}" for p in verify_checksums(exp)]
    else:
        problems.append("SHA256SUMS missing (written by the final aggregation step)")
    if not (exp / "aggregate.json").exists():
        problems.append("aggregate.json missing")
    return {"experiment_fingerprint": fp, "corpus_fingerprint": manifest.get("corpus_fingerprint"),
            "expected_runs": len(variants) * len(seeds), "status_counts": counts, "runs": runs,
            "problems": problems, "complete": not problems}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    ap.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    ap.add_argument("--expect-corpus", default=None)
    a = ap.parse_args()
    exp = Path(a.experiment_dir)
    inv = inventory(exp, Path(a.checkpoint_dir), a.seeds, a.variants, a.expect_corpus)
    (exp / "FULL_SCALE_OUTPUT_INVENTORY.json").write_text(json.dumps(inv, indent=2))
    print(f"expected {inv['expected_runs']} runs; observed status counts: {inv['status_counts']}")
    for p in inv["problems"][:60]:
        print("  PROBLEM:", p)
    print("COMPLETE" if inv["complete"] else f"INCOMPLETE ({len(inv['problems'])} problem(s))")
    sys.exit(0 if inv["complete"] else 1)


if __name__ == "__main__":
    main()

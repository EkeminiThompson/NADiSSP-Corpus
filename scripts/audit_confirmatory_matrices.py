#!/usr/bin/env python3
"""Read-only audit of corrected v7/v7c confirmatory experiment matrices.

This script never launches training, retries jobs, changes checkpoints, or edits
run records. It verifies the expected 14 x 10 design against manifests, per-seed
records, saved test predictions, and (when supplied) checkpoint files/hashes.

Example:
  python scripts/audit_confirmatory_matrices.py \
    --v7-dir /persistent/nadip_v7_confirmatory_20261206 \
    --v7c-dir /persistent/nadip_v7c_sensitivity_20261206 \
    --v7-checkpoints /persistent/nadip_v7_confirmatory_checkpoints_20261206 \
    --v7c-checkpoints /persistent/nadip_v7c_sensitivity_checkpoints_20261206
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

VARIANTS = [
    "full_nadip", "no_grl", "no_simclr", "no_weibull", "no_xgb",
    "no_pretrain", "no_3w_espset", "grl_only", "simclr_only",
    "grl_weibull", "source_pretrained_transformer",
    "source_only_transformer", "source_only_xgboost", "source_only_lstm",
]
SEEDS = list(range(42, 52))
FINGERPRINTS = {
    "v7": "d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f",
    "v7c": "1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb",
}
TERMINAL = {"ok", "failed", "not_applicable"}


def read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(value, dict):
        return None, "json_root_not_object"
    return value, None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit_predictions(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"ok": False, "reason": "missing"}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "reason": f"unreadable: {exc}"}
    rows = payload.get("rows")
    fail_prob = payload.get("fail_prob")
    rul = payload.get("rul")
    if not all(isinstance(x, list) for x in (rows, fail_prob, rul)):
        return {"ok": False, "reason": "required arrays missing"}
    n = len(rows)
    if len(set(rows)) != n or len(fail_prob) != n or len(rul) != n:
        return {"ok": False, "reason": "row uniqueness or prediction lengths invalid"}
    return {"ok": True, "rows": n}


def audit_checkpoints(entries: Any, checkpoint_root: Path | None) -> dict[str, Any]:
    if not isinstance(entries, list) or not entries:
        return {"declared": 0, "verified": 0, "ok": False, "reason": "no checkpoint entries"}
    if checkpoint_root is None:
        return {"declared": len(entries), "verified": 0, "ok": None,
                "reason": "checkpoint root not supplied; hashes not checked"}
    verified, errors = 0, []
    for item in entries:
        if not isinstance(item, dict) or not item.get("file") or not item.get("sha256"):
            errors.append("malformed checkpoint entry")
            continue
        root = checkpoint_root.resolve()
        relative = Path(str(item["file"]))
        path = (root / relative).resolve()
        if relative.is_absolute() or (path != root and root not in path.parents):
            errors.append(f"unsafe checkpoint path: {item['file']}")
            continue
        if not path.is_file():
            errors.append(f"missing: {item['file']}")
            continue
        actual = sha256(path)
        if actual != item["sha256"]:
            errors.append(f"sha256 mismatch: {item['file']}")
            continue
        if item.get("bytes") is not None and path.stat().st_size != int(item["bytes"]):
            errors.append(f"size mismatch: {item['file']}")
            continue
        verified += 1
    return {"declared": len(entries), "verified": verified, "ok": not errors, "errors": errors}


def audit_matrix(name: str, output_root: Path, checkpoint_root: Path | None) -> dict[str, Any]:
    expected_fp = FINGERPRINTS[name]
    manifest, manifest_error = read_json(output_root / "manifest.json")
    result: dict[str, Any] = {
        "name": name, "output_dir": str(output_root),
        "expected_runs": len(VARIANTS) * len(SEEDS),
        "manifest_ok": False, "manifest_error": manifest_error,
        "corpus_fingerprint": None, "records": 0, "ok_runs": 0,
        "failed_runs": 0, "not_applicable_runs": 0, "not_run": 0,
        "prediction_files_ok": 0, "checkpoint_files_verified": 0,
        "record_issues": [], "complete": False,
    }
    if manifest is None:
        result["record_issues"].append("manifest.json unavailable; no run records audited")
        return result

    result["corpus_fingerprint"] = manifest.get("corpus_fingerprint")
    requested_variants = manifest.get("variants")
    requested_seeds = manifest.get("seeds")
    fp_ok = manifest.get("corpus_fingerprint") == expected_fp
    design_ok = set(requested_variants or []) == set(VARIANTS) and set(requested_seeds or []) == set(SEEDS)
    result["manifest_ok"] = bool(fp_ok and design_ok)
    if not fp_ok:
        result["record_issues"].append("manifest corpus fingerprint does not match the canonical " + name + " fingerprint")
    if not design_ok:
        result["record_issues"].append("manifest does not declare exactly the 14 variants and seeds 42-51")

    all_ok = True
    checkpoint_verified_all = checkpoint_root is not None
    for variant in VARIANTS:
        for seed in SEEDS:
            record_path = output_root / "runs" / variant / f"seed{seed}.json"
            record, error = read_json(record_path)
            if record is None:
                result["not_run"] += 1
                result["record_issues"].append(f"{variant}/seed{seed}: {error}")
                all_ok = False
                continue
            result["records"] += 1
            try:
                recorded_seed = int(record.get("seed", -1))
            except (TypeError, ValueError):
                recorded_seed = -1
            if record.get("variant") != variant or recorded_seed != seed:
                result["record_issues"].append(f"{variant}/seed{seed}: record identity mismatch")
                all_ok = False
            if record.get("corpus_fingerprint") != expected_fp:
                result["record_issues"].append(f"{variant}/seed{seed}: corpus fingerprint mismatch")
                all_ok = False
            status = record.get("status")
            if status == "ok":
                result["ok_runs"] += 1
                pred = audit_predictions(output_root / "predictions" / variant / f"seed{seed}.json.gz")
                if pred["ok"]:
                    result["prediction_files_ok"] += 1
                else:
                    result["record_issues"].append(f"{variant}/seed{seed}: prediction {pred['reason']}")
                    all_ok = False
                ck = audit_checkpoints(record.get("checkpoints"), checkpoint_root)
                result["checkpoint_files_verified"] += ck["verified"]
                if ck["ok"] is False:
                    result["record_issues"].extend(f"{variant}/seed{seed}: {e}" for e in ck.get("errors", [ck.get("reason")]))
                    all_ok = False
                if ck["ok"] is None:
                    checkpoint_verified_all = False
            elif status == "failed":
                result["failed_runs"] += 1
                all_ok = False
                if not record.get("error"):
                    result["record_issues"].append(f"{variant}/seed{seed}: failed record has no error")
            elif status == "not_applicable":
                result["not_applicable_runs"] += 1
                all_ok = False
                if not record.get("reason"):
                    result["record_issues"].append(f"{variant}/seed{seed}: not_applicable has no reason")
            else:
                result["record_issues"].append(f"{variant}/seed{seed}: unknown status {status!r}")
                all_ok = False

    completion, completion_error = read_json(output_root / "seed_completion.json")
    if completion is None:
        result["record_issues"].append(f"seed_completion.json {completion_error}")
        all_ok = False
    else:
        for variant in VARIANTS:
            for seed in SEEDS:
                saved = completion.get(variant, {}).get(str(seed), "not_run")
                record, _ = read_json(output_root / "runs" / variant / f"seed{seed}.json")
                actual = record.get("status", "not_run") if record else "not_run"
                if saved != actual:
                    result["record_issues"].append(f"{variant}/seed{seed}: seed_completion says {saved}, record says {actual}")
                    all_ok = False

    result["checkpoint_integrity_verified"] = checkpoint_verified_all and result["checkpoint_files_verified"] > 0
    result["complete"] = bool(
        result["manifest_ok"] and all_ok and
        result["ok_runs"] == result["expected_runs"] and
        result["prediction_files_ok"] == result["expected_runs"] and
        result["not_run"] == 0 and result["failed_runs"] == 0 and
        result["not_applicable_runs"] == 0 and
        result["checkpoint_integrity_verified"]
    )
    return result


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Corrected v7/v7c confirmatory matrix audit", "",
        f"- Generated (UTC): {report['generated_utc']}",
        "- Mode: read-only; no training, retries, or checkpoint changes",
        "- Planned design: 14 variants × 10 seeds = 140 runs per corpus", "",
        "| Matrix | Records | OK | Failed | Not applicable | Not run | Predictions valid | Checkpoints verified | Complete |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ("v7", "v7c"):
        m = report["matrices"][name]
        lines.append(
            f"| {name} | {m['records']} | {m['ok_runs']} | {m['failed_runs']} | "
            f"{m['not_applicable_runs']} | {m['not_run']} | {m['prediction_files_ok']} | "
            f"{m['checkpoint_files_verified']} | {'YES' if m['complete'] else 'NO'} |"
        )
    for name in ("v7", "v7c"):
        m = report["matrices"][name]
        lines += ["", f"## {name} details", "", f"- Manifest valid: {m['manifest_ok']}",
                  f"- Corpus fingerprint: {m['corpus_fingerprint']}",
                  f"- Checkpoint integrity verified: {m['checkpoint_integrity_verified']}",
                  "- Issues:"]
        lines.extend(f"  - {issue}" for issue in m["record_issues"][:100])
        if not m["record_issues"]:
            lines.append("  - None")
    lines += ["", "A matrix is marked complete only when all 140 runs are successful, predictions are present,",
              "seed_completion agrees with run records, and all checkpoint files/hashes are verified.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v7-dir", type=Path, required=True)
    parser.add_argument("--v7c-dir", type=Path, required=True)
    parser.add_argument("--v7-checkpoints", type=Path)
    parser.add_argument("--v7c-checkpoints", type=Path)
    parser.add_argument("--report-dir", type=Path, default=Path("results/confirmatory_matrix_audit"))
    args = parser.parse_args()

    report = {
        "generated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "matrices": {
            "v7": audit_matrix("v7", args.v7_dir, args.v7_checkpoints),
            "v7c": audit_matrix("v7c", args.v7c_dir, args.v7c_checkpoints),
        },
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "latest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.report_dir / "latest.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"\nSaved: {args.report_dir / 'latest.json'}")
    print(f"Saved: {args.report_dir / 'latest.md'}")
    return 0 if all(report["matrices"][name]["complete"] for name in ("v7", "v7c")) else 1


if __name__ == "__main__":
    raise SystemExit(main())

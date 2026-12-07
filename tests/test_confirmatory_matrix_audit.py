from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_confirmatory_matrices import (
    FINGERPRINTS,
    SEEDS,
    VARIANTS,
    audit_checkpoints,
    audit_matrix,
    audit_predictions,
)


def test_prediction_audit_checks_aligned_unique_rows(tmp_path):
    good = tmp_path / "good.json.gz"
    with gzip.open(good, "wt", encoding="utf-8") as handle:
        json.dump({"rows": [1, 2], "fail_prob": [0.1, 0.2], "rul": [4.0, 3.0]}, handle)
    assert audit_predictions(good) == {"ok": True, "rows": 2}

    bad = tmp_path / "bad.json.gz"
    with gzip.open(bad, "wt", encoding="utf-8") as handle:
        json.dump({"rows": [1, 1], "fail_prob": [0.1], "rul": [4.0, 3.0]}, handle)
    assert audit_predictions(bad)["ok"] is False


def test_checkpoint_audit_verifies_hash_and_size(tmp_path):
    checkpoint = tmp_path / "full_nadip" / "seed42" / "stage.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint-bytes")
    import hashlib

    entry = {
        "file": "full_nadip/seed42/stage.pt",
        "sha256": hashlib.sha256(b"checkpoint-bytes").hexdigest(),
        "bytes": len(b"checkpoint-bytes"),
    }
    result = audit_checkpoints([entry], tmp_path)
    assert result["ok"] is True
    assert result["verified"] == 1

    entry["sha256"] = "0" * 64
    assert audit_checkpoints([entry], tmp_path)["ok"] is False


def test_matrix_audit_reports_missing_runs_without_claiming_completion(tmp_path):
    out = tmp_path / "v7"
    out.mkdir()
    manifest = {
        "corpus_fingerprint": FINGERPRINTS["v7"],
        "variants": VARIANTS,
        "seeds": SEEDS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = audit_matrix("v7", out, None)
    assert result["manifest_ok"] is True
    assert result["records"] == 0
    assert result["not_run"] == 140
    assert result["complete"] is False


def test_checkpoint_audit_rejects_paths_outside_root(tmp_path):
    outside = tmp_path.parent / "outside-checkpoint.pt"
    outside.write_bytes(b"not inside root")
    import hashlib

    entry = {
        "file": "../outside-checkpoint.pt",
        "sha256": hashlib.sha256(b"not inside root").hexdigest(),
        "bytes": len(b"not inside root"),
    }
    result = audit_checkpoints([entry], tmp_path)
    assert result["ok"] is False
    assert "unsafe checkpoint path" in result["errors"][0]

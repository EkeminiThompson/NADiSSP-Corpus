import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prune_progress_checkpoints as prune  # noqa: E402
import verify_full_scale_outputs as verify  # noqa: E402
from src.experiment.provenance import sha256_file, write_checksums  # noqa: E402


def _make(tmp_path, status="ok"):
    exp, ck = tmp_path / "exp", tmp_path / "ck"
    d = ck / "full_nadip" / "seed42" / "abc"
    d.mkdir(parents=True)
    final = d / "stage1.pt"
    final.write_bytes(b"final")
    (d / "stage1.pt.sha256").write_text(sha256_file(final) + "\n")
    (d / "stage1.progress.pt").write_bytes(b"progress")
    (d / "stage1.progress.pt.sha256").write_text("x\n")
    (exp / "runs" / "full_nadip").mkdir(parents=True)
    rec = {"status": status, "experiment_fingerprint": "fp",
           "checkpoints": [{"file": "full_nadip/seed42/abc/stage1.pt", "sha256": sha256_file(final)}]}
    (exp / "runs" / "full_nadip" / "seed42.json").write_text(json.dumps(rec))
    (exp / "manifest.json").write_text(json.dumps({"experiment_fingerprint": "fp", "corpus_fingerprint": "c"}))
    (exp / "aggregate.json").write_text("{}")
    write_checksums(exp)
    return exp, ck, d


def test_prune_only_completed_runs(tmp_path):
    exp, ck, d = _make(tmp_path)
    deletable, kept = prune.plan(exp, ck)
    assert [p.name for p, _ in deletable] == ["stage1.progress.pt"] and not kept
    exp2, ck2, _ = _make(tmp_path / "b", status="failed")
    deletable, kept = prune.plan(exp2, ck2)
    assert not deletable and kept


def test_prune_refuses_corrupt_final(tmp_path):
    exp, ck, d = _make(tmp_path)
    (d / "stage1.pt").write_bytes(b"corrupt")
    deletable, kept = prune.plan(exp, ck)
    assert not deletable and "sha256" in kept[0][1]


def test_verify_reports_missing_and_changed(tmp_path):
    exp, ck, d = _make(tmp_path)
    inv = verify.inventory(exp, ck, [42], ["full_nadip"], "c")
    assert inv["complete"] and inv["status_counts"] == {"ok": 1}
    inv = verify.inventory(exp, ck, [42, 43], ["full_nadip"], "c")
    assert not inv["complete"] and inv["runs"]["full_nadip/seed43"]["status"] == "not_run"
    (d / "stage1.pt").write_bytes(b"changed")
    assert any("changed" in p for p in verify.inventory(exp, ck, [42], ["full_nadip"])["problems"])
    assert any("corpus" in p for p in verify.inventory(exp, ck, [42], ["full_nadip"], "other")["problems"])


@pytest.mark.parametrize("s", ["prune_progress_checkpoints.py", "verify_full_scale_outputs.py"])
def test_help(s):
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / s), "--help"], capture_output=True).returncode == 0

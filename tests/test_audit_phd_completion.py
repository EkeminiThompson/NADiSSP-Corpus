"""Tests for the PhD completion audit script (no training, no data mutation)."""
from pathlib import Path
import json
import subprocess
import sys


def test_audit_script_runs_and_writes_reports(tmp_path, monkeypatch):
    r = subprocess.run(
        [sys.executable, "scripts/audit_phd_completion.py"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True,
    )
    assert r.returncode in (0, 1)
    root = Path(__file__).resolve().parents[1]
    j = root / "reports" / "phd_completion_audit.json"
    assert j.exists()
    data = json.loads(j.read_text())
    assert "counts" in data
    assert data["counts"]["FAIL"] >= 1
    ids = {c["id"]: c["result"] for c in data["checks"]}
    assert ids.get("O3-02") == "FAIL"

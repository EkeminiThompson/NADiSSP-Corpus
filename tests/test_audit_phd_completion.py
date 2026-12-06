"""Isolated tests for the PhD completion audit.

Tests use temporary directories and never overwrite committed reports.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Import the module under test without running main
sys.path.insert(0, str(ROOT / "scripts"))
import audit_phd_completion as audit  # noqa: E402


def _minimal_repo(tmp: Path, *, with_bootstrap: bool = False, with_corpus: bool = False) -> Path:
    """Create a tiny fake repository tree for isolated checks."""
    (tmp / "src/data").mkdir(parents=True)
    (tmp / "src/evaluation").mkdir(parents=True)
    (tmp / "src/training").mkdir(parents=True)
    (tmp / "src/models").mkdir(parents=True)
    (tmp / "configs").mkdir()
    (tmp / "results").mkdir()
    (tmp / "src/data/corpus.py").write_text(
        "def build_corpus():\n    from .augmentation import NigerianAugmentor\n    domain = 1\n"
    )
    (tmp / "src/data/schema.py").write_text("N_CHANNELS = 41\n")
    (tmp / "src/data/sampling.py").write_text(
        "def assign_splits(groups, rng):\n    uniq = set(groups)\n    return [0] * len(groups)\n"
    )
    (tmp / "src/evaluation/diagnostics.py").write_text(
        "def mmd(a, b): return 0\ndef sinkhorn_w1(a, b): return 0\ndef w1_per_dim(a, b): return 0\n"
    )
    (tmp / "src/models/nadip.py").write_text("class NADIP:\n    pass\n")
    (tmp / "src/training/runner.py").write_text(
        "def train_variant():\n    stage1 = 'industrial'\n    return stage1\n"
    )
    (tmp / "configs/nadip.yaml").write_text(
        "n_seeds: 10\nd_model: 192\nnum_layers: 12\ndeployment_capex_musd: 0.0\n"
    )
    metrics = "def best_f1_threshold(y, p): return 0.5\ndef evaluate(trained, bundle, split='test'):\n    rows_val = []\n"
    if with_bootstrap:
        metrics += "\ndef cluster_bootstrap_ci(): pass\n"
        (tmp / "scripts").mkdir()
        (tmp / "scripts/analyse_group_bootstrap.py").write_text(
            "rng.choice(names, size=len(names), replace=True)\\n"
            "vals(treatment, s, d, idx)\\n"
            "vals(reference, s, d, idx)\\n"
        )
    (tmp / "src/evaluation/metrics.py").write_text(metrics)
    (tmp / "src/evaluation/stats.py").write_text("def summarise(v): return {}\ndef paired_comparison(a, b): return {}\n")
    (tmp / "src/evaluation/deployment.py").write_text(
        "def packet_loss_curve(): pass\ndef simulate_outage(): pass\ndef ewc_fisher(): pass\ndef export_onnx(): pass\n"
    )
    (tmp / "src/evaluation/economic.py").write_text("deployment_capex = 0\n")
    if with_corpus:
        (tmp / "data/processed").mkdir(parents=True)
        (tmp / "data/processed/corpus.npz").write_text("fake")
    return tmp


def test_collect_on_clean_fixture_flags_missing_bootstrap(tmp_path):
    repo = _minimal_repo(tmp_path / "repo", with_bootstrap=False)
    checks = audit.collect(repo)
    by_id = {c.id: c.result for c in checks}
    # Fixture has no bootstrap and is not a git repo with the feature branch,
    # so the check cannot confirm the feature-branch implementation.
    assert by_id["O3-02"] in ("FAIL", "WARNING")
    assert by_id["O1-05"] == "NOT VERIFIABLE"  # no corpus
    assert by_id["O1-02"] == "PASS"


def test_collect_with_bootstrap_and_corpus(tmp_path):
    repo = _minimal_repo(tmp_path / "repo", with_bootstrap=True, with_corpus=True)
    checks = audit.collect(repo)
    by_id = {c.id: c.result for c in checks}
    assert by_id["O3-02"] == "PASS"
    assert by_id["O1-05"] == "PASS"


def test_missing_required_files_fail(tmp_path):
    repo = tmp_path / "empty"
    repo.mkdir()
    checks = audit.collect(repo)
    by_id = {c.id: c.result for c in checks}
    assert by_id["O1-01"] == "FAIL"
    assert by_id["O2-01"] == "FAIL"


def test_reports_are_consistent_and_csv_has_every_check(tmp_path):
    repo = _minimal_repo(tmp_path / "repo")
    out = tmp_path / "out"
    checks = audit.collect(repo)
    counts = audit.write_reports(checks, out, repo)
    # JSON
    data = json.loads((out / "phd_completion_audit.json").read_text())
    assert data["n_checks"] == len(checks)
    assert data["counts"] == counts
    assert len(data["checks"]) == len(checks)
    # CSV
    with open(out / "phd_completion_findings.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(checks)
    assert {r["id"] for r in rows} == {c.id for c in checks}
    # MD mentions the FAIL count
    md = (out / "phd_completion_audit.md").read_text()
    assert f"| FAIL | {counts['FAIL']} |" in md


def test_cli_exit_nonzero_on_fail_and_does_not_touch_committed_reports(tmp_path):
    repo = _minimal_repo(tmp_path / "repo")
    out = tmp_path / "out"
    # committed reports must remain unchanged
    committed = ROOT / "reports" / "phd_completion_audit.json"
    before = committed.read_text() if committed.exists() else None
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_phd_completion.py"),
         "--root", str(repo), "--out", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 1  # FAIL findings exist
    assert (out / "phd_completion_audit.json").exists()
    assert (out / "phd_completion_findings.csv").exists()
    if before is not None:
        assert committed.read_text() == before


def test_untracked_user_data_not_required_for_pass(tmp_path):
    repo = _minimal_repo(tmp_path / "repo")
    (repo / "results_economic_verify").mkdir()
    (repo / "results_economic_verify" / "note.txt").write_text("user")
    checks = audit.collect(repo)
    # audit must not require that directory to be absent
    assert any(c.id == "X-00" for c in checks)

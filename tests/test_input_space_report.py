"""Objective 1: MMD reduction arithmetic and missing-corpus behaviour."""
import json
import subprocess
import sys
from pathlib import Path

from src.evaluation.diagnostics import reduction


def test_relative_reduction_matches_code():
    # Reported means. Code uses (pre - post) / pre.
    pre, post = 0.3123, 0.2538
    r = reduction(pre, post)
    assert abs(r - 0.18731988472622477) < 1e-9
    assert abs(r - 0.191) > 0.003  # 19.1% is not this calculation


def test_input_space_script_fails_without_corpus(tmp_path):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, str(root / "scripts" / "report_input_space_shift.py"),
         "--config", str(root / "configs" / "smoke.yaml"),
         "--seeds", "42",
         "--set", f"paths.processed_dir={tmp_path / 'missing'}"],
        cwd=root, capture_output=True, text=True,
    )
    assert r.returncode == 2
    # last JSON object in stdout
    line = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")][-1]
    payload = json.loads(line)
    assert payload["measured"] is False
    assert "corpus" in payload["blocker"]

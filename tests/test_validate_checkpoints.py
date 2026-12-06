"""CI test of scripts/validate_checkpoints.py on SYNTHETIC fixtures: reproduce a run, then detect corruption."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ["--config", str(ROOT / "configs" / "smoke.yaml"), "--set", "data.datasets=[cmapss,w3,espset]"]


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], capture_output=True, text=True,
                          cwd=ROOT, env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})


def test_help_runs():
    assert _run("validate_checkpoints.py", "--help").returncode == 0


def test_reproduces_then_detects_corruption(corpus_dir, tmp_path):
    exp, ck = tmp_path / "exp", tmp_path / "ck"
    r = _run("run_experiment.py", *COMMON, "--processed-dir", str(corpus_dir), "--output-dir", str(exp),
             "--checkpoint-dir", str(ck), "--seeds", "42", "--variants", "source_only_transformer", "--allow-dirty")
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    ok = _run("validate_checkpoints.py", *COMMON, "--processed-dir", str(corpus_dir), "--experiment-dir", str(exp),
              "--checkpoint-dir", str(ck), "--output-dir", str(tmp_path / "v1"))
    assert ok.returncode == 0, ok.stdout[-1500:] + ok.stderr[-1500:]
    result = json.loads((tmp_path / "v1" / "checkpoint_reproducibility.json").read_text())
    assert result["counts"] == {"reproduced": 1} and result["rows"][0]["max_abs_diff"] <= 1e-4
    victim = sorted(p for p in ck.rglob("*.pt"))[-1]
    victim.write_bytes(victim.read_bytes()[:-8] + b"corrupt!")
    bad = _run("validate_checkpoints.py", *COMMON, "--processed-dir", str(corpus_dir), "--experiment-dir", str(exp),
               "--checkpoint-dir", str(ck), "--output-dir", str(tmp_path / "v2"))
    assert bad.returncode == 1
    result = json.loads((tmp_path / "v2" / "checkpoint_reproducibility.json").read_text())
    assert result["counts"] == {"checkpoint_hash_mismatch": 1}

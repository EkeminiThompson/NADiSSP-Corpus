"""compare_corpora.py on the committed, observed legacy aggregate (no simulated values)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "experiments" / "20261205_reduced_cpu_ablation_v1" / "aggregate.json"


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_corpora.py"), *args], capture_output=True, text=True, cwd=ROOT)


def test_reports_known_legacy_effect_and_marks_rule4_undetermined(tmp_path):
    r = run("--aggregate", f"legacy={LEGACY}", "--out", str(tmp_path / "o"))
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "o" / "comparison.json").read_text())
    c = res["contrasts"]["full_vs_source_only_transformer"]["scopes"]["target"]["auprc"]["legacy"]
    assert abs(c["mean_diff"] - 0.0648) < 1e-3 and c["ci95_low"] > 0
    assert "undetermined" in res["rule4_3w_auprc"]["legacy"]["survives"]
    assert "full_vs_source_only_transformer (multi-factor)" in (tmp_path / "o" / "comparison.md").read_text()


def test_refuses_duplicate_experiments_and_incomplete(tmp_path):
    r = run("--aggregate", f"a={LEGACY}", "--aggregate", f"b={LEGACY}", "--out", str(tmp_path / "o"))
    assert r.returncode != 0 and "same experiment fingerprint" in r.stderr
    d = json.loads(LEGACY.read_text()); d["experiment_fingerprint"] = "x"
    d["variants"]["full_nadip"]["seeds_incomplete"] = [51]
    p = tmp_path / "inc.json"; p.write_text(json.dumps(d))
    r = run("--aggregate", f"a={LEGACY}", "--aggregate", f"b={p}", "--out", str(tmp_path / "o2"))
    assert r.returncode != 0 and "incomplete" in r.stderr

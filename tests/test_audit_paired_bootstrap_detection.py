import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from audit_phd_completion import collect  # noqa: E402


def _audit(tmp_path, paired_script=True):
    (tmp_path / "src/evaluation").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "src/evaluation/metrics.py").write_text(
        "def cluster_bootstrap_ci(): pass\n", encoding="utf-8"
    )
    if paired_script:
        (tmp_path / "scripts/analyse_group_bootstrap.py").write_text(
            "rng.choice(names, size=len(names), replace=True)\n"
            "vals(treatment, s, d, idx)\n"
            "vals(reference, s, d, idx)\n",
            encoding="utf-8",
        )
    return next(check for check in collect(tmp_path) if check.id == "O3-02")


def test_completion_audit_recognises_paired_group_bootstrap(tmp_path):
    check = _audit(tmp_path, paired_script=True)
    assert check.result == "PASS"
    assert "paired_group_difference_bootstrap=True" in check.evidence
    assert "corrected-v7/v7c execution remains outstanding" in check.explanation


def test_completion_audit_warns_when_only_marginal_bootstrap_exists(tmp_path):
    check = _audit(tmp_path, paired_script=False)
    assert check.result == "WARNING"
    assert "paired_group_difference_bootstrap=False" in check.evidence

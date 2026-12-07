import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from analyse_group_bootstrap import bootstrap_summary  # noqa: E402


def test_unsupported_metric_uses_json_nulls():
    result = bootstrap_summary(float("nan"), [float("nan")] * 5)
    assert result == {
        "point": None,
        "ci95_low": None,
        "ci95_high": None,
        "valid_replicates": 0,
        "total_replicates": 5,
        "status": "not_applicable",
    }


def test_bootstrap_summary_uses_only_finite_replicates():
    result = bootstrap_summary(0.25, [0.1, 0.2, float("nan"), 0.3, 0.4])
    assert result["point"] == 0.25
    assert result["valid_replicates"] == 4
    assert result["total_replicates"] == 5
    assert result["status"] == "ok"
    assert result["ci95_low"] is not None
    assert result["ci95_high"] is not None


def test_finite_point_without_valid_replicates_has_no_interval():
    result = bootstrap_summary(0.25, [float("nan"), float("nan")])
    assert result["point"] == 0.25
    assert result["ci95_low"] is None
    assert result["ci95_high"] is None
    assert result["status"] == "insufficient_valid_replicates"

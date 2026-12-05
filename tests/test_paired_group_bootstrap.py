"""Regression tests for paired group-cluster bootstrap utilities."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paired_group_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("paired_group_bootstrap", SCRIPT)
BOOTSTRAP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BOOTSTRAP)


def _predictions(probabilities, rul_predictions):
    return {"fail_prob": np.asarray(probabilities, dtype=float),
            "rul": np.asarray(rul_predictions, dtype=float)}


def _example():
    y = np.array([0, 1, 0, 1, 0, 1])
    rul = np.array([10., 8., 9., 7., 11., 6.])
    has_rul = np.ones(6, dtype=bool)
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    full = _predictions([.1, .9, .2, .8, .3, .7], [10, 8, 9, 7, 11, 6])
    source = _predictions([.4, .6, .4, .6, .4, .6], [9, 9, 8, 8, 10, 7])
    return y, full, source, rul, has_rul, groups


def test_bootstrap_is_reproducible_for_fixed_seed():
    args = _example()
    first = BOOTSTRAP.paired_bootstrap(*args, .5, .5, n_boot=100, seed=17)
    second = BOOTSTRAP.paired_bootstrap(*args, .5, .5, n_boot=100, seed=17)
    assert first == second
    assert first["n_groups"] == 3
    assert first["n_boot_requested"] == 100


def test_bootstrap_reports_positive_direction_for_better_full_model():
    result = BOOTSTRAP.paired_bootstrap(*_example(), .5, .5, n_boot=100, seed=3)
    assert result["direction"] == "positive differences favour full NADIP"
    assert result["differences"]["auprc"]["mean_difference"] > 0
    assert result["differences"]["rul_rmse"]["mean_difference"] > 0


def test_bootstrap_rejects_single_group():
    y, full, source, rul, has_rul, _ = _example()
    with pytest.raises(RuntimeError, match="at least 2 groups"):
        BOOTSTRAP.paired_bootstrap(y, full, source, rul, has_rul,
                                   np.array(["only"] * len(y)), .5, .5)


def test_bootstrap_rejects_zero_replicates():
    with pytest.raises(ValueError, match="n_boot must be at least 1"):
        BOOTSTRAP.paired_bootstrap(*_example(), .5, .5, n_boot=0)


def test_bootstrap_rejects_misaligned_prediction_rows():
    y, full, source, rul, has_rul, groups = _example()
    full["fail_prob"] = full["fail_prob"][:-1]
    with pytest.raises(ValueError, match="full.fail_prob"):
        BOOTSTRAP.paired_bootstrap(y, full, source, rul, has_rul, groups, .5, .5)


def test_bootstrap_allows_rul_missingness_without_corrupting_classification():
    y, full, source, rul, has_rul, groups = _example()
    has_rul[:] = False
    result = BOOTSTRAP.paired_bootstrap(y, full, source, rul, has_rul,
                                        groups, .5, .5, n_boot=20)
    assert result["differences"]["auprc"]["valid_replicates"] == 20
    assert result["differences"]["rul_rmse"]["valid_replicates"] == 0
    assert result["differences"]["rul_rmse"]["ci95_low"] is None


def test_json_safe_converts_non_finite_values_to_null():
    safe = BOOTSTRAP._json_safe({"finite": np.float64(1.25),
                                 "nan": float("nan"),
                                 "inf": float("inf"),
                                 "items": np.array([1.0, np.nan])})
    assert safe == {"finite": 1.25, "nan": None, "inf": None,
                    "items": [1.0, None]}


def test_metric_values_returns_nan_when_only_one_class_is_present():
    metrics = BOOTSTRAP.metric_values(
        np.array([0, 0]), np.array([.1, .2]), np.array([1., 2.]),
        np.array([1., 2.]), np.array([True, True]), .5,
    )
    assert np.isnan(metrics["auprc"])
    assert np.isnan(metrics["f1"])
    assert metrics["rul_rmse"] == 0.0

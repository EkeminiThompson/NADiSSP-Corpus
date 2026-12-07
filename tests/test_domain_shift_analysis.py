import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyse_domain_shift import bh_adjust, grouped_auc, paired_mmd, psi, window_features


def test_psi_is_zero_for_identical_distributions():
    values = np.linspace(-2, 2, 100)
    assert psi(values, values) == 0.0


def test_bh_adjust_preserves_order_and_nan():
    result = bh_adjust([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(result[2])
    assert result[0] <= result[3] <= result[1]


def test_window_features_has_five_summaries_per_channel():
    x = np.arange(4 * 10 * 3, dtype=np.float32).reshape(4, 10, 3)
    result = window_features(x)
    assert result.shape == (4, 15)
    assert np.isfinite(result).all()


def test_grouped_auc_keeps_source_target_pairs_together():
    rng = np.random.default_rng(7)
    groups = np.array([f"unit-{i}" for i in range(40)])
    source = rng.normal(0, 1, size=(40, 4))
    target = source + 2.5
    result = grouped_auc(source, target, groups, 42)
    assert result["valid_group_splits"] == 5
    assert result["auc_mean"] > 0.9


def test_paired_mmd_returns_permutation_probability():
    rng = np.random.default_rng(9)
    source = rng.normal(0, 1, size=(12, 3))
    target = source + 1.0
    result = paired_mmd(source, target, permutations=19, seed=42)
    assert result["n_groups"] == 12
    assert 0 < result["pvalue"] <= 1
    assert result["mmd2"] >= 0


def test_paired_mmd_uses_all_groups_unless_explicitly_capped():
    rng = np.random.default_rng(21)
    source = rng.normal(size=(350, 3))
    target = source + 0.2
    full = paired_mmd(source, target, permutations=19, seed=42)
    capped = paired_mmd(source, target, permutations=19, seed=42, max_groups=100)
    assert full["n_groups"] == 350
    assert full["n_groups_available"] == 350
    assert full["max_groups"] == 0
    assert capped["n_groups"] == 100
    assert capped["n_groups_available"] == 350


def test_paired_mmd_rejects_unmatched_group_matrices():
    source = np.zeros((12, 3))
    target = np.zeros((11, 3))
    import pytest
    with pytest.raises(ValueError, match="equally shaped"):
        paired_mmd(source, target, permutations=19, seed=42)

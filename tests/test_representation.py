"""Regression tests for 3W missing-value handling and the window-centred sensitivity representation."""

import numpy as np

from src.data.loaders import never_observed_mask
from src.data.preprocess import Normalizer
from src.data.representation import (centred_scale, centred_transform, from_raw, recover_mask, to_raw)


def test_never_observed_marks_absent_channels_and_leading_gaps_only():
    X = np.array([[np.nan, np.nan, 1.0], [2.0, np.nan, np.nan], [np.nan, np.nan, 3.0]])
    mask = never_observed_mask(X)
    assert mask[:, 1].all()                                  # absent channel
    assert mask[:, 0].tolist() == [True, False, False]       # leading gap, later gap is forward-filled
    assert not mask[:, 2].any()


def test_fabricated_zeros_do_not_enter_the_fitted_statistics():
    rng = np.random.default_rng(0)
    observed = rng.normal(1.0e7, 1.0e5, size=(40, 10, 1))
    raw = np.concatenate([observed, np.zeros((60, 10, 1))])          # 60% never observed, stored as raw 0
    mask = np.concatenate([np.zeros((40, 10, 1), bool), np.ones((60, 10, 1), bool)])
    legacy = Normalizer(1.5).fit(raw)
    fixed = Normalizer(1.5).fit(np.where(mask, np.nan, raw))
    assert legacy.mean_[0] < 0.6e7                                  # the defect: zeros drag the mean
    assert abs(fixed.mean_[0] - 1.0e7) < 5.0e4
    record = dict(fixed.to_dict(), missing_policy="train_mean")
    z = from_raw(raw, record, mask)
    assert np.all(z[mask] == 0.0)
    assert np.array_equal(recover_mask(z, record, None), mask)
    back = to_raw(z, record)
    assert np.all(back[mask] == 0.0)                                # augmentor sees what the corpus build saw
    inside = (~mask) & (raw > fixed.lo_) & (raw < fixed.hi_)
    assert np.allclose(back[inside], raw[inside], rtol=1e-5)


def test_window_centred_roundtrip_removes_level_and_keeps_variation():
    rng = np.random.default_rng(1)
    level = np.array([1.0e7, 2.0e7, 3.0e7])[:, None, None]
    raw = level + rng.normal(0.0, 100.0, size=(3, 50, 1))
    scale = centred_scale(raw, None)
    z, lv = centred_transform(raw, scale, None)
    assert np.allclose(z.mean(axis=1), 0.0, atol=1e-4)
    assert 0.5 < z.std() < 1.5                                      # not flattened by between-asset level
    record = {"representation": "window_centred", "missing_policy": "train_mean",
              "std": scale.tolist(), "mean": [0.0]}
    assert np.allclose(to_raw(z, record, lv), raw, rtol=1e-6)


def test_window_centred_absent_channel_stays_zero():
    raw = np.zeros((2, 5, 1))
    mask = np.ones((2, 5, 1), bool)
    z, level = centred_transform(raw, np.ones(1), mask)
    assert np.all(z == 0) and np.isnan(level).all()
    record = {"representation": "window_centred", "missing_policy": "train_mean", "std": [1.0], "mean": [0.0]}
    assert np.all(to_raw(z, record, level) == 0)

"""Opt-in sensor representations that differ from the legacy global z-score.

Selected by two configuration keys; the defaults reproduce the legacy corpus exactly.

data.w3_missing_policy
    "zero_raw"   (legacy) never-observed 3W samples enter the corpus as raw 0 and are fitted and
                 z-scored like measurements.
    "train_mean" never-observed samples are excluded from the fitted statistics and stored as 0 in
                 normalised units (the source-train mean).
data.w3_representation
    "global"          per-channel z-score over all source-train 3W samples.
    "window_centred"  sensitivity analysis: subtract each window's own mean and divide by the pooled
                      source-train SD of those residuals. Removes the absolute level.

"Never observed" means the channel is absent from the segment or has no earlier valid sample.
Later gaps are forward-filled from real observations, as before.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

CENTRED_CLIP = 10.0
MISSING_POLICIES = ("zero_raw", "train_mean")
REPRESENTATIONS = ("global", "window_centred")


def window_level(raw: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Mean of observed samples per (window, channel); NaN where a channel has none. raw: (N, T, C)."""
    x = np.asarray(raw, dtype=np.float64)
    observed = np.ones(x.shape, dtype=bool) if mask is None else ~mask
    count = observed.sum(axis=1)
    total = np.where(observed, x, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def centred_scale(raw: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Per-channel RMS of within-window residuals over observed samples of the fitting windows."""
    level = window_level(raw, mask)
    res = np.asarray(raw, dtype=np.float64) - level[:, None, :]
    if mask is not None:
        res = np.where(mask, np.nan, res)
    scale = np.sqrt(np.nanmean(res.reshape(-1, res.shape[-1]) ** 2, axis=0))
    return np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)


def centred_transform(raw: np.ndarray, scale: np.ndarray, mask: Optional[np.ndarray]):
    """Return (z, level) for the window-centred representation."""
    level = window_level(raw, mask)
    z = (np.asarray(raw, dtype=np.float64) - level[:, None, :]) / scale
    z = np.clip(z, -CENTRED_CLIP, CENTRED_CLIP)
    z = np.where(np.isfinite(z), z, 0.0)
    if mask is not None:
        z = np.where(mask, 0.0, z)
    return z.astype(np.float32), level


def is_centred(record: Dict) -> bool:
    return record.get("representation") == "window_centred"


def masks_missing(record: Dict) -> bool:
    return record.get("missing_policy") == "train_mean"


def recover_mask(z: np.ndarray, record: Dict, level: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Never-observed positions of stored windows (N, T, C), or None for the legacy policy."""
    if not masks_missing(record):
        return None
    if is_centred(record):                      # exact zeros are common here (frozen readings)
        return np.broadcast_to(np.isnan(level)[:, None, :], z.shape)
    return z == 0.0                             # stored as exactly 0; a measurement equal to the mean is not expected


def to_raw(z: np.ndarray, record: Dict, level: Optional[np.ndarray] = None) -> np.ndarray:
    """Rebuild raw windows (N, T, C) from stored ones; never-observed samples return as raw 0,
    which is what the augmentor saw when the corpus was built."""
    z = np.asarray(z, dtype=np.float64)
    mask = recover_mask(z, record, level)
    if is_centred(record):
        if level is None:
            raise ValueError("window_centred windows cannot be inverted without their stored level")
        raw = z * np.asarray(record["std"]) + np.nan_to_num(level)[:, None, :]
    else:
        raw = z * np.asarray(record["std"]) + np.asarray(record["mean"])
    if mask is not None:
        raw = np.where(mask, 0.0, raw)
    return raw.astype(np.float32)


def from_raw(raw: np.ndarray, record: Dict, mask: Optional[np.ndarray] = None, clip: bool = True) -> np.ndarray:
    """Apply a fitted record to raw windows (N, T, C)."""
    x = np.asarray(raw, dtype=np.float64)
    if clip:
        x = np.clip(x, record["lo"], record["hi"]) if not is_centred(record) else x
    if is_centred(record):
        return centred_transform(x, np.asarray(record["std"]), mask)[0]
    z = (x - np.asarray(record["mean"])) / np.asarray(record["std"])
    if mask is not None:
        z = np.where(mask, 0.0, z)
    return z.astype(np.float32)

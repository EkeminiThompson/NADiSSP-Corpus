"""Zero-shot validation on independently sourced field data (objective d, the only evidence that supports
"validated on Nigerian operational data").

Nothing here ships data. `field_validation.path` in the config must point to a CSV that YOU obtained:

    asset_id,timestamp,<sensor columns...>,failure[,rul]

* one row per timestamp per asset; `failure` is 0/1 and says whether the asset was within the failure /
  intervention horizon at that time (the same meaning as the labels of the analogue dataset); `rul` is optional
* `field_validation.analog_dataset` selects which trained channel layout and source normaliser the data is mapped onto
  (e.g. `w3` for wellhead/flowline sensors, `ai4i` for rotating machinery)
* `field_validation.channel_map` maps CSV columns to that dataset's channel names; unmapped channels are set to the
  source mean (z = 0), so the model sees "no information", not a fabricated value
* `field_validation.provenance` records where the data came from. `independent: true` must be set by you and is only
  meaningful if no asset in the file was used to build, tune or select anything in this repository.

The model is NOT fitted, tuned or threshold-selected on this data. The operating threshold is the one chosen on the
source validation labels. Confidence intervals resample whole assets.

Statuses: `not_configured` (no path), `file_missing`, `invalid` (reason given), `ok`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from ..data.preprocess import Normalizer
from ..data.schema import CHANNELS, DATASET_ID, N_CHANNELS, OFFSETS, channel_names, to_unified
from .diagnostics import _standardise, _window_features, mmd, w1_per_dim
from .metrics import auprc, f1_at, validation_threshold
from .robustness import _cluster_ci

REQUIRED = ("asset_id", "timestamp", "failure")


class FieldDataError(ValueError):
    pass


def read_field_csv(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as fh:
        head = fh.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise FieldDataError(f"{Path(path).name} lacks required column(s) {miss}; found {list(df.columns)}.")
    df["failure"] = pd.to_numeric(df["failure"], errors="coerce")
    if df["failure"].isna().any() or not set(df["failure"].unique()) <= {0, 1}:
        raise FieldDataError("column 'failure' must contain only 0/1.")
    try:                                             # numeric or ISO timestamps both sort correctly
        df["_t"] = pd.to_numeric(df["timestamp"])
    except (ValueError, TypeError):
        df["_t"] = pd.to_datetime(df["timestamp"], errors="coerce").astype("int64")
    if df["_t"].isna().any():
        raise FieldDataError("column 'timestamp' could not be parsed.")
    return df


def check_channel_map(analog: str, channel_map: Dict[str, str], df: pd.DataFrame, min_mapped: int) -> Dict[str, str]:
    valid = set(channel_names(analog))
    bad = {k: v for k, v in channel_map.items() if v not in valid}
    if bad:
        raise FieldDataError(f"channel_map targets {bad} are not channels of '{analog}' (valid: {sorted(valid)}).")
    absent = [k for k in channel_map if k not in df.columns]
    if absent:
        raise FieldDataError(f"channel_map columns {absent} are not in the CSV (columns: {list(df.columns)}).")
    if len(set(channel_map.values())) != len(channel_map):
        raise FieldDataError("two CSV columns map to the same analogue channel.")
    if len(channel_map) < min_mapped:
        raise FieldDataError(f"only {len(channel_map)} channel(s) mapped; at least {min_mapped} are required.")
    return dict(channel_map)


def build_field_windows(df: pd.DataFrame, analog: str, channel_map: Dict[str, str], norm: Normalizer,
                        window: int, stride: int) -> Dict[str, np.ndarray]:
    """Windows in the unified, normalised space. Label = failure flag at the last step (same as the corpus)."""
    names = channel_names(analog)
    X_list, y_list, g_list, miss_list, rul_list = [], [], [], [], []
    has_rul = "rul" in df.columns
    for aid, g in df.sort_values(["asset_id", "_t"]).groupby("asset_id", sort=True):
        if len(g) < window:
            continue
        raw = np.full((len(g), len(names)), np.nan, dtype=np.float64)
        for col, ch in channel_map.items():
            raw[:, names.index(ch)] = pd.to_numeric(g[col], errors="coerce").to_numpy()
        frame = pd.DataFrame(raw)
        missing = float(np.isnan(raw[:, [names.index(c) for c in channel_map.values()]]).mean())
        frame = frame.ffill().bfill()                         # gaps: hold last value, as the stressor simulation does
        raw = frame.to_numpy()
        raw = np.where(np.isnan(raw), norm.mean_, raw)        # never-observed channel -> source mean -> z = 0
        z = norm.transform(norm.clip(raw))
        fail = g["failure"].to_numpy(); rul = pd.to_numeric(g["rul"], errors="coerce").to_numpy() if has_rul else None
        for s in range(0, len(g) - window + 1, stride):
            e = s + window
            X_list.append(to_unified(z[s:e].astype(np.float32), analog))
            y_list.append(int(fail[e - 1])); g_list.append(str(aid)); miss_list.append(missing)
            rul_list.append(float(rul[e - 1]) if rul is not None else np.nan)
    if not X_list:
        raise FieldDataError(f"no asset has at least {window} consecutive rows.")
    return {"X": np.stack(X_list), "y": np.asarray(y_list), "group": np.asarray(g_list),
            "missing_fraction": np.asarray(miss_list), "rul": np.asarray(rul_list)}


def evaluate_field(trained, bundle, meta: Dict, cfg: Dict, bootstrap: int = 1000, seed: int = 0) -> Dict:
    """Run the field validation described by cfg['field_validation']. Never raises on bad/missing data: returns a status."""
    fv = cfg.get("field_validation") or {}
    path = fv.get("path")
    if not path:
        return {"status": "not_configured",
                "note": "field_validation.path is not set: no independent field data was evaluated."}
    p = Path(path)
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    if not p.exists():
        return {"status": "file_missing", "path": str(p)}
    try:
        analog = fv["analog_dataset"]
        if analog not in DATASET_ID or analog not in meta.get("normalizers", {}):
            raise FieldDataError(f"analog_dataset '{analog}' is not in the trained corpus "
                                 f"(have {sorted(meta.get('normalizers', {}))}).")
        df = read_field_csv(p)
        cmap = check_channel_map(analog, fv.get("channel_map") or {}, df, int(fv.get("min_mapped_channels", 3)))
        norm = Normalizer.from_dict(meta["normalizers"][analog])
        w = build_field_windows(df, analog, cmap, norm, int(cfg["data"]["window"]), int(fv.get("stride", 10)))
    except FieldDataError as e:
        return {"status": "invalid", "reason": str(e), "path": str(p)}

    y, grp = w["y"], w["group"]
    thr = validation_threshold(trained, bundle)                  # fixed from SOURCE validation labels
    pred = trained.predict(torch.from_numpy(w["X"]), np.full(len(y), DATASET_ID[analog]))
    n_assets = int(len(np.unique(grp)))
    prov = fv.get("provenance") or {}
    res: Dict = {
        "status": "ok", "path": str(p), "analog_dataset": analog, "channel_map": cmap, "n_windows": int(len(y)),
        "n_assets": n_assets, "prevalence": float(y.mean()), "no_skill_auprc": float(y.mean()),
        "threshold": thr, "threshold_source": "source validation labels (not tuned on field data)",
        "auprc": auprc(y, pred["fail_prob"]), "f1": f1_at(y, pred["fail_prob"], thr),
        "auprc_ci95": _cluster_ci(y, pred["fail_prob"], grp, bootstrap, seed) if bootstrap else None,
        "mean_missing_fraction": float(w["missing_fraction"].mean()),
        "provenance": prov, "independent": bool(prov.get("independent", False)),
        "enough_assets": n_assets >= int(fv.get("min_assets", 5)),
    }
    per = {}
    for a in np.unique(grp):
        m = grp == a
        per[str(a)] = {"n": int(m.sum()), "prevalence": float(y[m].mean()),
                       "auprc": auprc(y[m], pred["fail_prob"][m])}
    res["per_asset"] = per
    # does the simulated Nigerian target resemble the real field data more than the clean source does?
    ch = np.array([channel_names(analog).index(c) for c in cmap.values()])
    o = OFFSETS[analog]
    fld = _window_features(w["X"][:, :, o + ch])
    S_rows = bundle.idx("test", 0, [analog]); T_rows = bundle.idx("test", 1, [analog])
    if len(S_rows) and len(T_rows):
        S = _window_features(bundle.X[torch.from_numpy(S_rows)][:, :, o + ch].numpy())
        T = _window_features(bundle.X[torch.from_numpy(T_rows)][:, :, o + ch].numpy())
        S_, T_, F_ = _standardise(S, T, fld)
        ev = cfg["evaluation"]
        res["simulation_fidelity"] = {
            "mmd_field_vs_clean_source": mmd(F_, S_, ev["mmd_sigma"], ev["max_samples"]),
            "mmd_field_vs_simulated_target": mmd(F_, T_, ev["mmd_sigma"], ev["max_samples"]),
            "w1_field_vs_clean_source": w1_per_dim(F_, S_),
            "w1_field_vs_simulated_target": w1_per_dim(F_, T_),
            "reading": "lower = closer to the field data; the simulation is a fair proxy only if the simulated-target "
                       "distances are clearly smaller than the clean-source distances",
        }
    return res

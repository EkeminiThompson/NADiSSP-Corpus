"""Prognostic metrics with group-clustered uncertainty for dependent windows."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from ..data.schema import DATASETS, DATASET_ID


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, p))


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def f1_at(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(f1_score(y, (p >= thr).astype(int), zero_division=0))


def rul_rmse(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((np.asarray(y)[m] - np.asarray(pred)[m]) ** 2)))


def cluster_bootstrap_ci(
    y: np.ndarray, p: np.ndarray, rul: np.ndarray, rul_pred: np.ndarray,
    has_rul: np.ndarray, groups: np.ndarray, threshold: float,
    n_boot: int = 500, seed: int = 42,
) -> Dict:
    """Percentile CIs from resampling whole independent groups, never individual windows."""
    arrays = {
        "p": np.asarray(p),
        "rul": np.asarray(rul),
        "rul_pred": np.asarray(rul_pred),
        "has_rul": np.asarray(has_rul),
        "groups": np.asarray(groups),
    }
    n = len(np.asarray(y))
    mismatched = {name: len(value) for name, value in arrays.items() if len(value) != n}
    if mismatched:
        raise ValueError(
            f"All bootstrap inputs must have {n} rows; mismatches: {mismatched}"
        )
    groups = arrays["groups"].astype(str)
    unique = np.unique(groups)
    positive_groups = int(sum(np.any(np.asarray(y)[groups == g] == 1) for g in unique))
    if len(unique) < 2 or n_boot < 1:
        return {"n_groups": int(len(unique)), "n_failure_positive_groups": positive_groups, "n_boot": 0, "note": "at least two groups required"}
    members = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    vals = {"auprc": [], "f1": [], "rul_rmse": []}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(members), size=len(members))
        ix = np.concatenate([members[i] for i in chosen])
        yy, pp = y[ix], p[ix]
        a = auprc(yy, pp)
        f = f1_at(yy, pp, threshold)
        rr = rul_rmse(rul[ix], rul_pred[ix], has_rul[ix])
        if np.isfinite(a):
            vals["auprc"].append(a)
        if np.isfinite(f):
            vals["f1"].append(f)
        if np.isfinite(rr):
            vals["rul_rmse"].append(rr)
    result = {"n_groups": int(len(unique)), "n_failure_positive_groups": positive_groups, "n_boot": int(n_boot), "method": "percentile_group_cluster_bootstrap"}
    for key, samples in vals.items():
        if samples:
            result[key] = {
                "valid_replicates": len(samples),
                "ci95_low": float(np.quantile(samples, 0.025)),
                "ci95_high": float(np.quantile(samples, 0.975)),
            }
        else:
            result[key] = {"valid_replicates": 0, "ci95_low": float("nan"), "ci95_high": float("nan")}
    return result


def score_rows(
    out: Dict[str, np.ndarray], bundle, rows: np.ndarray, thr: float,
    key_rul: str = "rul", bootstrap_reps: int = 0, bootstrap_seed: int = 42,
) -> Dict:
    y = bundle.fail[rows].numpy()
    has = bundle.has_rul[rows].numpy()
    rul = bundle.rul[rows].numpy()
    groups = np.asarray([f"{int(bundle.dataset[i])}:{bundle.group[i]}" for i in rows], dtype=str)
    result = {
        "n": int(len(rows)),
        "n_groups": int(len(np.unique(groups))),
        "fail_prevalence": float(y.mean()) if len(y) else float("nan"),
        "auprc": auprc(y, out["fail_prob"]),
        "f1": f1_at(y, out["fail_prob"], thr),
        "rul_rmse": rul_rmse(rul, out[key_rul], has),
        "n_with_rul": int(has.sum()),
    }
    if bootstrap_reps:
        result["group_cluster_bootstrap"] = cluster_bootstrap_ci(
            y, out["fail_prob"], rul, out[key_rul], has, groups, thr,
            n_boot=bootstrap_reps, seed=bootstrap_seed,
        )
    return result


def validation_rows(bundle, source_only: bool = False, target_only: bool = False) -> np.ndarray:
    """Available validation labels, optionally restricted to one domain."""
    if source_only and target_only:
        raise ValueError("source_only and target_only cannot both be true")
    rows = bundle.idx("val", labelled=True)
    if source_only:
        rows = rows[bundle.domain[rows] == 0]
    elif target_only:
        rows = rows[bundle.domain[rows] == 1]
    return rows


def validation_threshold(trained, bundle, source_only: bool = True, target_only: bool = False) -> float:
    """Calibrate on source validation by default; target-only calibration is secondary."""
    rows = validation_rows(bundle, source_only=source_only, target_only=target_only)
    if len(rows) == 0:
        return 0.5
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])
    return best_f1_threshold(bundle.fail[rows].numpy(), out["fail_prob"])


def evaluate(trained, bundle, split: str = "test", threshold: Optional[float] = None,
             bootstrap_reps: int = 500, bootstrap_seed: int = 42) -> Dict:
    """Report group counts and cluster-bootstrap CIs; threshold is frozen from source validation."""
    if threshold is None:
        threshold = validation_threshold(trained, bundle)
    rows = bundle.idx(split, labelled=True if split == "val" else None)
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])

    def score(selected_rows, selected_out, seed_offset=0):
        return score_rows(selected_out, bundle, selected_rows, threshold,
                          bootstrap_reps=bootstrap_reps,
                          bootstrap_seed=bootstrap_seed + seed_offset)

    res: Dict = {
        "split": split, "threshold": threshold,
        "overall": score(rows, out),
        "by_domain": {}, "by_dataset": {}, "by_dataset_domain": {}, "by_provenance": {},
    }
    for dom, nm in ((0, "source"), (1, "target")):
        m = bundle.domain[rows] == dom
        if m.any():
            sub = {k: v[m] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
            res["by_domain"][nm] = score(rows[m], sub, 10 + dom)
    for d in DATASETS:
        m = bundle.dataset[rows] == DATASET_ID[d]
        if m.any():
            sub = {k: v[m] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
            res["by_dataset"][d] = score(rows[m], sub, 20 + DATASET_ID[d])
        res["by_dataset_domain"][d] = {}
        for dom, nm in ((0, "source"), (1, "target")):
            md = (bundle.dataset[rows] == DATASET_ID[d]) & (bundle.domain[rows] == dom)
            if md.any():
                sub = {k: v[md] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
                res["by_dataset_domain"][d][nm] = score(rows[md], sub, 30 + 2 * DATASET_ID[d] + dom)
    # 3W real and simulated groups are distinct evidence strata, never silently pooled.
    w3 = (bundle.dataset[rows] == DATASET_ID["w3"])
    for prefix, name in (("real:", "real"), ("simulated:", "simulated")):
        mp = w3 & np.array([str(g).startswith(prefix) for g in bundle.group[rows]])
        if mp.any():
            sub = {k: v[mp] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
            res["by_provenance"][name] = score(rows[mp], sub, 50 + (0 if name == "real" else 1))
    if "transformer_rul" in out:
        res["transformer_only"] = score_rows(
            {"rul": out["transformer_rul"], "fail_prob": out["transformer_fail_prob"]},
            bundle, rows, threshold,
        )
    return res

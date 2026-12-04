"""Prognostic metrics (Table 3.19): AUPRC, RUL RMSE, F1, evaluated per split / domain / dataset.

The F1 operating threshold is chosen on the VALIDATION split (never on test), then frozen.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from ..data.schema import DATASETS, DATASET_ID


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")                                   # undefined without both classes -- never reported as 0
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


def score_rows(out: Dict[str, np.ndarray], bundle, rows: np.ndarray, thr: float, key_rul: str = "rul") -> Dict:
    y = bundle.fail[rows].numpy()
    has = bundle.has_rul[rows].numpy()
    return {
        "n": int(len(rows)),
        "fail_prevalence": float(y.mean()) if len(y) else float("nan"),
        "auprc": auprc(y, out["fail_prob"]),
        "f1": f1_at(y, out["fail_prob"], thr),
        "rul_rmse": rul_rmse(bundle.rul[rows].numpy(), out[key_rul], has),
        "n_with_rul": int(has.sum()),
    }


def validation_rows(
    bundle, source_only: bool = False, target_only: bool = False
) -> np.ndarray:
    """Available validation labels, optionally restricted to one domain."""
    if source_only and target_only:
        raise ValueError("source_only and target_only cannot both be true")
    rows = bundle.idx("val", labelled=True)
    if source_only:
        rows = rows[bundle.domain[rows] == 0]
    elif target_only:
        rows = rows[bundle.domain[rows] == 1]
    return rows


def validation_threshold(
    trained, bundle, source_only: bool = True, target_only: bool = False
) -> float:
    """Calibrate on source validation by default; target-only calibration is secondary."""
    rows = validation_rows(bundle, source_only=source_only, target_only=target_only)
    if len(rows) == 0:
        return 0.5
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])
    return best_f1_threshold(bundle.fail[rows].numpy(), out["fail_prob"])


def evaluate(trained, bundle, split: str = "test", threshold: Optional[float] = None) -> Dict:
    """Overall, per-domain and per-dataset scores. Default threshold is calibrated on source validation only."""
    if threshold is None:
        threshold = validation_threshold(trained, bundle)
    rows = bundle.idx(split, labelled=True if split == "val" else None)
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])
    res: Dict = {"split": split, "threshold": threshold, "overall": score_rows(out, bundle, rows, threshold),
                 "by_domain": {}, "by_dataset": {}, "by_dataset_domain": {}}
    for dom, nm in ((0, "source"), (1, "target")):
        m = bundle.domain[rows] == dom
        if m.any():
            sub = {k: v[m] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
            res["by_domain"][nm] = score_rows(sub, bundle, rows[m], threshold)
    for d in DATASETS:
        m = bundle.dataset[rows] == DATASET_ID[d]
        if m.any():
            sub = {k: v[m] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
            res["by_dataset"][d] = score_rows(sub, bundle, rows[m], threshold)
    for d in DATASETS:
        res["by_dataset_domain"][d] = {}
        for dom, nm in ((0, "source"), (1, "target")):
            m = (bundle.dataset[rows] == DATASET_ID[d]) & (bundle.domain[rows] == dom)
            if m.any():
                sub = {k: v[m] for k, v in out.items() if hasattr(v, "__len__") and len(v) == len(rows)}
                res["by_dataset_domain"][d][nm] = score_rows(sub, bundle, rows[m], threshold)
    if "transformer_rul" in out:                              # contribution of the XGBoost ensemble stage
        res["transformer_only"] = score_rows({"rul": out["transformer_rul"], "fail_prob": out["transformer_fail_prob"]},
                                             bundle, rows, threshold)
    return res

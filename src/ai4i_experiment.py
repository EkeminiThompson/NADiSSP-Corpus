"""Independent tabular benchmark for AI4I 2020 (no artificial time axis or RUL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

from .evaluation.metrics import auprc, best_f1_threshold, f1_at


AI4I_NUMERIC = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_ai4i_table(raw_dir: Path):
    """Load static product-instance rows; identifiers and failure-mode labels are not predictors."""
    path = Path(raw_dir) / "AI4I" / "ai4i2020.csv"
    if not path.exists():
        raise FileNotFoundError(f"AI4I file not found: {path}")
    df = pd.read_csv(path)
    required = set(AI4I_NUMERIC + ["Type", "Machine failure"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"AI4I file is missing required columns: {missing}")
    if "UDI" in df.columns and df["UDI"].duplicated().any():
        raise ValueError("AI4I UDI values must uniquely identify product instances")

    unknown_types = sorted(set(df["Type"].astype(str)) - {"L", "M", "H"})
    if unknown_types:
        raise ValueError(f"AI4I Type contains unexpected categories: {unknown_types}")
    numeric_values = df[AI4I_NUMERIC].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if (not np.isfinite(numeric_values).all()
            or (np.abs(numeric_values) > np.finfo(np.float32).max).any()):
        raise ValueError("AI4I numeric predictors contain non-finite or float32-out-of-range values")

    # Product IDs, UDI, and TWF/HDF/PWF/OSF/RNF are deliberately excluded:
    # the latter are failure-mode labels and would leak target information.
    features = df[AI4I_NUMERIC + ["Type"]].copy()
    features["Type"] = pd.Categorical(features["Type"].astype(str), categories=["L", "M", "H"])
    features = pd.get_dummies(features, columns=["Type"], dtype=np.float32)
    if features.isna().any().any():
        raise ValueError("AI4I predictor columns contain missing values; resolve them before modelling")
    X = features.to_numpy(dtype=np.float32)
    y = pd.to_numeric(df["Machine failure"], errors="raise").to_numpy(dtype=np.int8)
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError("AI4I Machine failure must contain both binary classes 0 and 1")
    meta = {
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "feature_names": list(features.columns),
        "n_failures": int(y.sum()),
        "failure_prevalence": float(y.mean()),
        "unique_udi": int(df["UDI"].nunique()) if "UDI" in df.columns else None,
        "unique_product_id": int(df["Product ID"].nunique()) if "Product ID" in df.columns else None,
        "predictor_policy": "numeric process measurements plus one-hot Type; excludes UDI, Product ID, and failure-mode columns",
        "input_axis": "static_tabular_instance",
        "has_rul": False,
    }
    return X, y, meta


def stratified_ai4i_split(y: np.ndarray, seed: int = 42) -> Dict[str, np.ndarray]:
    """One fixed 70/10/20 stratified split of independent product-instance rows."""
    idx = np.arange(len(y))
    train_val, test = train_test_split(
        idx, test_size=0.20, random_state=seed, stratify=y
    )
    train, val = train_test_split(
        train_val, test_size=0.125, random_state=seed + 1, stratify=y[train_val]
    )
    return {"train": train, "val": val, "test": test}


def _bootstrap_ci(y, prob, threshold, n_bootstrap: int, seed: int):
    rng = np.random.default_rng(seed)
    auc_values, f1_values = [], []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if np.unique(y[idx]).size < 2:
            continue
        auc_values.append(auprc(y[idx], prob[idx]))
        f1_values.append(f1_at(y[idx], prob[idx], threshold))
    def ci(values):
        return ([float(x) for x in np.percentile(values, [2.5, 97.5])]
                if values else [float("nan"), float("nan")])
    return {"auprc_percentile_95": ci(auc_values), "f1_percentile_95": ci(f1_values),
            "requested_resamples": int(n_bootstrap), "valid_resamples": len(auc_values),
            "unit": "individual held-out product instances"}


def run_ai4i_experiment(raw_dir: Path, output_path: Path, seed: int = 42,
                        n_bootstrap: int = 1000, n_estimators: int = 500) -> Dict:
    """Train an independent tabular XGBoost classifier; no temporal or adaptation claims."""
    import xgboost as xgb

    X, y, meta = load_ai4i_table(raw_dir)
    split = stratified_ai4i_split(y, seed)
    tr, va, te = split["train"], split["val"], split["test"]
    n_pos = int(y[tr].sum())
    n_neg = int(len(tr) - n_pos)
    model = xgb.XGBClassifier(
        n_estimators=int(n_estimators), max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        min_child_weight=2.0, objective="binary:logistic", eval_metric="aucpr",
        scale_pos_weight=n_neg / max(n_pos, 1), random_state=seed,
        n_jobs=2, tree_method="hist", early_stopping_rounds=50,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    val_prob = model.predict_proba(X[va])[:, 1]
    threshold = best_f1_threshold(y[va], val_prob)
    test_prob = model.predict_proba(X[te])[:, 1]
    pred = (test_prob >= threshold).astype(np.int8)

    metrics = {
        "n_test": int(len(te)),
        "n_test_failures": int(y[te].sum()),
        "fail_prevalence": float(y[te].mean()),
        "auprc": auprc(y[te], test_prob),
        "roc_auc": float(roc_auc_score(y[te], test_prob)),
        "f1": f1_at(y[te], test_prob, threshold),
        "precision": float(precision_score(y[te], pred, zero_division=0)),
        "recall": float(recall_score(y[te], pred, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y[te], pred, labels=[0, 1]).ravel().tolist(),
        "bootstrap_ci": _bootstrap_ci(y[te], test_prob, threshold, n_bootstrap, seed + 2),
    }
    meta["split_counts"] = {k: int(len(v)) for k, v in split.items()}
    meta["split_failure_counts"] = {k: int(y[v].sum()) for k, v in split.items()}
    result = {
        "experiment": "AI4I 2020 independent static-tabular classification",
        "protocol": "stratified 70/10/20 product-instance split; validation-selected F1 threshold; test bootstrap",
        "seed": int(seed),
        "data": meta,
        "model": {
            "family": "XGBoost classifier",
            "best_iteration": int(getattr(model, "best_iteration", model.n_estimators - 1)),
            "scale_pos_weight": float(n_neg / max(n_pos, 1)),
            "feature_importance": sorted(
                [{"feature": name, "importance": float(value)}
                 for name, value in zip(meta["feature_names"], model.feature_importances_)],
                key=lambda item: -item["importance"],
            ),
        },
        "threshold_from_validation": float(threshold),
        "test": metrics,
        "interpretation": [
            "AI4I rows are static product-instance snapshots, not temporal sensor sequences.",
            "This experiment is an external tabular classification benchmark, not a NADiP time-series adaptation result.",
            "AI4I supplies no RUL target; no RUL metric is reported.",
            "Bootstrap intervals quantify test-instance sampling uncertainty conditional on this split and fitted model.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=True))
    return result

"""Separate ESPset experiment: fault diagnosis from the published frequency-domain data.

This is NOT part of the time-series transfer study (CMAPSS / AI4I / 3W). ESPset ships spectra and engineered
features only, so the question here is different: how well do (a) the provided summary features, (b) the spectrum
itself with a tree model, and (c) 1-D CNNs over the spectrum separate normal pumps from faulty ones, on pumps the
model has never seen?

Two evaluation protocols (espset.experiment.protocol):

* ``lopo`` (default; right for 11 pumps) -- leave-one-pump-out. Every pump is the test set exactly once, a few of
  the remaining pumps form the validation split (used only to choose the decision threshold and to early-stop the
  CNNs), the rest train. Predictions from all folds are pooled. Confidence intervals come from a *cluster*
  bootstrap over pumps (rows of one pump are not independent), and models are compared with a paired test on
  per-pump AUPRC (n = number of pumps).
* ``repeated`` -- repeated random group-wise splits by esp_id with paired t-tests across splits.

Either way: spectra from one pump never appear in two of train / val / test, and every number is produced by
running this.
"""

from __future__ import annotations

import hashlib
import json
import time
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .data.espset_spectral import band_pool, drop_labels, fault_labels, read_spectra
from .evaluation.metrics import auprc, best_f1_threshold, f1_at
from .evaluation.stats import paired_comparison, summarise

MODELS = ["features_xgb", "spectrum_xgb", "spectrum_cnn", "spectrum_cnn_specnorm"]
FEATURE_EXCLUDE = {"id", "esp_id", "label"}
COMPARISONS = (("spectrum_xgb", "features_xgb"), ("spectrum_cnn", "features_xgb"),
               ("spectrum_cnn_specnorm", "features_xgb"), ("spectrum_cnn_specnorm", "spectrum_cnn"))


# ------------------------------------------------------------------------------------------------ splits
def assign_splits(groups: np.ndarray, rng: np.random.Generator, test: float, val: float) -> np.ndarray:
    """0 train / 1 val / 2 test per row; whole groups (pumps) are assigned together, greedily to the row fractions."""
    split = np.zeros(len(groups), dtype=np.int8)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(uniq) < 3:
        return split
    n, got = len(groups), {1: 0, 2: 0}
    for g in rng.permutation(len(uniq)):
        for k, frac in ((2, test), (1, val)):
            if got[k] < frac * n:
                split[inv == g] = k
                got[k] += int(counts[g])
                break
    return split


def _split(groups: np.ndarray, y_fail: np.ndarray, seed: int, val: float, test: float, tries: int = 100) -> np.ndarray:
    """Group-wise split in which train, val and test each contain both normal and faulty spectra."""
    for k in range(tries):
        s = assign_splits(groups, np.random.default_rng(seed * 1000 + k), test, val)
        if all(len(np.unique(y_fail[s == i])) == 2 for i in (0, 1, 2)):
            return s
    raise RuntimeError(f"seed {seed}: could not find a group-wise split with both classes in train/val/test "
                       f"({len(np.unique(groups))} pumps). Check labels and espset.normal_labels.")


def lopo_split(groups: np.ndarray, y_fail: np.ndarray, test_pump, val_frac: float) -> np.ndarray:
    """0 train / 1 val / 2 test: `test_pump` is the test set; whole validation pumps are drawn (deterministically
    from the pump id) until they hold >= val_frac of all rows and both classes."""
    rest = [g for g in np.unique(groups) if g != test_pump]
    order = list(np.random.default_rng(zlib.crc32(str(test_pump).encode())).permutation(len(rest)))
    split = np.zeros(len(groups), dtype=np.int8)
    split[groups == test_pump] = 2
    val_pumps: list = []
    for i in order:
        val_pumps.append(rest[i])
        m = np.isin(groups, val_pumps)
        if m.sum() >= val_frac * len(groups) and len(np.unique(y_fail[m])) == 2:
            split[m] = 1
            break
    else:
        raise RuntimeError(f"pump {test_pump}: could not build a validation split with both classes.")
    if len(np.unique(y_fail[split == 0])) < 2:
        raise RuntimeError(f"pump {test_pump}: training split lacks one of the classes.")
    return split


# ------------------------------------------------------------------------------------------------ models
def _full_proba(proba: np.ndarray, present: np.ndarray, K: int) -> np.ndarray:
    out = np.zeros((len(proba), K), dtype=np.float64)
    out[:, present] = proba
    return out


def _xgb(Xtr, ytr, Xte_list, K, params, seed, n_jobs=-1):
    from xgboost import XGBClassifier
    present = np.unique(ytr)
    remap = {c: i for i, c in enumerate(present)}
    yt = np.array([remap[c] for c in ytr])
    m = XGBClassifier(objective="multi:softprob" if len(present) > 2 else "binary:logistic",
                      random_state=seed, n_jobs=n_jobs, tree_method="hist", verbosity=0, **params)
    m.fit(Xtr, yt)
    outs = []
    for X in Xte_list:
        p = m.predict_proba(X)
        if p.ndim == 2 and p.shape[1] == 1:
            p = np.hstack([1 - p, p])
        outs.append(_full_proba(p, present, K))
    return outs


class _CNN(nn.Module):
    def __init__(self, k: int, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, c, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(c, 2 * c, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(2 * c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(2 * c, k))

    def forward(self, x):
        return self.net(x.unsqueeze(1))


def _cnn(Xtr, ytr, Xva, yva, Xte_list, K, cfg, seed, norm: str = "bin"):
    """1-D CNN on the pooled log spectrum. norm='bin': standardise every frequency bin with training statistics.
    norm='spectrum': standardise every spectrum on its own (removes the per-pump overall amplitude level).
    Returns (list of class-probability arrays for Xte_list, training history)."""
    torch.manual_seed(seed)
    if norm == "spectrum":
        f = lambda a: torch.from_numpy(((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)).astype(np.float32))
    else:
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        f = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    xtr, xva = f(Xtr), f(Xva)
    ytr_t, yva_t = torch.from_numpy(ytr.astype(np.int64)), torch.from_numpy(yva.astype(np.int64))
    counts = np.bincount(ytr, minlength=K).astype(np.float64)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (K * np.maximum(counts, 1)), 0.0), dtype=torch.float32)
    model = _CNN(K, int(cfg["channels"]))
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    lossf = nn.CrossEntropyLoss(weight=w)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    bs = int(cfg["batch_size"])
    hist = {"train_loss": [], "val_loss": [], "best_epoch": -1}
    for ep in range(int(cfg["epochs"])):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        tl, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad(); loss = lossf(model(xtr[b]), ytr_t[b]); loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(xva), yva_t))
        hist["train_loss"].append(tl / max(nb, 1)); hist["val_loss"].append(vl)
        if vl < best - 1e-6:
            best, bad, hist["best_epoch"] = vl, 0, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return [torch.softmax(model(f(X)), dim=1).numpy().astype(np.float64) for X in Xte_list], hist


def _predict_models(F, pool_x, pool_c, y, tr, va, te, K, ecfg, seed) -> Dict[str, Dict]:
    """Train the four models on `tr`; return {model: {"val": proba, "test": proba, "hist": ...}}."""
    nj = int(ecfg.get("n_jobs", -1))
    out: Dict[str, Dict] = {}
    pv, pt = _xgb(F[tr], y[tr], [F[va], F[te]], K, ecfg["xgb"], seed, nj)
    out["features_xgb"] = {"val": pv, "test": pt}
    pv, pt = _xgb(pool_x[tr], y[tr], [pool_x[va], pool_x[te]], K, ecfg["xgb"], seed, nj)
    out["spectrum_xgb"] = {"val": pv, "test": pt}
    for name, norm in (("spectrum_cnn", "bin"), ("spectrum_cnn_specnorm", "spectrum")):
        (pv, pt), hist = _cnn(pool_c[tr], y[tr], pool_c[va], y[va], [pool_c[va], pool_c[te]], K, ecfg["cnn"], seed, norm)
        out[name] = {"val": pv, "test": pt, "hist": hist}
    return out


def _feature_matrix(feats: pd.DataFrame) -> np.ndarray:
    num = feats.drop(columns=[c for c in feats.columns if c in FEATURE_EXCLUDE]).apply(pd.to_numeric, errors="coerce")
    return num.to_numpy(dtype=np.float32)


# ------------------------------------------------------------------------------------------------ scoring
def _score(y_class: np.ndarray, proba_val: np.ndarray, y_val: np.ndarray, proba: np.ndarray, K: int) -> Dict:
    fail_val, fail = (y_val > 0).astype(int), (y_class > 0).astype(int)
    p_val, p = 1.0 - proba_val[:, 0], 1.0 - proba[:, 0]
    thr = best_f1_threshold(fail_val, p_val)
    pred = proba.argmax(1)
    labels = sorted(set(y_class.tolist()) | set(pred.tolist()))
    fault_only = [c for c in labels if c > 0]
    return {"auprc": auprc(fail, p), "f1": f1_at(fail, p, thr), "threshold": thr,
            "accuracy": float(accuracy_score(y_class, pred)),
            "macro_f1": float(f1_score(y_class, pred, labels=labels, average="macro", zero_division=0)),
            "macro_f1_faults": float(f1_score(y_class, pred, labels=fault_only, average="macro", zero_division=0))
            if fault_only else float("nan"),
            "fail_prevalence": float(fail.mean()), "n": int(len(y_class))}


# ------------------------------------------------------------------------------------ repeated protocol
def run_seed(feats, lab, pool_x, pool_c, seed: int, ecfg: Dict) -> Dict:
    y, K = lab["y"].astype(int), len(lab["classes"])
    groups = feats["esp_id"].astype(str).to_numpy()
    sp = _split(groups, lab["fail"], seed, ecfg["split"]["val"], ecfg["split"]["test"])
    tr, va, te = (np.flatnonzero(sp == i) for i in (0, 1, 2))
    assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[tr]) & set(groups[va])) \
        and not (set(groups[va]) & set(groups[te])), "pump leaked across splits"
    t0 = time.time()
    pred = _predict_models(_feature_matrix(feats), pool_x, pool_c, y, tr, va, te, K, ecfg, seed)
    out = {m: _score(y[te], d["val"], y[va], d["test"], K) for m, d in pred.items()}
    return {"seed": seed, "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "n_pumps": {"train": int(len(set(groups[tr]))), "val": int(len(set(groups[va]))), "test": int(len(set(groups[te])))},
            "seconds": time.time() - t0, "models": out}


def aggregate(runs: List[Dict]) -> Dict:
    summ: Dict[str, Dict] = {}
    for m in MODELS:
        summ[m] = {k: summarise([r["models"][m][k] for r in runs]) for k in ("auprc", "f1", "accuracy", "macro_f1", "macro_f1_faults")}
    comps = {}
    for a, b in COMPARISONS:
        comps[f"{a}_vs_{b}"] = {k: paired_comparison([r["models"][a][k] for r in runs], [r["models"][b][k] for r in runs])
                                for k in ("auprc", "macro_f1")}
    return {"n_seeds": len(runs), "models": summ, "paired": comps}


def _fmt(s) -> str:
    return "n/a" if not s or s.get("n", 0) == 0 or np.isnan(s["mean"]) else f"{s['mean']:.3f} ± {s['sd']:.3f}"


def markdown(summary: Dict, meta: Dict) -> str:
    lines = ["### ESPset frequency-domain fault diagnosis (test split, group-wise by esp_id; repeated splits)", "",
             f"{meta['n_spectra']} spectra, {meta['n_pumps']} pumps, classes: {', '.join(meta['classes'])}; "
             f"{summary['n_seeds']} repeated splits. Not a time-series result. With few pumps the spread across "
             "splits is large: prefer the leave-one-pump-out protocol.", "",
             "| Model | AUPRC | F1 | Accuracy | Macro-F1 | Macro-F1 (faults) |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        s = summary["models"][m]
        lines.append(f"| {m} | {_fmt(s['auprc'])} | {_fmt(s['f1'])} | {_fmt(s['accuracy'])} | {_fmt(s['macro_f1'])} | {_fmt(s['macro_f1_faults'])} |")
    lines += ["", "Paired comparisons (AUPRC):", ""]
    for k, v in summary["paired"].items():
        p = v["auprc"]
        lines.append(f"* {k}: " + ("; ".join(f"{a}={b:.4g}" for a, b in p.items() if isinstance(b, (int, float))) if p else "n/a"))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ LOPO protocol
def run_lopo_fold(pump, feats, lab, pool_x, pool_c, ecfg: Dict):
    y, K = lab["y"].astype(int), len(lab["classes"])
    groups = feats["esp_id"].astype(str).to_numpy()
    sp = lopo_split(groups, lab["fail"], str(pump), float(ecfg["split"]["val"]))
    tr, va, te = (np.flatnonzero(sp == i) for i in (0, 1, 2))
    gt, gv, gr = set(groups[te]), set(groups[va]), set(groups[tr])
    assert not (gt & gv) and not (gt & gr) and not (gv & gr), "pump leaked across splits"
    t0 = time.time()
    pred = _predict_models(_feature_matrix(feats), pool_x, pool_c, y, tr, va, te, K, ecfg, 42)
    rec: Dict = {"pump": str(pump), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                 "val_pumps": sorted(gv), "train_pumps": sorted(gr), "seconds": time.time() - t0, "models": {}}
    arrays = {"rows": te, "y": y[te]}
    for m, d in pred.items():
        thr = best_f1_threshold((y[va] > 0).astype(int), 1.0 - d["val"][:, 0])
        rec["models"][m] = {"threshold": float(thr), "test_pred_class_counts":
                            np.bincount(d["test"].argmax(1), minlength=K).tolist(), **({"hist": d["hist"]} if "hist" in d else {})}
        arrays[f"P_{m}"], arrays[f"thr_{m}"] = d["test"], np.full(len(te), thr)
    return rec, arrays


def _cluster_bootstrap(pump_rows: List[np.ndarray], fail: np.ndarray, P_fail: Dict[str, np.ndarray],
                       B: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.full((B, len(MODELS)), np.nan)
    for b in range(B):
        pick = rng.integers(0, len(pump_rows), len(pump_rows))
        idx = np.concatenate([pump_rows[i] for i in pick])
        yb = fail[idx]
        if yb.min() == yb.max():
            continue
        for j, m in enumerate(MODELS):
            out[b, j] = auprc(yb, P_fail[m][idx])
    return out


def pooled_metrics(feats, lab, folds: Dict[str, Dict], B: int = 1000) -> Dict:
    """Pool the held-out predictions of all folds and evaluate."""
    y = lab["y"].astype(int); K = len(lab["classes"]); fail = (y > 0).astype(int)
    groups = feats["esp_id"].astype(str).to_numpy()
    N = len(y)
    P = {m: np.zeros((N, K)) for m in MODELS}; thr = {m: np.zeros(N) for m in MODELS}; seen = np.zeros(N, dtype=int)
    for a in folds.values():
        seen[a["rows"]] += 1
        for m in MODELS:
            P[m][a["rows"]], thr[m][a["rows"]] = a[f"P_{m}"], a[f"thr_{m}"]
    assert (seen == 1).all(), "every spectrum must be held out exactly once"
    pump_ids = sorted(set(groups), key=lambda s: (len(s), s))
    pump_rows = [np.flatnonzero(groups == g) for g in pump_ids]
    P_fail = {m: 1.0 - P[m][:, 0] for m in MODELS}
    boot = _cluster_bootstrap(pump_rows, fail, P_fail, B)
    res: Dict = {"n": int(N), "prevalence": float(fail.mean()), "pumps": pump_ids, "models": {}, "paired_per_pump": {},
                 "bootstrap_B": B, "classes": lab["classes"]}
    for j, m in enumerate(MODELS):
        pred_cls = P[m].argmax(1)
        pred_fail = (P_fail[m] >= thr[m]).astype(int)
        pr, rc, f1c, sup = precision_recall_fscore_support(y, pred_cls, labels=list(range(K)), zero_division=0)
        per_pump_auprc = [auprc(fail[r], P_fail[m][r]) if fail[r].min() != fail[r].max() else float("nan") for r in pump_rows]
        b = boot[:, j][~np.isnan(boot[:, j])]
        res["models"][m] = {
            "auprc": auprc(fail, P_fail[m]), "auprc_ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [float("nan")] * 2,
            "f1": float(f1_score(fail, pred_fail, zero_division=0)),      # each fold's own validation-chosen threshold
            "accuracy": float(accuracy_score(y, pred_cls)),
            "macro_f1": float(f1_score(y, pred_cls, labels=list(range(K)), average="macro", zero_division=0)),
            "per_class": {c: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1c[i]), "support": int(sup[i])}
                          for i, c in enumerate(lab["classes"])},
            "per_pump_auprc": dict(zip(pump_ids, per_pump_auprc)),
            "predicted_class_share": {c: float((pred_cls == i).mean()) for i, c in enumerate(lab["classes"])}}
    for a, bn in COMPARISONS:
        pa = [res["models"][a]["per_pump_auprc"][g] for g in pump_ids]
        pb = [res["models"][bn]["per_pump_auprc"][g] for g in pump_ids]
        ja, jb = MODELS.index(a), MODELS.index(bn)
        d = boot[:, ja] - boot[:, jb]; d = d[~np.isnan(d)]
        res["paired_per_pump"][f"{a}_vs_{bn}"] = {
            **paired_comparison(pa, pb),
            "pooled_auprc_diff_ci95_cluster_bootstrap": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [float("nan")] * 2}
    return res


def lopo_markdown(res: Dict, meta: Dict) -> str:
    L = ["### ESPset frequency-domain fault diagnosis: leave-one-pump-out", "",
         f"{meta['n_spectra']} spectra, {meta['n_pumps']} pumps (each held out once; validation pumps only choose the "
         "threshold / early-stop the CNNs). Pooled over all held-out spectra. Frequency-domain result, not a time series; "
         "do not compare it with the time-series results as if it were the same test.", "",
         f"Class counts: {meta['class_counts']}. Fault prevalence (AUPRC of a no-skill model): {res['prevalence']:.3f}. "
         f"Accuracy of always predicting the commonest class: {max(meta['class_counts'].values()) / meta['n_spectra']:.3f}. "
         f"Excluded labels: {meta.get('excluded_labels') or 'none'}.",
         f"Pumps containing each fault class: {meta.get('pumps_per_class')}.", "",
         f"| Model | AUPRC [95% cluster-bootstrap CI over pumps] | F1 (fault vs normal) | Accuracy | Macro-F1 |", "|---|---|---|---|---|"]
    for m in MODELS:
        r = res["models"][m]
        L.append(f"| {m} | {r['auprc']:.3f} [{r['auprc_ci95'][0]:.3f}, {r['auprc_ci95'][1]:.3f}] | {r['f1']:.3f} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    L += ["", "Per-class one-vs-rest (precision / recall / F1, support):", ""]
    L.append("| Model | " + " | ".join(res["classes"]) + " |"); L.append("|---|" + "---|" * len(res["classes"]))
    for m in MODELS:
        pc = res["models"][m]["per_class"]
        L.append(f"| {m} | " + " | ".join(f"{pc[c]['precision']:.2f} / {pc[c]['recall']:.2f} / {pc[c]['f1']:.2f} (n={pc[c]['support']})" for c in res["classes"]) + " |")
    L += ["", "Per-pump AUPRC (test pump held out):", "", "| Pump | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for g in res["pumps"]:
        L.append(f"| {g} | " + " | ".join(f"{res['models'][m]['per_pump_auprc'][g]:.3f}" for m in MODELS) + " |")
    L += ["", "Paired comparisons (per-pump AUPRC, n = number of pumps; plus cluster-bootstrap CI of the pooled difference):", ""]
    for k, v in res["paired_per_pump"].items():
        ci = v["pooled_auprc_diff_ci95_cluster_bootstrap"]
        L.append(f"* {k}: mean_diff={v.get('mean_diff', float('nan')):.4f}, t={v.get('t', float('nan')):.3f}, "
                 f"p={v.get('p', float('nan')):.4g}, d_z={v.get('cohens_dz', float('nan')):.2f}; pooled diff 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    cls = res["classes"]
    L += ["", "Spectra per pump and class (a class held by few pumps is judged on those pumps only):", "",
          "| Pump | " + " | ".join(cls) + " |", "|---|" + "---|" * len(cls)]
    for g in res["pumps"]:
        row = meta.get("pump_by_class", {}).get(g, {})
        L.append(f"| {g} | " + " | ".join(str(row.get(c, 0)) for c in cls) + " |")
    L += ["", "Predicted-class share on held-out data (a model that predicts almost one class is not learning):", ""]
    for m in MODELS:
        L.append(f"* {m}: " + ", ".join(f"{c} {v:.2f}" for c, v in res["models"][m]["predicted_class_share"].items()))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- driver
def _prepare(cfg: Dict, raw_dir: Path):
    ecfg = cfg["espset"]["experiment"]
    spectra, feats = read_spectra(raw_dir)
    spectra, feats = drop_labels(spectra, feats, cfg["espset"].get("exclude_labels"))
    lab = fault_labels(feats, cfg["espset"].get("normal_labels"))
    pool_c = band_pool(spectra, int(ecfg["pool_bins"]))[0]
    pool_x = band_pool(spectra, int(ecfg.get("xgb_pool_bins", 242)))[0]
    groups = feats["esp_id"].astype(str)
    pumps_per_class = {c: int(groups[lab["y"] == i].nunique()) for i, c in enumerate(lab["classes"])}
    ct = pd.crosstab(groups, pd.Series(np.array(lab["classes"], dtype=object)[lab["y"]], index=groups.index))
    meta = {"pump_by_class": {str(g): {str(c): int(v) for c, v in row.items()} for g, row in ct.iterrows()},
            "n_spectra": int(len(spectra)), "n_bins": int(spectra.shape[1]), "n_pumps": int(feats["esp_id"].nunique()),
            "classes": lab["classes"], "class_counts": {c: int((lab["y"] == i).sum()) for i, c in enumerate(lab["classes"])},
            "pumps_per_class": pumps_per_class, "fail_prevalence": float(lab["fail"].mean()),
            "excluded_labels": list(cfg["espset"].get("exclude_labels") or []),
            "feature_columns": [c for c in feats.columns if c not in FEATURE_EXCLUDE]}
    return ecfg, feats, lab, pool_x, pool_c, meta


def _fingerprint(cfg: Dict, ecfg: Dict, meta: Dict) -> str:
    """Identifies everything that changes a fold's result, so cached folds are never reused after a config change."""
    blob = json.dumps({"exclude": cfg["espset"].get("exclude_labels") or [], "normal": cfg["espset"].get("normal_labels"),
                       "e": {k: ecfg.get(k) for k in ("split", "pool_bins", "xgb_pool_bins", "xgb", "cnn")},
                       "counts": meta["class_counts"], "n": meta["n_spectra"]}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def run_repeated(cfg: Dict, raw_dir: Path, out_dir: Path, seeds: Optional[int] = None, log: Callable = print) -> Dict:
    ecfg, feats, lab, pool_x, pool_c, meta = _prepare(cfg, raw_dir)
    fp = _fingerprint(cfg, ecfg, meta)
    log(f"ESPset: {meta['n_spectra']} spectra x {meta['n_bins']} bins, {meta['n_pumps']} pumps, classes {meta['class_counts']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: List[Dict] = []
    for s in range(int(seeds or ecfg["n_seeds"])):
        p = out_dir / f"seed{s}.json"
        if p.exists():
            old = json.load(open(p))
            if old.get("fingerprint") == fp:
                runs.append(old); continue
            log(f"[espset seed {42 + s}] cached result is from a different config: recomputing")
        r = run_seed(feats, lab, pool_x, pool_c, 42 + s, ecfg)
        r["fingerprint"] = fp
        json.dump(r, open(p, "w"), indent=1)
        runs.append(r)
        log(f"[espset seed {42 + s}] " + "  ".join(f"{m}: AUPRC {r['models'][m]['auprc']:.3f}" for m in MODELS))
    summary = aggregate(runs)
    json.dump({"meta": meta, "summary": summary}, open(out_dir / "summary.json", "w"), indent=1, default=float)
    (out_dir / "tables.md").write_text(markdown(summary, meta))
    return {"meta": meta, "summary": summary}


def run_lopo(cfg: Dict, raw_dir: Path, out_dir: Path, log: Callable = print) -> Dict:
    ecfg, feats, lab, pool_x, pool_c, meta = _prepare(cfg, raw_dir)
    fp = _fingerprint(cfg, ecfg, meta)
    log(f"ESPset LOPO: {meta['n_spectra']} spectra, {meta['n_pumps']} pumps, classes {meta['class_counts']}, "
        f"pumps per class {meta['pumps_per_class']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    folds: Dict[str, Dict] = {}
    pumps = sorted(feats["esp_id"].astype(str).unique(), key=lambda s: (len(s), s))
    for pump in pumps:
        jp, npz = out_dir / f"fold_pump{pump}.json", out_dir / f"fold_pump{pump}.npz"
        if jp.exists() and npz.exists():
            if json.load(open(jp)).get("fingerprint") == fp:
                folds[pump] = dict(np.load(npz)); continue
            log(f"[pump {pump}] cached fold is from a different config: recomputing")
        rec, arrays = run_lopo_fold(pump, feats, lab, pool_x, pool_c, ecfg)
        rec["fingerprint"] = fp
        np.savez(npz, **arrays); json.dump(rec, open(jp, "w"), indent=1)
        folds[pump] = arrays
        log(f"[pump {pump} held out, n={rec['n_test']}] " + "  ".join(
            f"{m}: {auprc((arrays['y'] > 0).astype(int), 1 - arrays['P_' + m][:, 0]):.3f}" for m in MODELS) + f"  ({rec['seconds']:.0f}s)")
    res = pooled_metrics(feats, lab, folds, int(ecfg.get("bootstrap", 1000)))
    json.dump({"meta": meta, "result": res}, open(out_dir / "summary.json", "w"), indent=1, default=float)
    (out_dir / "tables.md").write_text(lopo_markdown(res, meta))
    return {"meta": meta, "result": res}


def run(cfg: Dict, raw_dir: Path, out_dir: Path, seeds: Optional[int] = None, log: Callable = print,
        protocol: Optional[str] = None) -> Dict:
    protocol = protocol or cfg["espset"]["experiment"].get("protocol", "lopo")
    if protocol == "lopo":
        return run_lopo(cfg, raw_dir, out_dir / "lopo", log)
    if protocol == "repeated":
        return run_repeated(cfg, raw_dir, out_dir / "repeated", seeds, log)
    raise ValueError(f"unknown espset.experiment.protocol {protocol!r} (lopo | repeated)")

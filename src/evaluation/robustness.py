"""Objective (d): robustness and generalisability under Nigerian operational conditions.

Three kinds of evidence, which are NEVER pooled, because they support different claims:

1. severity sweep  (`stress_sweep`)   -- a trained model is scored on clean held-out SOURCE windows that are
   re-perturbed by one stressor (or all) at severity 0, 0.5, 1, 2, 3 x the Table 3.9a magnitudes. Severity 1 is the
   dissertation's nominal condition. Shows how performance degrades. SIMULATED conditions.
2. unseen stressors (`scripts/run_robustness.py --protocol loso`) -- the model is trained on a corpus built WITHOUT one
   stressor and scored on that stressor. Shows whether alignment generalises beyond the perturbations it saw.
   SIMULATED conditions.
3. field validation (`src/evaluation/field_validation.py`) -- zero-shot scoring on independently sourced data.
   This is the only evidence that supports "validated on Nigerian operational data".

`claim_level` derives the wording a result permits from what was actually run. Nothing here is a hard-coded result.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.augmentation import NigerianAugmentor
from ..data.preprocess import Normalizer
from ..data.schema import CHANNELS, DATASETS, DATASET_ID, N_CHANNELS, OFFSETS, STRESSORS, to_unified
from .metrics import auprc, score_rows, validation_threshold

DEFAULT_SEVERITIES = (0.0, 0.5, 1.0, 2.0, 3.0)


def scaled_aug_cfg(aug_cfg: Dict, stressor: str, severity: float) -> Dict:
    """Copy of the augmentation config with one stressor's MAGNITUDE multiplied by `severity` (1 = Table 3.9a).

    Only magnitudes are scaled; timing and block structure keep their nominal values. Severity 0 is handled by the
    caller (the window is left untouched)."""
    c = copy.deepcopy(aug_cfg)
    s = float(severity)
    if stressor == "humidity":
        c["humidity"]["drift_bound"] *= s
        c["humidity"]["sigma_range"] = [v * s for v in c["humidity"]["sigma_range"]]
    elif stressor == "dropout":
        c["dropout"]["fraction_range"] = {d: [min(0.9, v * s) for v in r] for d, r in c["dropout"]["fraction_range"].items()}
    elif stressor == "sabotage":
        c["sabotage"]["prob"] = min(1.0, c["sabotage"]["prob"] * s)
    elif stressor == "corrosion":
        base = c["corrosion"].get("magnitude_range", [0.03, 0.15])
        c["corrosion"]["magnitude_range"] = [v * s for v in base]
        c["corrosion"]["hf_attenuation"] = [min(0.95, v * s) for v in c["corrosion"]["hf_attenuation"]]
    elif stressor == "sampling":
        c["sampling"]["factors"] = sorted({max(2, int(round(f * s))) for f in c["sampling"]["factors"]})
    elif stressor == "wave":
        c["wave"]["amplitude"] *= s
    else:
        raise ValueError(f"unknown stressor {stressor!r}; expected one of {STRESSORS}")
    return c


def _dataset_of(bundle, row: int) -> str:
    inv = {v: k for k, v in DATASET_ID.items()}
    return inv[int(bundle.dataset[row])]


def perturb_rows(bundle, meta: Dict, aug_cfg: Dict, rows: np.ndarray, stressor: str, severity: float,
                 seed: int = 0) -> Dict[str, np.ndarray]:
    """Re-perturb clean normalised windows. Returns {"X": float32 [n, T, C], "applicable": bool [n]}.

    Each window is mapped back to raw units with the dataset's source normaliser, perturbed, then clipped and
    normalised with the SAME statistics, so the shift is not normalised away. `stressor` may be "all"."""
    X = bundle.X.numpy()[rows].copy()
    applicable = np.zeros(len(rows), dtype=bool)
    if severity == 0:
        return {"X": X, "applicable": np.ones(len(rows), dtype=bool)}
    names = [stressor] if stressor != "all" else list(STRESSORS)
    cfgs = {n: scaled_aug_cfg(aug_cfg, n, severity) for n in names}
    # a separate augmentor per stressor so each uses its own scaled magnitudes
    augs = {n: NigerianAugmentor(cfgs[n], seed=seed + 17 * i) for i, n in enumerate(names)}
    nrm = {d: Normalizer.from_dict(meta["normalizers"][d]) for d in meta.get("normalizers", {})}
    for k, r in enumerate(rows):
        d = _dataset_of(bundle, int(r))
        if d not in nrm:
            continue
        o, n = OFFSETS[d], len(CHANNELS[d])
        raw = nrm[d].inverse(X[k][:, o:o + n].astype(np.float64))
        hit = False
        for nm in names:
            if nm not in augs[nm].applicable(d):
                continue
            raw, _ = augs[nm].apply(raw, d, stressors=[nm], force=True)
            hit = True
        if not hit:
            continue
        raw = np.nan_to_num(raw, nan=0.0)
        out = nrm[d].transform(nrm[d].clip(raw))
        X[k] = to_unified(out.astype(np.float32), d)
        applicable[k] = True
    return {"X": X.astype(np.float32), "applicable": applicable}


def _cluster_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, B: int, seed: int) -> List[float]:
    """95% percentile CI of AUPRC, resampling whole groups (engines / wells / machines), never single windows."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ug]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(auprc(y[idx], p[idx]))
    if len(vals) < max(20, B // 10):
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def stress_sweep(trained, bundle, meta: Dict, cfg: Dict, stressors: Optional[Sequence[str]] = None,
                 severities: Sequence[float] = DEFAULT_SEVERITIES, split: str = "test", seed: int = 0,
                 bootstrap: int = 200, aug_cfg: Optional[Dict] = None) -> Dict:
    """Score `trained` on clean held-out source windows perturbed at each (stressor, severity).

    Result: out[dataset][stressor][severity] = {n, auprc, auprc_ci95, f1, rul_rmse, retention}. `retention` is
    auprc / auprc at severity 0 for the same dataset and rows. Datasets for which a stressor is not in the
    Table 3.9b matrix are omitted for that stressor. The threshold is fixed from validation labels once, so it is
    never re-tuned on the perturbed data. `aug_cfg` lets a caller use the FULL stressor matrix even when the model
    was trained on a corpus built with a reduced one."""
    aug_cfg = aug_cfg or cfg["augmentation"]
    stressors = list(stressors or (list(STRESSORS) + ["all"]))
    thr = validation_threshold(trained, bundle)
    rows_all = bundle.idx(split, domain=0)
    out: Dict = {"threshold": thr, "severities": list(severities), "split": split, "datasets": {}}
    for d in bundle.present_datasets():
        if meta.get("datasets", {}).get(d, {}).get("input_axis") == "frequency":
            continue                                   # no time axis, no time-domain stressor (see espset docs)
        rows = rows_all[bundle.dataset[rows_all] == DATASET_ID[d]]
        if len(rows) == 0:
            continue
        y = bundle.fail[rows].numpy()
        groups = np.asarray(bundle.group)[rows].astype(str)
        res: Dict = {}
        for st in stressors:
            names = [st] if st != "all" else list(STRESSORS)
            if not any(n in NigerianAugmentor(aug_cfg).applicable(d) for n in names):
                continue
            per: Dict = {}
            clean_auprc = None
            for sev in severities:
                pert = perturb_rows(bundle, meta, aug_cfg, rows, st, sev, seed=seed)
                pred = trained.predict(torch.from_numpy(pert["X"]), bundle.dataset[rows])
                sub = {"fail_prob": pred["fail_prob"], "rul": pred["rul"]}
                sc = score_rows(sub, bundle, rows, thr)
                a = sc["auprc"]
                if sev == 0:
                    clean_auprc = a
                per[str(sev)] = {
                    "n": sc["n"], "auprc": a, "f1": sc["f1"], "rul_rmse": sc["rul_rmse"],
                    "auprc_ci95": _cluster_ci(y, pred["fail_prob"], groups, bootstrap, seed) if bootstrap else None,
                    "share_perturbed": float(pert["applicable"].mean()),
                }
            for k, v in per.items():
                v["retention"] = (v["auprc"] / clean_auprc) if clean_auprc and np.isfinite(clean_auprc) and clean_auprc > 0 \
                    else float("nan")
            res[st] = per
        if res:                                        # a dataset with no applicable stressor has nothing to report
            out["datasets"][d] = res
    return out


# ----------------------------------------------------------------------------- reporting
def claim_level(sweep_done: bool, loso_done: bool, field: Optional[Dict]) -> Dict:
    """What objective (d) may honestly claim, derived from the evidence that was actually produced."""
    f_status = (field or {}).get("status", "not_run")
    if f_status == "ok" and (field or {}).get("independent") and (field or {}).get("enough_assets"):
        level = "independent_field_validation"
        wording = ("Evaluated zero-shot on independently sourced operational data "
                   f"({field['n_assets']} assets) in addition to simulated stressor tests.")
    elif sweep_done or loso_done:
        level = "simulated_only"
        wording = ("Robustness to Nigerian operating conditions is demonstrated under physics-informed simulated "
                   "stressors applied to public datasets. No independently sourced Nigerian operational data was "
                   "evaluated, so field generalisability is NOT claimed.")
    else:
        level = "none"
        wording = "No robustness evidence has been produced."
    return {"level": level, "permitted_wording": wording, "sweep": sweep_done, "unseen_stressors": loso_done,
            "field_status": f_status}


def aggregate_sweeps(per_seed: List[Dict]) -> Dict:
    """Mean/sd across seeds of auprc and retention for every (dataset, stressor, severity)."""
    from .stats import summarise
    agg: Dict = {}
    if not per_seed:
        return agg
    for d, st_map in per_seed[0]["datasets"].items():
        agg[d] = {}
        for st, sev_map in st_map.items():
            agg[d][st] = {}
            for sev in sev_map:
                vals = [s["datasets"].get(d, {}).get(st, {}).get(sev, {}) for s in per_seed]
                agg[d][st][sev] = {m: summarise([v.get(m, np.nan) for v in vals]) for m in ("auprc", "retention", "rul_rmse")}
    return agg


def sweep_markdown(agg: Dict, title: str) -> str:
    lines = [f"### {title}", ""]
    for d, st_map in agg.items():
        if not st_map:
            continue
        sevs = list(next(iter(st_map.values())).keys())
        lines += [f"**{d}** — AUPRC (mean ± sd across seeds) and retention vs clean", "",
                  "| stressor | " + " | ".join(f"x{s}" for s in sevs) + " |", "|---|" + "---|" * len(sevs)]
        for st, sev_map in st_map.items():
            cells = []
            for s in sevs:
                a, r = sev_map[s]["auprc"], sev_map[s]["retention"]
                cells.append("n/a" if not a["n"] or np.isnan(a["mean"]) else
                             f"{a['mean']:.3f}±{a['sd']:.3f} ({r['mean'] * 100:.0f}%)")
            lines.append(f"| {st} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)

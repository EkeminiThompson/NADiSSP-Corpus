#!/usr/bin/env python
"""TreeSHAP analysis of the XGBoost stage of the NADIP ensemble (exact TreeSHAP via xgboost pred_contribs).

SCOPE (read this): the explained model is the XGBoost classifier/regressor whose input is
[transformer embedding z | interpretable window features | transformer RUL]. The embedding and the neural
RUL are inputs to XGBoost, so what is explained is how XGBoost uses them, NOT how the transformer computes them.
The final prediction is a 50/50 blend of transformer and XGBoost outputs; only the XGBoost half is attributed.

Outputs per run: global importance (per seed and mean), local cases, subgroup importance, stability across seeds
and across row subsamples, pairwise interactions, additivity check (SHAP sum == model output) and a deletion
faithfulness test (masking top-ranked features vs random features).

    python scripts/run_treeshap.py --config <cfg> --seeds 42 43 --set paths.processed_dir=.. --set paths.checkpoint_dir=.. \
        --output-dir experiments/<new>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _boot  # noqa: F401
import numpy as np
import torch
import xgboost as xgb
from scipy.stats import spearmanr

from src.config import add_common_args, load_config
from src.data.schema import DATASETS
from src.evaluation.cpu_benchmark import load_trained_for_inference
from src.evaluation.explain import _category
from src.evaluation.features import window_features
from src.experiment.provenance import write_checksums, write_json
from src.pipeline import get_bundle


def build(trained, bundle, rows):
    X = bundle.X[torch.from_numpy(rows)]
    ids = bundle.dataset[rows]
    out = trained.predict(X, ids)
    feats, fnames = window_features(X.numpy(), ids)
    Z = np.concatenate([out["z"], feats, out["transformer_rul"][:, None]], axis=1).astype(np.float32)
    d = out["z"].shape[1]
    names = [f"embedding_{i}" for i in range(d)] + fnames + ["transformer_rul"]
    return Z, names, d, out


def contribs(model, Z):
    return model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)       # (n, F+1); last col = bias


def grouped(sv, names, d):
    """mean |SHAP| per interpretable feature plus one pooled 'embedding' row."""
    m = np.abs(sv[:, :-1]).mean(0)
    rows = {f"embedding ({d} dims, pooled)": float(m[:d].sum())}
    rows.update({names[j]: float(m[j]) for j in range(d, len(names))})
    return rows


def rank_corr(a: dict, b: dict, keys):
    x, y = [a[k] for k in keys], [b[k] for k in keys]
    return float(spearmanr(x, y)[0])


def topk(a: dict, k):
    return set(sorted(a, key=lambda n: -a[n])[:k])


def deletion_test(model, Z, names, d, sv, k, rng, baseline, target):
    """Prediction change when the top-k (by mean|SHAP|) interpretable features are set to their baseline,
    versus the same number of randomly chosen interpretable features."""
    imp = np.abs(sv[:, :-1]).mean(0)
    cand = np.arange(d, len(names))
    top = cand[np.argsort(-imp[cand])[:k]]
    def predict(M):
        return model.predict_proba(M)[:, 1] if target == "clf" else model.predict(M)
    base = predict(Z)
    Zt = Z.copy(); Zt[:, top] = baseline[top]
    rand_changes = []
    for _ in range(20):
        Zr = Z.copy(); pick = rng.choice(cand, size=k, replace=False); Zr[:, pick] = baseline[pick]
        rand_changes.append(float(np.abs(predict(Zr) - base).mean()))
    return {"k": k, "mean_abs_change_top_k": float(np.abs(predict(Zt) - base).mean()),
            "mean_abs_change_random_k": float(np.mean(rand_changes)), "random_sd": float(np.std(rand_changes, ddof=1))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-rows", type=int, default=2000)
    ap.add_argument("--interaction-rows", type=int, default=250)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=False)
    bundle, meta = get_bundle(cfg)
    rng = np.random.default_rng(0)
    test = bundle.idx("test")
    sample = np.sort(rng.choice(test, size=min(a.max_rows, len(test)), replace=False))
    train_src = bundle.idx("train", domain=0)
    result = {"scope": __doc__.split("SCOPE")[1].split("Outputs per run")[0].strip(), "seeds": a.seeds,
              "n_test_rows": int(len(sample)), "targets": {}}
    for target in ("clf", "reg"):
        per_seed, additivity, deletions, local, subgroup, interact = {}, [], [], {}, {}, {}
        for s in a.seeds:
            trained = load_trained_for_inference(cfg, bundle, meta, s)
            model = trained.xgb.get(target) if trained.xgb else None
            if model is None:
                continue
            rows = sample if target == "clf" else sample[bundle.has_rul[torch.from_numpy(sample)].numpy().astype(bool)]
            Z, names, d, outp = build(trained, bundle, rows)
            sv = contribs(model, Z)
            margin = model.get_booster().predict(xgb.DMatrix(Z), output_margin=True)
            additivity.append(float(np.abs(sv.sum(1) - margin).max()))
            native = model.predict_proba(Z)[:, 1] if target == "clf" else model.predict(Z)
            link = 1 / (1 + np.exp(-sv.sum(1))) if target == "clf" else sv.sum(1)
            additivity[-1] = max(additivity[-1], float(np.abs(link - native).max()))
            per_seed[s] = grouped(sv, names, d)
            Ztr, _, _, _ = build(trained, bundle, train_src[:2000])
            deletions.append({"seed": s, **deletion_test(model, Z, names, d, sv, 10, np.random.default_rng(s), np.median(Ztr, 0), target)})
            if s == a.seeds[0]:
                y = bundle.fail[torch.from_numpy(rows)].numpy(); p = outp["fail_prob"]
                picks = {"highest_risk_true_positive": np.flatnonzero(y == 1)[np.argmax(p[y == 1])] if (y == 1).any() else None,
                         "false_negative_lowest_risk_failure": np.flatnonzero(y == 1)[np.argmin(p[y == 1])] if (y == 1).any() else None,
                         "highest_risk_false_positive": np.flatnonzero(y == 0)[np.argmax(p[y == 0])] if (y == 0).any() else None,
                         "lowest_risk_negative": np.flatnonzero(y == 0)[np.argmin(p[y == 0])] if (y == 0).any() else None}
                for case, i in picks.items():
                    if i is None:
                        continue
                    order = [j for j in np.argsort(-np.abs(sv[i, :-1])) if j >= d][:8]
                    local[case] = {"row": int(rows[i]), "dataset": DATASETS[int(bundle.dataset[rows[i]])],
                                   "domain": "target" if bundle.domain[rows[i]] == 1 else "source", "true_failure": int(y[i]),
                                   "ensemble_fail_prob": float(p[i]), "xgboost_model_output": float(native[i]),
                                   "bias": float(sv[i, -1]), "embedding_pooled_contribution": float(sv[i, :d].sum()),
                                   "top_interpretable_contributions": [{"feature": names[j], "value": float(Z[i, j]), "shap": float(sv[i, j])} for j in order]}
                # subgroups
                groups = {"cmapss": bundle.dataset[rows] == 0, "w3": bundle.dataset[rows] == 2 if len(DATASETS) > 2 else bundle.dataset[rows] == 1}
                groups = {n: (bundle.dataset[rows] == DATASETS.index(n)) for n in ("cmapss", "w3") if n in DATASETS}
                groups.update({"source_domain": bundle.domain[rows] == 0, "target_domain": bundle.domain[rows] == 1})
                for gname, mask in groups.items():
                    if mask.sum() >= 30:
                        g = grouped(sv[mask], names, d)
                        subgroup[gname] = {"n_rows": int(mask.sum()), "top": sorted(g.items(), key=lambda kv: -kv[1])[:8]}
                # interactions on a small subsample
                sub = rng.choice(len(Z), size=min(a.interaction_rows, len(Z)), replace=False)
                inter = model.get_booster().predict(xgb.DMatrix(Z[sub]), pred_interactions=True)[:, :-1, :-1]
                pooled = np.concatenate([inter[:, :d, :].sum(1, keepdims=True), inter[:, d:, :]], axis=1)
                pooled = np.concatenate([pooled[:, :, :d].sum(2, keepdims=True), pooled[:, :, d:]], axis=2)
                labels = [f"embedding ({d} dims, pooled)"] + names[d:]
                M = np.abs(pooled).mean(0); np.fill_diagonal(M, 0)
                iu = np.dstack(np.unravel_index(np.argsort(-M, axis=None)[:20], M.shape))[0]
                seen, pairs = set(), []
                for i, j in iu:
                    key = tuple(sorted((int(i), int(j))))
                    if key in seen:
                        continue
                    seen.add(key); pairs.append({"a": labels[key[0]], "b": labels[key[1]], "mean_abs_interaction": float(M[key[0], key[1]] * 2)})
                interact = {"n_rows": int(len(sub)), "top_pairs": pairs[:10],
                            "note": "off-diagonal SHAP interaction values; embedding dimensions pooled"}
        if not per_seed:
            result["targets"][target] = {"note": "no XGBoost model of this kind in the checkpoints"}
            continue
        keys = sorted(next(iter(per_seed.values())))
        mean_imp = {k: float(np.mean([per_seed[s][k] for s in per_seed])) for k in keys}
        total = sum(mean_imp.values())
        table = [{"rank": i + 1, "feature": k, "category": "embedding" if k.startswith("embedding") else _category(k),
                  "mean_abs_shap": v, "pct": 100 * v / total, "sd_across_seeds": float(np.std([per_seed[s][k] for s in per_seed], ddof=1)) if len(per_seed) > 1 else None}
                 for i, (k, v) in enumerate(sorted(mean_imp.items(), key=lambda kv: -kv[1]))]
        stab = {}
        ss = sorted(per_seed)
        if len(ss) > 1:
            pairs = [(ss[i], ss[j]) for i in range(len(ss)) for j in range(i + 1, len(ss))]
            top_keys = [k for k in keys if not k.startswith("embedding")]
            stab = {"pairwise_spearman_mean_abs_shap": [rank_corr(per_seed[x], per_seed[y], top_keys) for x, y in pairs],
                    "pairwise_top10_overlap": [len(topk({k: per_seed[x][k] for k in top_keys}, 10) & topk({k: per_seed[y][k] for k in top_keys}, 10)) for x, y in pairs],
                    "note": "interpretable features only; seeds are independent trainings (different embeddings), so agreement is not guaranteed"}
        result["targets"][target] = {"global": table[:25], "by_seed_top5": {str(s): sorted(per_seed[s].items(), key=lambda kv: -kv[1])[:5] for s in per_seed},
                                     "additivity_max_abs_error_by_seed": additivity, "deletion_faithfulness_by_seed": deletions,
                                     "local_cases": local, "subgroups": subgroup, "interactions": interact, "stability_across_seeds": stab}
        print(target, "top5", [(t["feature"], round(t["pct"], 1)) for t in table[:5]], "additivity", max(additivity), flush=True)
    write_json(result, out / "treeshap.json")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, target, title in zip(axes, ("clf", "reg"), ("Failure classifier (XGBoost)", "RUL regressor (XGBoost)")):
        t = result["targets"].get(target, {}).get("global")
        if not t:
            ax.set_visible(False); continue
        t = t[:12][::-1]
        ax.barh([r["feature"].replace(":", "\n", 1) if len(r["feature"]) > 28 else r["feature"] for r in t], [r["pct"] for r in t], color="#3b6ea5",
                xerr=[(r["sd_across_seeds"] or 0) / sum(x["mean_abs_shap"] for x in result["targets"][target]["global"]) * 100 for r in t], ecolor="#444")
        ax.set_title(title); ax.set_xlabel("share of mean |SHAP| (%), mean over seeds ± SD"); ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("TreeSHAP of the XGBoost stage only (not the transformer)", fontsize=10); fig.tight_layout()
    fig.savefig(out / "treeshap_global.png", dpi=150)
    write_checksums(out)


if __name__ == "__main__":
    main()

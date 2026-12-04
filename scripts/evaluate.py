#!/usr/bin/env python
"""Final evaluation across configured seeds -> results/evaluation.json

Objective 1  input-space shift + pre/post embedding shift (source-only transformer vs NADIP)
Objective 3  AUPRC / RMSE / F1 on the held-out test split, SHAP attribution of the XGBoost ensemble
"""
import argparse
import numpy as np
import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation.diagnostics import domain_report, input_space_report, tsne_embed
from src.evaluation.explain import ensemble_shap
from src.evaluation.metrics import evaluate, validation_threshold, validation_rows
from src.evaluation.stats import summarise
from src.pipeline import dump, get_bundle, seeds_for
from src.training.runner import train_variant
from src.training.variants import VARIANTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=None, help="run one seed; by default evaluate all configured seeds")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    bundle, meta = get_bundle(cfg)
    seeds = [a.seed] if a.seed is not None else seeds_for(cfg)
    ck = resolve_path(cfg, "checkpoint_dir")
    input_shift = input_space_report(bundle, cfg)
    per_seed = {}
    representative = {}

    for i, seed in enumerate(seeds):
        print(f"=== evaluation seed {seed} ({i + 1}/{len(seeds)})")
        full = train_variant(cfg, bundle, meta, VARIANTS["full_nadip"], seed, ckpt_root=ck)
        src = train_variant(cfg, bundle, meta, VARIANTS["source_only_transformer"], seed, ckpt_root=ck)
        full_source_threshold = validation_threshold(full, bundle, source_only=True)
        src_source_threshold = validation_threshold(src, bundle, source_only=True)
        full_target_threshold = validation_threshold(full, bundle, source_only=False, target_only=True)
        src_target_threshold = validation_threshold(src, bundle, source_only=False, target_only=True)
        full_eval = evaluate(full, bundle, "test", threshold=full_source_threshold)
        src_eval = evaluate(src, bundle, "test", threshold=src_source_threshold)
        full_target_cal = evaluate(full, bundle, "test", threshold=full_target_threshold)
        src_target_cal = evaluate(src, bundle, "test", threshold=src_target_threshold)
        shift = domain_report(src, full, bundle, cfg, seed=seed, tsne=(i == 0))
        per_seed[str(seed)] = {
            "full_nadip": full_eval,
            "source_only_transformer": src_eval,
            "full_nadip_target_calibrated": full_target_cal,
            "source_only_transformer_target_calibrated": src_target_cal,
            "thresholds": {
                "full_source_only": full_source_threshold,
                "full_target_calibrated": full_target_threshold,
                "source_only_transformer_source_only": src_source_threshold,
                "source_only_transformer_target_calibrated": src_target_threshold,
            },
            "embedding_shift": shift,
            "stage_history": {k: (h[-1] if h else None) for k, h in full.history.items()},
        }
        if i == 0:
            representative = {"full": full, "source": src, "seed": seed}

    def model_summary(model_key):
        result = {}
        for scope in ("overall", "target", "source"):
            metrics = {}
            for metric in ("auprc", "f1", "rul_rmse"):
                values = []
                for rec in per_seed.values():
                    evaluation = rec[model_key]
                    scores = evaluation["overall"] if scope == "overall" else evaluation["by_domain"].get(scope, {})
                    values.append(scores.get(metric, np.nan))
                metrics[metric] = summarise(values)
            result[scope] = metrics
        return result

    embedding_summary = {}
    for field in ("pre_source_only", "post_adapted"):
        embedding_summary[field] = {}
        metrics = ["mmd", "w1_sinkhorn", "w1_1d_mean", "discriminator_accuracy"]
        if field == "post_adapted":
            metrics.append("model_discriminator_accuracy")
        for metric in metrics:
            embedding_summary[field][metric] = summarise([
                rec["embedding_shift"].get(field, {}).get(metric, np.nan) for rec in per_seed.values()
            ])
    embedding_summary["reduction"] = {
        metric: summarise([rec["embedding_shift"].get("reduction", {}).get(metric, np.nan)
                           for rec in per_seed.values()])
        for metric in ("mmd", "w1_sinkhorn", "w1_1d_mean")
    }

    first_seed = representative["seed"]
    full, src = representative["full"], representative["source"]
    test_target = bundle.idx("test", 1)
    res = {
        "seeds": seeds,
        "corpus": {k: meta[k] for k in ("n_total", "n_source", "n_target", "split_counts", "shortfalls", "missing_datasets")},
        "input_space_shift": input_shift,
        "per_seed": per_seed,
        "summary": {
            "n_seeds": len(seeds),
            "full_nadip": model_summary("full_nadip"),
            "source_only_transformer": model_summary("source_only_transformer"),
            "full_nadip_target_calibrated": model_summary("full_nadip_target_calibrated"),
            "source_only_transformer_target_calibrated": model_summary("source_only_transformer_target_calibrated"),
            "threshold_protocol": {
                "primary": "source-validation-only",
                "secondary": "target-validation-only using retained target labels",
                "target_label_fraction": float(cfg["data"].get("target_label_fraction", 0.0)),
                "n_source_validation_labels": int(len(validation_rows(bundle, source_only=True))),
                "n_target_validation_labels": int(len(validation_rows(bundle, target_only=True))),
            },
            "embedding_shift": embedding_summary,
        },
        # Preserve first-seed fields for older downstream readers; use summary for thesis tables.
        "seed": first_seed,
        "full_nadip": per_seed[str(first_seed)]["full_nadip"],
        "source_only_transformer": per_seed[str(first_seed)]["source_only_transformer"],
        "embedding_shift": per_seed[str(first_seed)]["embedding_shift"],
        "shap_classifier": ensemble_shap(full, bundle, test_target, "clf"),
        "shap_regressor": ensemble_shap(
            full, bundle, test_target[bundle.has_rul[test_target].numpy()], "reg"
        ),
        "stage_history": per_seed[str(first_seed)]["stage_history"],
        "targets_not_results": cfg["evaluation"]["targets"],
    }
    out = resolve_path(cfg, "results_dir")
    dump(res, out / "evaluation.json")

    # t-SNE is a descriptive figure for the first seed only; quantitative shift summaries use every seed.
    fig = out / "figures_data"
    fig.mkdir(parents=True, exist_ok=True)
    rows = bundle.idx("test")
    for label, trained in (("pre", src), ("post", full)):
        pred = trained.predict(bundle.X[rows], bundle.dataset[rows])
        source_mask = bundle.domain[rows] == 0
        z = (pred["z"] - pred["z"][source_mask].mean(0)) / (pred["z"][source_mask].std(0) + 1e-8)
        emb, idx = tsne_embed(z, first_seed)
        np.savez_compressed(fig / f"tsne_{label}.npz", emb=emb, domain=bundle.domain[rows][idx],
                            rul=bundle.rul[rows].numpy()[idx], dataset=bundle.dataset[rows][idx])

    a = res["summary"]["full_nadip"]["target"]["auprc"]
    r = res["summary"]["full_nadip"]["target"]["rul_rmse"]
    print(f"target test over {len(seeds)} seed(s): AUPRC={a['mean']:.3f} ± {a['sd']:.3f}; "
          f"RUL RMSE={r['mean']:.2f} ± {r['sd']:.2f}")

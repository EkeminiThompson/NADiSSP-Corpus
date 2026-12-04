#!/usr/bin/env python
"""Objective 4 (Tables 3.20 / 4.10-4.12): packet-loss curve, outage + EWC recovery, ONNX export and latency.

Writes results/deployment.json and models/nadip.onnx (+ nadip_int8.onnx).
"""
import argparse
import _boot  # noqa: F401
import torch
from src.config import ROOT, add_common_args, load_config, resolve_path
from src.evaluation import deployment as dp
from src.evaluation.metrics import validation_threshold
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
    dep = cfg["deployment"]
    rows = bundle.idx("test", 1)
    if len(rows) == 0:
        raise RuntimeError("No held-out target-domain test rows are available for deployment evaluation.")

    per_seed = {}
    representative = None
    for i, seed in enumerate(seeds):
        print(f"=== deployment seed {seed} ({i + 1}/{len(seeds)})")
        trained = train_variant(cfg, bundle, meta, VARIANTS["full_nadip"], seed,
                                ckpt_root=resolve_path(cfg, "checkpoint_dir"))
        threshold = validation_threshold(trained, bundle)
        packet = dp.packet_loss_curve(trained, bundle, rows, threshold, dep["packet_loss_rates"], seed,
                                      dep["zero_fill_above_loss"])
        outage = {
            key: dp.simulate_outage(trained, bundle, hours, cfg, seed)
            for key, hours in dep["outage_windows"].items()
        }
        per_seed[str(seed)] = {
            "threshold_from_validation": threshold,
            "packet_loss": packet,
            "outage_recovery": outage,
        }
        if i == 0:
            representative = trained

    packet_summary = []
    for i, rate in enumerate(dep["packet_loss_rates"]):
        row = {
            "packet_loss": rate,
            "imputation": per_seed[str(seeds[0])]["packet_loss"][i]["imputation"],
        }
        for metric in ("auprc", "f1", "rul_rmse", "auprc_drop_pct"):
            row[metric] = summarise([rec["packet_loss"][i][metric] for rec in per_seed.values()])
        packet_summary.append(row)

    outage_summary = {}
    for key in dep["outage_windows"]:
        recs = [rec["outage_recovery"][key] for rec in per_seed.values()]
        summary = {}
        for metric in ("drift_strength_std", "buffer_rows", "auprc_before_outage", "auprc_at_reconnection",
                       "epochs_to_recovery", "auprc_after_recovery"):
            summary[metric] = summarise([r.get(metric) for r in recs])
        summary["recovery_curve"] = []
        for epoch in range(dep["recovery_max_epochs"]):
            summary["recovery_curve"].append({
                "epoch": epoch + 1,
                "auprc": summarise([
                    r["recovery_curve"][epoch]["auprc"]
                    for r in recs if len(r.get("recovery_curve", [])) > epoch
                ]),
            })
        outage_summary[key] = summary

    # ONNX parity and latency depend on architecture/host, so benchmark the first seed once.
    out = ROOT / "models"
    onnx = dp.export_onnx(representative, out / "nadip.onnx", bundle.T, bundle.C)
    int8 = dp.quantize_int8(onnx, out / "nadip_int8.onnx")
    onnx_metrics = {
        "parity_fp32": dp.onnx_parity(representative, onnx, bundle.X[torch.from_numpy(rows[:16])]),
        "latency_fp32": dp.benchmark_onnx(onnx, bundle.T, bundle.C, dep["latency_repeats"]),
        "latency_int8": dp.benchmark_onnx(int8, bundle.T, bundle.C, dep["latency_repeats"]),
        "auprc_fp32": dp.onnx_auprc(onnx, bundle, rows),
        "auprc_int8": dp.onnx_auprc(int8, bundle, rows),
        "seed": seeds[0],
    }
    res = {
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            "n_seeds": len(seeds),
            "packet_loss": packet_summary,
            "outage_recovery": outage_summary,
        },
        # Preserve first-seed threshold for older readers.
        "seed": seeds[0],
        "threshold_from_validation": per_seed[str(seeds[0])]["threshold_from_validation"],
        "packet_loss": packet_summary,
        "outage_recovery": outage_summary,
        "onnx": onnx_metrics,
    }
    dump(res, resolve_path(cfg, "results_dir") / "deployment.json")
    for row in packet_summary:
        auc = row["auprc"]
        print(f"loss {row['packet_loss']:.0%} [{row['imputation']}]: "
              f"AUPRC={auc['mean']:.3f} ± {auc['sd']:.3f}")
    print("latency (first-seed model, this host):",
          {k: round(onnx_metrics["latency_fp32"][k], 2) for k in ("mean_ms", "p95_ms")})

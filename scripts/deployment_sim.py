#!/usr/bin/env python
"""Held-out robustness evaluation (packet loss, supervised outage adaptation + EWC).

Requires existing full_nadip checkpoints; does not retrain base models.
Packet-loss evaluation is inference-only. Outage recovery fine-tunes the Transformer
using a labelled target-validation adaptation buffer and a disjoint monitor split.
Held-out test labels are excluded from checkpoint selection. The primary F1 threshold
is chosen on source-validation labels only. ONNX export is recorded, not parity-validated.

Usage:
    python scripts/deployment_sim.py \\
        --config configs/mac_cpu_experiment.yaml \\
        --seeds 42 43 44 \\
        --output-dir results/objective4_deployment_20261205 \\
        --set paths.processed_dir=data/processed_candidate_v5 \\
        --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed \\
        --set paths.results_dir=results/nadip_mac_cpu_multiseed

Writes <output-dir>/deployment.json (or <results_dir>/deployment.json when omitted). Refuses to overwrite an existing output unless `--overwrite-output` is passed. Never touches results_pump_only/.
"""
import argparse
import json
import sys

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation import deployment as dp
from src.evaluation.metrics import best_f1_threshold
from src.pipeline import dump, get_bundle
from src.evaluation.cpu_benchmark import load_trained_for_inference, resolve_output_path


def _source_val_threshold(trained, bundle) -> float:
    """Primary threshold: source-validation labels only. Never test labels."""
    rows = bundle.idx("val", domain=0, labelled=True)
    if len(rows) == 0:
        raise RuntimeError("No labelled source-validation rows; cannot set primary threshold.")
    out = trained.predict(bundle.X[rows], bundle.dataset[rows])
    return best_f1_threshold(bundle.fail[rows].numpy(), out["fail_prob"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=None, help="single seed (deprecated; prefer --seeds)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--output-dir", default=None, help="Optional isolated directory for deployment.json")
    ap.add_argument("--overwrite-output", action="store_true", help="Allow replacing an existing deployment.json")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    output_path = resolve_output_path(a.output_dir, resolve_path(cfg, "results_dir"), "deployment.json", a.overwrite_output)
    seeds = a.seeds or ([a.seed] if a.seed is not None else [int(cfg["seed"])])

    try:
        bundle, meta = get_bundle(cfg)
    except Exception as e:
        print(json.dumps({"blocker": f"corpus not loadable: {type(e).__name__}: {e}", "measured": False}))
        sys.exit(2)

    dep = cfg["deployment"]
    test_rows = bundle.idx("test")
    per_seed = []
    for seed in seeds:
        try:
            trained = load_trained_for_inference(cfg, bundle, meta, seed)
        except FileNotFoundError as e:
            print(json.dumps({"seed": seed, "blocker": str(e), "measured": False}))
            sys.exit(2)
        thr = _source_val_threshold(trained, bundle)
        rec = {
            "seed": seed,
            "threshold_source_validation": thr,
            "threshold_protocol": "source-validation-only",
            "packet_loss": dp.packet_loss_curve(
                trained, bundle, test_rows, thr,
                dep["packet_loss_rates"], seed,
                dep.get("edge_cache_above_loss", dep.get("zero_fill_above_loss", 0.30)),
            ),
            "outage_recovery": {
                k: dp.simulate_outage(trained, bundle, h, cfg, seed)
                for k, h in dep["outage_windows"].items()
            },
            "onnx": {"status": "not_run", "note": "ONNX is not claimed unless export and benchmark both succeed."},
        }
        # Optional ONNX: record failure, do not claim success.
        try:
            from pathlib import Path
            out_dir = resolve_path(cfg, "results_dir") / "onnx"
            out_dir.mkdir(parents=True, exist_ok=True)
            onnx = dp.export_onnx(trained, out_dir / f"nadip_seed{seed}.onnx", bundle.T, bundle.C)
            rec["onnx"] = {"status": "exported", "path": str(onnx), "scope": "transformer_weibull_neural_component_only; XGBoost ensemble not exported"}
        except Exception as e:
            rec["onnx"] = {"status": "failed", "error": f"{type(e).__name__}: {e}", "scope": "transformer_weibull_neural_component_only; XGBoost ensemble not exported"}
        per_seed.append(rec)

    result = {
        "inference_only": False,
        "packet_loss_inference_only": True,
        "outage_adaptation_protocol": "labelled_target_validation_buffer_supervised_with_disjoint_monitor_split",
        "outage_checkpoint_selection": "best_disjoint_target_validation_monitor_auprc; held-out test excluded",
        "threshold_protocol": "source-validation-only",
        "seeds": seeds,
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
        "note": "Packet loss is inference-only. Outage recovery uses supervised labelled-buffer adaptation. Held-out test windows are used only for fixed baseline/reconnection/final selected-checkpoint evaluation. Simulated conditions, not Nigerian field telemetry. ONNX is exported but parity and latency are not measured here. Economics are not computed here.",
    }
    dump(result, output_path)
    print(json.dumps({"wrote": str(output_path), "seeds": seeds, "onnx": [r["onnx"]["status"] for r in per_seed]}))


if __name__ == "__main__":
    main()

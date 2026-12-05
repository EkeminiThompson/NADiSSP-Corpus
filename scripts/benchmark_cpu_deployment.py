#!/usr/bin/env python
"""CPU-only, inference-only deployment benchmark for Objective 4.

Loads the final Weibull checkpoint and XGBoost ensemble, then measures end-to-end
Trained.predict CPU latency, throughput and peak memory on the host. Never trains.
Fails clearly if the required checkpoint is missing.

Usage (checkpoint must already exist):
    python scripts/benchmark_cpu_deployment.py \\
        --config configs/mac_cpu_experiment.yaml \\
        --seed 42 \\
        --output-dir results/objective4_cpu_benchmark_20261205 \\
        --set paths.processed_dir=data/processed_candidate_v5 \\
        --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

Does not claim ONNX/INT8 results. Refuses to overwrite an existing benchmark JSON unless `--overwrite-output` is passed.
"""
import argparse
import json
import sys

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation.cpu_benchmark import (
    benchmark_trained_cpu, host_info, load_trained_for_inference, model_size_bytes, required_checkpoint,
    resolve_output_path,
)
from src.pipeline import get_bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads; XGBoost uses the saved estimator configuration")
    ap.add_argument("--output-dir", default=None, help="Optional isolated directory for cpu_deployment_benchmark.json")
    ap.add_argument("--overwrite-output", action="store_true", help="Allow replacing an existing benchmark JSON")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    output_path = resolve_output_path(a.output_dir, resolve_path(cfg, "results_dir"), "cpu_deployment_benchmark.json", a.overwrite_output)
    out = {
        "host": host_info(),
        "config": str(a.config),
        "seed": a.seed,
        "inference_only": True,
        "measured": False,
        "blocker": None,
    }
    try:
        bundle, meta = get_bundle(cfg)
    except Exception as e:
        out["blocker"] = f"corpus not loadable: {type(e).__name__}: {e}"
        print(json.dumps(out, indent=2))
        sys.exit(2)

    try:
        trained = load_trained_for_inference(cfg, bundle, meta, a.seed)
    except FileNotFoundError as e:
        out["blocker"] = str(e)
        print(json.dumps(out, indent=2))
        sys.exit(2)

    bench = benchmark_trained_cpu(trained, bundle, bundle.idx('test')[:1], repeats=a.repeats, threads=a.threads)
    out["measured"] = True
    out["end_to_end_cpu"] = bench
    out["model_size_bytes"] = model_size_bytes(trained.model)
    stage = required_checkpoint(resolve_path(cfg, "checkpoint_dir"), a.seed, cfg, meta).parent
    out["checkpoint_files_bytes"] = {p.name: p.stat().st_size for p in list(stage.glob("*.pt")) + list(stage.glob("*.joblib"))}
    out["note"] = "Host-only end-to-end NADiP CPU measurement, including XGBoost when enabled. Not ONNX/INT8 or production-edge hardware."

    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()

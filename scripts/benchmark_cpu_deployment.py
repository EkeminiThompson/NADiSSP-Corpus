#!/usr/bin/env python
"""CPU-only deployment benchmark for Objective 4.

Measures PyTorch inference latency, throughput, peak memory, and model size on the host that runs it.
Does not require ONNX, CUDA, or a full retraining run.

Usage (after a trained checkpoint exists):
    python scripts/benchmark_cpu_deployment.py \
        --config configs/mac_cpu_experiment.yaml \
        --seed 42 \
        --set paths.processed_dir=data/processed_candidate_v5 \
        --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

If no checkpoint is available the script still reports environment details and the exact
command needed to produce a measurement on the user's machine.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation.cpu_benchmark import benchmark_pytorch_cpu, host_info, model_size_bytes
from src.pipeline import get_bundle
from src.training.runner import train_variant
from src.training.variants import VARIANTS


def _host_info() -> dict:
    return host_info()


def _model_size_bytes(model: torch.nn.Module) -> int:
    return model_size_bytes(model)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = {
        "host": _host_info(),
        "config": str(a.config),
        "seed": a.seed,
        "measured": False,
        "blocker": None,
    }
    try:
        bundle, meta = get_bundle(cfg)
    except Exception as e:
        out["blocker"] = f"corpus not loadable: {type(e).__name__}: {e}"
        out["command_to_run_locally"] = (
            "python scripts/benchmark_cpu_deployment.py "
            "--config configs/mac_cpu_experiment.yaml --seed 42 "
            "--set paths.processed_dir=data/processed_candidate_v5 "
            "--set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed"
        )
        print(json.dumps(out, indent=2))
        return

    try:
        trained = train_variant(
            cfg, bundle, meta, VARIANTS["full_nadip"], a.seed,
            ckpt_root=resolve_path(cfg, "checkpoint_dir"),
        )
        if trained.model is None:
            raise RuntimeError("trained model is None")
        bench = benchmark_pytorch_cpu(
            trained.model, bundle.T, bundle.C,
            repeats=a.repeats, threads=a.threads,
        )
        out["measured"] = True
        out["pytorch_cpu"] = bench
        # checkpoint size if present
        ckpt_root = resolve_path(cfg, "checkpoint_dir")
        stage = ckpt_root / "full_nadip" / f"seed{a.seed}"
        if stage.exists():
            sizes = {p.name: p.stat().st_size for p in stage.rglob("*.pt")}
            out["checkpoint_files_bytes"] = sizes
    except Exception as e:
        out["blocker"] = f"{type(e).__name__}: {e}"
        out["command_to_run_locally"] = (
            "python scripts/benchmark_cpu_deployment.py "
            "--config configs/mac_cpu_experiment.yaml --seed 42 "
            "--set paths.processed_dir=data/processed_candidate_v5 "
            "--set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed"
        )

    res_dir = resolve_path(cfg, "results_dir")
    res_dir.mkdir(parents=True, exist_ok=True)
    path = res_dir / "cpu_deployment_benchmark.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

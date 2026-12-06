"""Pure helpers for CPU deployment benchmarking (no training or ONNX dependency)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

try:
    from ..protocol import PROTOCOL_VERSION
except ImportError:  # main may not yet contain the protocol-versioned runner
    PROTOCOL_VERSION = None


def host_info() -> Dict:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "note": "Measured on this host only. Not a measurement of Jetson / Raspberry Pi / A100 / production edge hardware.",
    }


def model_size_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def benchmark_pytorch_cpu(model: nn.Module, window: int, n_channels: int,
                          repeats: int = 50, warmup: int = 5, threads: int = 1) -> Dict:
    """Wall-clock latency of a single forward pass on CPU, batch=1.

    Peak memory is measured:
    - peak_rss_mb: process maximum resident set size after the timed loop.
    - peak_python_mb: tracemalloc peak during the timed loop.
    """
    import resource
    import tracemalloc

    torch.set_num_threads(threads)
    model = model.cpu().eval()
    x = torch.randn(1, window, n_channels)
    tracemalloc.start()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ts = np.asarray(ts)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0
    return {
        "backend": "pytorch_cpu",
        "mean_ms": float(ts.mean()),
        "p50_ms": float(np.percentile(ts, 50)),
        "p95_ms": float(np.percentile(ts, 95)),
        "throughput_seq_per_s": float(1000.0 / ts.mean()),
        "repeats": repeats,
        "warmup": warmup,
        "batch": 1,
        "threads": threads,
        "model_size_mb": round(model_size_bytes(model) / 1e6, 2),
        "window": window,
        "n_channels": n_channels,
        "peak_rss_mb": round(float(rss_mb), 2),
        "peak_python_mb": round(float(peak_py) / 1e6, 3),
        "memory_note": (
            "peak_rss_mb is process RSS after the timed loop (resource.ru_maxrss). "
            "peak_python_mb is tracemalloc peak during the loop. Neither is a production-edge measurement."
        ),
    }


def resolve_output_path(output_dir, default_dir, filename: str, overwrite: bool = False) -> Path:
    """Create an isolated output location and refuse accidental artifact replacement."""
    directory = Path(output_dir) if output_dir is not None else Path(default_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing output: {path}. "
            "Choose a new --output-dir or pass --overwrite-output explicitly."
        )
    return path


def required_checkpoint(ckpt_root, seed: int, cfg: Dict, meta: Dict,
                        variant: str = "full_nadip", stage: str | None = None) -> Path:
    """Resolve the config-fingerprinted checkpoint path used by train_variant()."""
    from ..training.variants import VARIANTS

    base = Path(ckpt_root) / variant / f"seed{seed}"
    if stage is None:
        stage = "stage4_weibull.pt" if VARIANTS[variant].use_weibull else "stage3_joint.pt"
    if PROTOCOL_VERSION is not None:
        # run_experiment.py hashes the path-free configuration; older scripts hashed the full one. Accept either.
        from ..experiment.provenance import portable_config

        def config_id_of(config) -> str:
            payload = json.dumps(
                {"protocol_version": PROTOCOL_VERSION, "config": config, "corpus_meta": meta},
                sort_keys=True, separators=(",", ":"), default=str,
            )
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

        candidates = [base / config_id_of(portable_config(cfg)), base / config_id_of(cfg)]
        existing = [c for c in candidates if c.is_dir()]
        has_fingerprinted_runs = base.is_dir() and any(
            child.is_dir() and len(child.name) == 16 for child in base.iterdir()
        )
        if existing:
            base = existing[0]
        elif has_fingerprinted_runs or not base.exists():
            base = candidates[0]
    return base / stage


def load_nadip_for_inference(cfg, bundle, meta: Dict, seed: int, variant: str = "full_nadip"):
    """Build NADIP and load an existing config/corpus-matched checkpoint. Never trains.

    Raises FileNotFoundError if the required stage file is missing.
    """
    from ..config import resolve_path
    from ..models.nadip import NADIP

    stage = required_checkpoint(resolve_path(cfg, "checkpoint_dir"), seed, cfg, meta, variant)
    if not stage.is_file():
        raise FileNotFoundError(
            f"Required checkpoint missing: {stage}. "
            "Inference-only path will not train. Provide an existing checkpoint for this seed."
        )
    model = NADIP(n_channels=bundle.C, mcfg=cfg["model"], rul_scale=float(cfg["data"]["rul_cap"]))
    blob = torch.load(stage, map_location="cpu", weights_only=False)
    state = blob["model_state"] if isinstance(blob, dict) and "model_state" in blob else blob
    model.load_state_dict(state)
    model.eval()
    return model


def load_trained_for_inference(cfg, bundle, meta: Dict, seed: int, variant: str = "full_nadip"):
    """Load final neural and optional XGBoost stages for inference; never trains."""
    import joblib
    from ..training.runner import Trained
    from ..training.variants import VARIANTS
    from ..config import resolve_path

    variant_spec = VARIANTS[variant]
    model = load_nadip_for_inference(cfg, bundle, meta, seed, variant)
    xgb = None
    if variant_spec.use_xgb:
        xgb_path = required_checkpoint(resolve_path(cfg, "checkpoint_dir"), seed, cfg, meta,
                                       variant, stage="stage5_xgb.joblib")
        if not xgb_path.is_file():
            raise FileNotFoundError(
                f"Required XGBoost ensemble missing: {xgb_path}. Inference-only path will not train."
            )
        xgb = joblib.load(xgb_path)
    return Trained(variant=variant_spec, seed=seed, model=model, xgb=xgb)


def benchmark_trained_cpu(trained, bundle, rows=None, repeats: int = 50,
                          warmup: int = 5, threads: int = 1) -> Dict:
    """Benchmark end-to-end Trained.predict latency, including XGBoost when enabled."""
    import resource
    import tracemalloc

    if rows is None:
        rows = bundle.idx("test")[:1]
    rows = np.asarray(rows, dtype=int)[:1]
    if len(rows) != 1:
        raise ValueError("end-to-end CPU benchmark requires at least one held-out row")
    torch.set_num_threads(threads)
    trained.model.cpu().eval()
    x = bundle.X[torch.from_numpy(rows)]
    dataset_ids = bundle.dataset[rows]
    tracemalloc.start()
    for _ in range(warmup):
        trained.predict(x, dataset_ids)
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        trained.predict(x, dataset_ids)
        timings.append((time.perf_counter() - started) * 1000.0)
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0
    values = np.asarray(timings)
    xgb_models = [] if trained.xgb is None else [
        trained.xgb.get("clf"), trained.xgb.get("reg")
    ]
    xgb_jobs = [
        int(model.get_params().get("n_jobs", 1))
        for model in xgb_models if model is not None and hasattr(model, "get_params")
    ]
    return {
        "backend": "full_nadip_cpu",
        "inference_path": "Trained.predict_including_xgboost_if_enabled",
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "throughput_seq_per_s": float(1000.0 / values.mean()),
        "repeats": repeats,
        "warmup": warmup,
        "batch": 1,
        "pytorch_threads": threads,
        "xgboost_n_jobs": max(xgb_jobs) if xgb_jobs else 0,
        "peak_rss_mb": round(float(rss_mb), 2),
        "peak_python_mb": round(float(peak_py) / 1e6, 3),
        "memory_note": "Process ru_maxrss and tracemalloc peak; host-only, not edge-device memory.",
    }

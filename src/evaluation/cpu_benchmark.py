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

from ..protocol import PROTOCOL_VERSION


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


def required_checkpoint(ckpt_root, seed: int, cfg: Dict, meta: Dict,
                        variant: str = "full_nadip", stage: str = "stage3_joint.pt") -> Path:
    """Resolve the same config-fingerprinted directory used by train_variant()."""
    payload = json.dumps(
        {"protocol_version": PROTOCOL_VERSION, "config": cfg, "corpus_meta": meta},
        sort_keys=True, separators=(",", ":"), default=str,
    )
    config_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return Path(ckpt_root) / variant / f"seed{seed}" / config_id / stage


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
    model = NADIP(n_channels=bundle.C, mcfg=cfg["model"], rul_scale=cfg["model"].get("rul_scale", 130.0))
    blob = torch.load(stage, map_location="cpu", weights_only=False)
    state = blob["model_state"] if isinstance(blob, dict) and "model_state" in blob else blob
    model.load_state_dict(state)
    model.eval()
    return model

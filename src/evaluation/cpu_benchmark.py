"""Pure helpers for CPU deployment benchmarking (no training or ONNX dependency)."""
from __future__ import annotations

import os
import platform
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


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
    """Wall-clock latency of a single forward pass on CPU, batch=1."""
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    x = torch.randn(1, window, n_channels)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.asarray(ts)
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
    }

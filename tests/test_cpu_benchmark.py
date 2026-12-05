"""Smoke test for the CPU deployment benchmark helper (no full training required)."""
import torch
import torch.nn as nn

from src.evaluation.cpu_benchmark import benchmark_pytorch_cpu, host_info, model_size_bytes


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, x):
        # x: (B, T, C) -> mean over time then linear
        return self.lin(x.mean(1))


def test_host_info_contains_required_keys():
    h = host_info()
    assert "torch" in h and "cpu_count" in h and "note" in h
    assert "Jetson" in h["note"]


def test_pytorch_cpu_benchmark_runs():
    m = Tiny()
    b = benchmark_pytorch_cpu(m, window=8, n_channels=4, repeats=3, warmup=1, threads=1)
    assert b["backend"] == "pytorch_cpu"
    assert b["mean_ms"] > 0
    assert b["throughput_seq_per_s"] > 0
    assert b["model_size_mb"] >= 0
    assert b["threads"] == 1
    assert model_size_bytes(m) > 0

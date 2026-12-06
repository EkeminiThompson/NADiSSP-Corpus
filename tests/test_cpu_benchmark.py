"""Tests for the CPU deployment benchmark helper (no full training required)."""
import torch
import torch.nn as nn

from src.evaluation.cpu_benchmark import benchmark_pytorch_cpu, host_info, model_size_bytes


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, x):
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


def test_peak_memory_is_measured():
    m = Tiny()
    b = benchmark_pytorch_cpu(m, window=8, n_channels=4, repeats=3, warmup=1, threads=1)
    assert "peak_rss_mb" in b and b["peak_rss_mb"] > 0
    assert "peak_python_mb" in b and b["peak_python_mb"] >= 0
    assert "memory_note" in b


def test_missing_checkpoint_raises(tmp_path):
    from src.evaluation.cpu_benchmark import load_nadip_for_inference
    cfg = {"model": {"d_model": 8, "nhead": 2, "num_layers": 1, "dim_feedforward": 16,
                     "dropout": 0.0, "head_hidden": 8, "rul_scale": 130.0},
           "data": {"rul_cap": 130.0},
           "paths": {"checkpoint_dir": str(tmp_path)}}
    class B:
        C = 4
    try:
        load_nadip_for_inference(cfg, B(), {}, seed=42)
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "will not train" in str(e)

def test_checkpoint_path_supports_fingerprinted_and_legacy_layouts(tmp_path, monkeypatch):
    import hashlib
    import json
    import src.evaluation.cpu_benchmark as benchmark

    cfg = {"model": {"d_model": 8}, "seed": 42}
    meta = {"corpus_fingerprint": "fixture-123"}
    monkeypatch.setattr(benchmark, "PROTOCOL_VERSION", "fixture-protocol-v1")
    payload = json.dumps(
        {"protocol_version": "fixture-protocol-v1", "config": cfg, "corpus_meta": meta},
        sort_keys=True, separators=(",", ":"), default=str,
    )
    config_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    path = benchmark.required_checkpoint(tmp_path, 42, cfg, meta)
    assert path == tmp_path / "full_nadip" / "seed42" / config_id / "stage4_weibull.pt"

    monkeypatch.setattr(benchmark, "PROTOCOL_VERSION", None)
    legacy = benchmark.required_checkpoint(tmp_path, 42, cfg, meta)
    assert legacy == tmp_path / "full_nadip" / "seed42" / "stage4_weibull.pt"

def test_load_existing_config_fingerprinted_checkpoint(tmp_path):
    from src.evaluation.cpu_benchmark import load_nadip_for_inference, required_checkpoint
    from src.models.nadip import NADIP

    cfg = {
        "model": {
            "d_model": 8, "nhead": 2, "num_layers": 1, "dim_feedforward": 16,
            "dropout": 0.0, "head_hidden": 8, "rul_scale": 130.0,
        },
        "data": {"rul_cap": 130.0},
        "paths": {"checkpoint_dir": str(tmp_path)},
    }
    meta = {"corpus_fingerprint": "fixture-123"}

    class B:
        C = 4

    model = NADIP(n_channels=4, mcfg=cfg["model"], rul_scale=130.0)
    checkpoint = required_checkpoint(tmp_path, 42, cfg, meta)
    checkpoint.parent.mkdir(parents=True)
    torch.save({"model_state": model.state_dict()}, checkpoint)

    loaded = load_nadip_for_inference(cfg, B(), meta, seed=42)
    assert isinstance(loaded, NADIP)
    assert not loaded.training
    assert loaded.rul_scale == 130.0

def test_load_trained_inference_includes_xgboost_artifact(tmp_path):
    import joblib
    from src.evaluation.cpu_benchmark import load_trained_for_inference, required_checkpoint
    from src.models.nadip import NADIP

    cfg = {
        "model": {
            "d_model": 8, "nhead": 2, "num_layers": 1, "dim_feedforward": 16,
            "dropout": 0.0, "head_hidden": 8, "rul_scale": 130.0,
        },
        "data": {"rul_cap": 130.0},
        "paths": {"checkpoint_dir": str(tmp_path)},
    }
    meta = {"corpus_fingerprint": "fixture-123"}

    class B:
        C = 4

    model = NADIP(n_channels=4, mcfg=cfg["model"], rul_scale=130.0)
    checkpoint = required_checkpoint(tmp_path, 42, cfg, meta)
    checkpoint.parent.mkdir(parents=True)
    torch.save({"model_state": model.state_dict()}, checkpoint)
    xgb_path = required_checkpoint(tmp_path, 42, cfg, meta, stage="stage5_xgb.joblib")
    joblib.dump({"weight": 0.5, "reg": None, "clf": None}, xgb_path)

    trained = load_trained_for_inference(cfg, B(), meta, seed=42)
    assert trained.variant.name == "full_nadip"
    assert trained.xgb["weight"] == 0.5

def test_edge_cache_imputation_backfills_leading_and_forward_fills():
    import numpy as np
    from src.evaluation.deployment import drop_and_impute

    class FixedRng:
        def random(self, shape):
            assert shape == (1, 4)
            return np.array([[0.1, 0.1, 0.9, 0.1]])

    x = np.arange(4, dtype=np.float32).reshape(1, 4, 1)
    got = drop_and_impute(x, 0.5, "edge_cache", FixedRng())
    assert np.array_equal(got[:, :, 0], np.array([[2.0, 2.0, 2.0, 2.0]]))

    class AllLostRng:
        def random(self, shape):
            return np.zeros(shape)

    all_lost = drop_and_impute(x, 1.0, "edge_cache", AllLostRng())
    assert np.array_equal(all_lost, np.zeros_like(x))


def test_output_path_isolated_and_refuses_accidental_overwrite(tmp_path):
    import pytest
    from src.evaluation.cpu_benchmark import resolve_output_path

    default_dir = tmp_path / "default"
    isolated_dir = tmp_path / "objective4-final"
    path = resolve_output_path(isolated_dir, default_dir, "deployment.json")
    assert path == isolated_dir / "deployment.json"
    assert isolated_dir.is_dir()
    path.write_text("{}")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        resolve_output_path(isolated_dir, default_dir, "deployment.json")
    allowed = resolve_output_path(isolated_dir, default_dir, "deployment.json", overwrite=True)
    assert allowed == path


def test_output_path_uses_default_results_directory_when_not_supplied(tmp_path):
    from src.evaluation.cpu_benchmark import resolve_output_path

    path = resolve_output_path(None, tmp_path / "results", "cpu_deployment_benchmark.json")
    assert path == tmp_path / "results" / "cpu_deployment_benchmark.json"


def test_inference_helpers_find_checkpoints_written_by_the_experiment_runner(cfg, bundle, meta, tmp_path):
    """Regression: run_experiment.py hashes the path-free config; the deployment helpers hashed the full one
    and reported 'checkpoint missing' for runner-produced checkpoints."""
    from src.evaluation.cpu_benchmark import load_trained_for_inference, required_checkpoint
    from src.experiment.provenance import portable_config
    from src.training.runner import train_variant
    from src.training.variants import VARIANTS

    train_variant(portable_config(cfg), bundle, meta, VARIANTS["source_only_transformer"], 0, ckpt_root=tmp_path,
                  log=lambda *a: None)
    full_cfg = {**cfg, "paths": {**cfg["paths"], "checkpoint_dir": str(tmp_path)}}
    stage = required_checkpoint(tmp_path, 0, full_cfg, meta, "source_only_transformer")
    assert stage.is_file()
    trained = load_trained_for_inference(full_cfg, bundle, meta, 0, "source_only_transformer")
    assert trained.predict(bundle.X[:4], bundle.dataset[:4])["fail_prob"].shape == (4,)

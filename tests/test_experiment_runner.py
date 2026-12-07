"""Resume determinism, checkpoint validation, portable identity, aggregation and config pins."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_experiment import parse_shard  # noqa: E402
from src.config import load_config
from src.experiment.aggregate import aggregate_records, holm
from src.experiment.provenance import (experiment_fingerprint, portable_config, verify_checksums, write_checksums,
                                       write_json)
from src.training import runner


@pytest.mark.parametrize("value, expected", [
    ("0/1", (0, 1)),
    ("2/4", (2, 4)),
    ("9/10", (9, 10)),
])
def test_parse_shard_accepts_valid_zero_based_shards(value, expected):
    assert parse_shard(value) == expected


@pytest.mark.parametrize("value", ["", "1", "1/2/3", "x/2", "0/0", "1/0", "-1/2", "2/2"])
def test_parse_shard_rejects_invalid_shards(value):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_shard(value)


def test_full_config_is_dissertation_scale():
    cfg = load_config("configs/dissertation_full.yaml")
    assert (cfg["model"]["num_layers"], cfg["model"]["d_model"]) == (12, 192)
    t = cfg["training"]
    assert [t[k]["epochs"] for k in ("stage1_industrial_pretrain", "stage2_simclr", "stage3_joint",
                                     "stage4_weibull")] == [50, 100, 50, 20]


def test_reduced_ablation_config_matches_pilot_except_threads():
    a = portable_config(load_config("configs/mac_cpu_experiment.yaml"))
    b = portable_config(load_config("configs/reduced_cpu_ablation.yaml"))
    b["training"]["cpu_threads"] = a["training"]["cpu_threads"]
    assert a == b


def test_fingerprint_ignores_paths_but_not_science():
    cfg = load_config()
    moved = copy.deepcopy(cfg)
    moved["_root"] = "/elsewhere"
    moved["paths"]["processed_dir"] = "/other/disk"
    assert experiment_fingerprint(cfg, "c") == experiment_fingerprint(moved, "c")
    moved["model"]["num_layers"] = 2
    assert experiment_fingerprint(cfg, "c") != experiment_fingerprint(moved, "c")
    assert experiment_fingerprint(cfg, "c") != experiment_fingerprint(cfg, "d")


def test_corrupt_or_foreign_checkpoint_is_refused(tmp_path):
    path = tmp_path / "stage.pt"
    runner._atomic_torch_save({"x": torch.zeros(2), "identity": {"seed": 1}}, path)
    runner._load_checkpoint(path, {"seed": 1})
    with pytest.raises(runner.CheckpointError):
        runner._load_checkpoint(path, {"seed": 2})
    path.write_bytes(path.read_bytes() + b"junk")
    with pytest.raises(runner.CheckpointError):
        runner._load_checkpoint(path)


def test_checksums_detect_changes(tmp_path):
    write_json({"a": 1}, tmp_path / "a.json")
    write_checksums(tmp_path)
    assert verify_checksums(tmp_path) == []
    write_json({"a": 2}, tmp_path / "a.json")
    assert verify_checksums(tmp_path) == ["changed: a.json"]


def test_aggregate_reports_missing_seeds_and_sign():
    def rec(auprc, rmse):
        return {"status": "ok", "test": {"overall": {"auprc": auprc, "f1": auprc, "rul_rmse": rmse}}}
    records = {"full_nadip": {1: rec(0.6, 10), 2: rec(0.7, 11), 3: rec(0.8, 13)},
               "no_xgb": {1: rec(0.5, 12), 2: rec(0.55, 14), 3: {"status": "failed"}}}
    agg = aggregate_records(records, [1, 2, 3])
    assert agg["variants"]["no_xgb"]["seeds_incomplete"] == {"3": "failed"}
    c = agg["contrasts"]["xgboost_removed_from_full"]
    assert c["paired_seeds"] == [1, 2]
    assert c["results"]["overall"]["auprc"]["mean_diff"] > 0
    assert c["results"]["overall"]["rul_rmse"]["mean_diff"] == pytest.approx(2.5)  # lower RMSE favours treatment


def test_holm():
    out = holm([0.01, 0.04, float("nan"), 0.03])
    assert out[0] == pytest.approx(0.03) and out[3] == pytest.approx(0.06) and out[1] == pytest.approx(0.06)
    assert np.isnan(out[2])


class _Interrupt(Exception):
    pass


@pytest.mark.parametrize("stop_at", ["[stage1] epoch 1/", "[stage2] epoch 1/", "[stage3] epoch 2/", "stage3_joint: done"])
def test_interrupted_run_resumes_to_identical_weights(cfg, bundle, meta, tmp_path, stop_at):
    """Kill training mid-stage and between stages; the resumed model must equal the uninterrupted one."""
    from src.training.variants import VARIANTS
    c = copy.deepcopy(cfg)
    c["training"]["stage1_industrial_pretrain"].update(enabled=True, epochs=2, rows_per_epoch=64)
    c["training"]["stage2_simclr"]["epochs"] = 2
    c["training"]["stage3_joint"].update(epochs=3, early_stop_patience=10)
    v = VARIANTS["full_nadip"]
    whole = runner.train_variant(c, bundle, meta, v, 0, ckpt_root=tmp_path / "a", log=lambda *a: None)

    def stop(message):
        if stop_at in message:
            raise _Interrupt

    with pytest.raises(_Interrupt):
        runner.train_variant(c, bundle, meta, v, 0, ckpt_root=tmp_path / "b", log=stop)
    torch.manual_seed(999)  # a new process would start from an unrelated global RNG state
    resumed = runner.train_variant(c, bundle, meta, v, 0, ckpt_root=tmp_path / "b", log=lambda *a: None)
    for key, value in whole.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[key]), key


def test_full_scale_v7_config_differs_from_full_config_only_by_the_missing_policy():
    from src.config import load_config
    base = load_config("configs/dissertation_full.yaml", [])
    v7 = load_config("configs/dissertation_full_v7.yaml", [])
    assert v7["data"].pop("w3_missing_policy") == "train_mean"
    assert v7 == base and base["model"]["num_layers"] == 12 and base["model"]["d_model"] == 192

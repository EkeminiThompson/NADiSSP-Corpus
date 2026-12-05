import json

import numpy as np
import torch

from src.pipeline import config_fingerprint, run_one
from src.training.runner import _task_losses, train_variant
from src.training.variants import ABLATIONS, TABLE_4_3, VARIANTS


def test_standard_augmentation_preserves_unused_unified_channels():
    from src.training.views import standard_augment
    from src.data.schema import CHANNELS, DATASET_ID, N_CHANNELS, OFFSETS
    x = torch.zeros(2, 50, N_CHANNELS)
    datasets = np.array([DATASET_ID["cmapss"], DATASET_ID["w3"]])
    for i, name in enumerate(("cmapss", "w3")):
        start = OFFSETS[name]
        x[i, :, start:start + len(CHANNELS[name])] = 1.0
    cfg_aug = {"time_warp_gamma": 0.0, "mask_channel_frac": 0.0, "jitter_sigma": 0.1}
    out = standard_augment(x, cfg_aug, datasets)
    for i, name in enumerate(("cmapss", "w3")):
        start, width = OFFSETS[name], len(CHANNELS[name])
        active = np.zeros(N_CHANNELS, dtype=bool)
        active[start:start + width] = True
        assert torch.equal(out[i, :, ~torch.as_tensor(active)], torch.zeros_like(out[i, :, ~torch.as_tensor(active)]))
        assert not torch.equal(out[i, :, torch.as_tensor(active)], x[i, :, torch.as_tensor(active)])


def test_config_fingerprint_changes_when_training_protocol_changes(cfg):
    same = config_fingerprint(cfg)
    changed = {
        **cfg,
        "training": {
            **cfg["training"],
            "stage3_joint": {**cfg["training"]["stage3_joint"], "epochs": cfg["training"]["stage3_joint"]["epochs"] + 1},
        },
    }
    assert config_fingerprint(cfg) == same
    assert config_fingerprint(changed) != same

def test_variants_cover_tables():
    for n in TABLE_4_3 + ABLATIONS:
        assert n in VARIANTS
    assert not VARIANTS["no_grl"].use_grl and VARIANTS["no_grl"].use_simclr and VARIANTS["no_grl"].use_weibull
    assert not VARIANTS["no_simclr"].use_simclr and VARIANTS["no_simclr"].use_grl
    assert not VARIANTS["no_weibull"].use_weibull and VARIANTS["no_weibull"].use_grl
    assert VARIANTS["no_3w_espset"].datasets == ("cmapss",)
    assert not VARIANTS["source_only_transformer"].uses_target


def test_weibull_loss_uses_binary_failure_indicator_not_health_class(bundle):
    from types import SimpleNamespace
    from src.models.nadip import WeibullPHHead

    rows = bundle.idx("train", domain=0, datasets=["cmapss"])[:32]
    assert len(rows) > 0
    model = SimpleNamespace(rul_scale=130.0, weibull=WeibullPHHead(4))
    z = torch.randn(len(rows), 4)
    out = {
        "z": z,
        "rul": torch.full((len(rows),), 65.0),
        "fail_logit": torch.zeros(len(rows)),
    }

    _, _, actual = _task_losses(model, out, bundle, rows, True, 0.7)
    idx = torch.from_numpy(rows)
    mask = bundle.has_rul[idx]
    times = bundle.rul[idx][mask]
    expected_event = bundle.survival_event[idx][mask].float()
    expected = 0.7 * model.weibull.nll(times.clamp(min=1.0), expected_event, z[mask])

    assert torch.allclose(actual, expected)


def test_full_model_trains_and_predicts(full_model, bundle):
    t, _ = full_model
    rows = bundle.idx("test")
    out = t.predict(bundle.X[rows], bundle.dataset[rows])
    for k in ("rul", "fail_prob", "z"):
        assert np.isfinite(out[k]).all()
    assert out["fail_prob"].min() >= 0 and out["fail_prob"].max() <= 1
    assert out["rul"].min() >= 0 and out["rul"].max() <= 130
    h = t.history["stage3_joint"]
    assert {"task_rul", "task_cls", "domain", "contrastive", "survival", "disc_acc"} <= set(h[-1])
    assert h[-1]["domain"] > 0 and h[-1]["contrastive"] > 0 and h[-1]["survival"] != 0
    assert h[0]["grl_lambda"] < h[-1]["grl_lambda"]                                    # Ganin ramp is increasing
    assert not t.info["pretrained"]                                                    # no Kinetics-400 weights are used


def test_target_rows_never_in_task_loss_by_default(cfg, bundle, meta, tmp_path):
    assert cfg["data"]["target_label_fraction"] == 0.30 and cfg["data"]["target_label_in_task_loss"] is False
    off = train_variant(cfg, bundle, meta, VARIANTS["full_nadip"], 0, ckpt_root=tmp_path / "a", log=lambda *a: None)
    c_on = {**cfg, "data": {**cfg["data"], "target_label_in_task_loss": True}}
    on = train_variant(c_on, bundle, meta, VARIANTS["no_xgb"], 0, ckpt_root=tmp_path / "b", log=lambda *a: None)
    n_lab_t = int(bundle.label_avail[bundle.idx("train", 1)].sum())
    assert n_lab_t > 0
    assert off.info["n_supervised_train"] == off.info["n_source_train"]                       # default: source labels only
    assert on.info["n_source_train"] == off.info["n_source_train"]
    assert on.info["n_supervised_train"] == off.info["n_source_train"] + n_lab_t              # option adds the retained 30%


def test_checkpoint_run_metadata_records_provenance(cfg, bundle, meta, full_model):
    _, ck = full_model
    metadata_paths = list(ck.rglob("run_metadata.json"))
    assert len(metadata_paths) == 1
    metadata = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["variant"] == "full_nadip"
    assert metadata["seed"] == 0
    assert len(metadata["config_fingerprint_sha256"]) == 64
    assert metadata["corpus_meta"] == meta
    assert metadata["pytorch_version"]
    assert metadata["numpy_version"]
    if metadata["git_commit"] is not None:
        assert len(metadata["git_commit"]) == 40
        assert all(ch in "0123456789abcdef" for ch in metadata["git_commit"].lower())
    assert metadata["provenance_status"] == "written_before_new_training"
    original_metadata = metadata_paths[0].read_text(encoding="utf-8")
    # Resuming the run must not rewrite its original provenance.
    train_variant(cfg, bundle, meta, VARIANTS["full_nadip"], 0,
                  ckpt_root=ck, log=lambda *args: None)
    assert metadata_paths[0].read_text(encoding="utf-8") == original_metadata


def test_resume_reproduces_predictions(cfg, bundle, meta, full_model):
    t, ck = full_model
    t2 = train_variant(cfg, bundle, meta, VARIANTS["full_nadip"], 0, ckpt_root=ck, log=lambda *a: None)      # all stages resumed
    rows = bundle.idx("test")[:64]
    a = t.predict(bundle.X[rows], bundle.dataset[rows])
    b = t2.predict(bundle.X[rows], bundle.dataset[rows])
    assert np.allclose(a["rul"], b["rul"], atol=1e-4) and np.allclose(a["fail_prob"], b["fail_prob"], atol=1e-5)


def test_dataset_restricted_variant_trains_on_fewer_rows(cfg, bundle, meta, tmp_path):
    t = train_variant(cfg, bundle, meta, VARIANTS["no_3w_espset"], 0, ckpt_root=tmp_path, log=lambda *a: None)
    full_rows = len(bundle.idx("train", 0))
    assert t.info["n_source_train"] < full_rows
    assert t.history["stage3_joint"]


def test_no_adaptation_variant_has_no_domain_or_contrastive_loss(cfg, bundle, meta, tmp_path):
    t = train_variant(cfg, bundle, meta, VARIANTS["source_only_transformer"], 0, ckpt_root=tmp_path, log=lambda *a: None)
    last = t.history["stage3_joint"][-1]
    assert last["domain"] == 0 and last["contrastive"] == 0 and last["grl_lambda"] == 0
    assert t.info["n_target_train"] == 0


def test_no_pretrain_is_not_applicable_without_checkpoint(cfg, bundle, meta, tmp_path, monkeypatch):
    c = dict(cfg); c["_root"] = str(tmp_path)
    c["paths"] = {**cfg["paths"], "results_dir": str(tmp_path / "r"), "checkpoint_dir": str(tmp_path / "c")}
    rec = run_one(c, bundle, meta, "no_pretrain", 0)
    assert rec["status"] == "not_applicable" and "pretrained_init" in rec["reason"]


def test_pretrained_init_loads_compatible_weights(cfg, bundle, meta, tmp_path):
    from src.models.nadip import NADIP
    src = NADIP(bundle.C, cfg["model"], 130.0)
    p = tmp_path / "init.pt"
    torch.save({"model_state": src.state_dict()}, p)
    c = {**cfg, "model": {**cfg["model"], "pretrained_init": str(p)}}
    t = train_variant(c, bundle, meta, VARIANTS["no_3w_espset"], 0, ckpt_root=tmp_path / "ck", log=lambda *a: None)
    assert t.info["pretrained"] and t.info["pretrained_report"]["loaded"] > 10


def test_baselines_run(cfg, bundle, meta):
    for n in ("source_only_xgboost", "source_only_lstm"):
        t = train_variant(cfg, bundle, meta, VARIANTS[n], 0, log=lambda *a: None)
        rows = bundle.idx("test")
        o = t.predict(bundle.X[rows], bundle.dataset[rows])
        assert o["rul"].shape == (len(rows),) and np.isfinite(o["fail_prob"]).all()
        if n == "source_only_lstm":
            assert all(torch.isfinite(p).all() for p in t.baseline.net.parameters())


def test_variant_whose_datasets_are_absent_is_not_applicable(cfg, bundle, meta, tmp_path):
    """e.g. no_3w_espset when only 3W was available: report not_applicable instead of crashing."""
    c = dict(cfg); c["_root"] = str(tmp_path)
    c["paths"] = {**cfg["paths"], "results_dir": str(tmp_path / "r"), "checkpoint_dir": str(tmp_path / "c")}
    m = {**meta, "datasets": {"w3": meta["datasets"]["w3"]}}
    rec = run_one(c, bundle, m, "no_3w_espset", 0)
    assert rec["status"] == "not_applicable" and "not" not in rec.get("error", "")


def test_training_only_run_never_evaluates_test_split(cfg, bundle, meta, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import src.pipeline as pipeline

    c = dict(cfg)
    c["_root"] = str(tmp_path)
    c["paths"] = {
        **cfg["paths"],
        "results_dir": str(tmp_path / "results"),
        "checkpoint_dir": str(tmp_path / "checkpoints"),
    }
    monkeypatch.setattr(
        pipeline,
        "train_variant",
        lambda *args, **kwargs: SimpleNamespace(info={}, history={}),
    )
    monkeypatch.setattr(pipeline, "validation_threshold", lambda *args, **kwargs: 0.5)
    evaluated_splits = []

    def fake_evaluate(trained, bundle, split, **kwargs):
        evaluated_splits.append(split)
        assert split == "val", "training-only mode must never touch the held-out test split"
        return {"overall": {"auprc": 0.4, "f1": 0.3, "rul_rmse": 25.0}}

    monkeypatch.setattr(pipeline, "evaluate", fake_evaluate)
    rec = pipeline.run_one(
        c, bundle, meta, "source_only_transformer", 42, evaluate_test=False,
        log=lambda *args: None,
    )

    assert rec["status"] == "ok"
    assert rec["evaluation_mode"] == "training_only"
    assert "test" not in rec and "test_target_calibrated" not in rec
    assert rec["val"]["overall"]["auprc"] == 0.4
    assert evaluated_splits == ["val"]
    assert (tmp_path / "results" / "training_only" / "source_only_transformer" / "seed42.json").exists()


def test_validation_ablation_aggregation_uses_validation_metrics_only():
    from src.pipeline import aggregate_validation

    runs = {
        "full_nadip": [
            {
                "status": "ok", "evaluation_mode": "training_only", "seed": 42, "train_seconds": 12.0,
                "val": {"overall": {"auprc": 0.7, "f1": 0.6, "rul_rmse": 20.0},
                        "by_domain": {"source": {"auprc": 0.8}}},
            },
            {
                "status": "ok", "evaluation_mode": "training_only", "seed": 43, "train_seconds": 14.0,
                "val": {"overall": {"auprc": 0.8, "f1": 0.7, "rul_rmse": 18.0},
                        "by_domain": {"source": {"auprc": 0.9}}},
            },
        ]
    }
    result = aggregate_validation(runs)
    summary = result["variants"]["full_nadip"]
    assert result["evaluation_mode"] == "validation_only"
    assert summary["n_seeds"] == 2
    assert summary["overall"]["auprc"]["mean"] == 0.75
    assert summary["overall"]["rul_rmse"]["mean"] == 19.0
    assert np.isclose(summary["by_domain"]["source"]["auprc"]["mean"], 0.85)
    assert "test" not in str(result).lower()



def test_industrial_pretraining_uses_source_train_only(cfg, bundle, meta, tmp_path, monkeypatch):
    import src.training.runner as runner

    c = {
        **cfg,
        "training": {
            **cfg["training"],
            "stage1_industrial_pretrain": {
                "enabled": True, "epochs": 1, "lr": 1e-3, "temperature": 0.5,
                "rows_per_epoch": 64, "mask_channel_frac": 0.1,
                "time_warp_gamma": 0.1, "jitter_sigma": 0.01,
            },
        },
    }
    expected = bundle.idx("train", domain=0)
    seen = {}
    original = runner.stage1_industrial_pretrain

    def capture(model, data, config, rows_source, seed, **kwargs):
        seen["rows"] = np.asarray(rows_source).copy()
        return original(model, data, config, rows_source, seed, **kwargs)

    monkeypatch.setattr(runner, "stage1_industrial_pretrain", capture)
    trained = train_variant(c, bundle, meta, VARIANTS["no_xgb"], 7,
                            ckpt_root=tmp_path, log=lambda *args: None)

    assert np.array_equal(np.sort(seen["rows"]), expected)
    assert np.all(bundle.split[seen["rows"]] == 0)
    assert np.all(bundle.domain[seen["rows"]] == 0)
    assert trained.info["pretrained"] is True
    assert trained.info["pretraining"]["data_scope"] == "source_train_only"
    assert len(trained.history["stage1_industrial_pretrain"]) == 1
    assert np.isfinite(trained.history["stage1_industrial_pretrain"][0]["nt_xent"])
    assert np.isfinite(trained.history["stage1_industrial_pretrain"][0]["masked_reconstruction_mse"])


def test_no_pretrain_variant_bypasses_industrial_pretraining(cfg, bundle, meta, tmp_path):
    c = {
        **cfg,
        "training": {
            **cfg["training"],
            "stage1_industrial_pretrain": {
                "enabled": True, "epochs": 1, "lr": 1e-3, "temperature": 0.5,
                "rows_per_epoch": 64, "mask_channel_frac": 0.1,
                "time_warp_gamma": 0.1, "jitter_sigma": 0.01,
            },
        },
    }
    trained = train_variant(c, bundle, meta, VARIANTS["no_pretrain"], 8,
                            ckpt_root=tmp_path, log=lambda *args: None)
    assert trained.info["pretrained"] is False
    assert "stage1_industrial_pretrain" not in trained.history

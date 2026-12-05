"""ESPset as published: frequency-domain spectra + features, two honest uses."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.corpus import build_corpus, load_corpus
from src.data.espset_spectral import band_pool, fault_labels, load_espset_bands, read_spectra
from src.data.loaders import DatasetNotFound, load_espset
from src.espset_experiment import run
from tests.fixtures import make_espset_spectra
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def esp_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("esp")
    make_espset_spectra(root, np.random.default_rng(0))
    return root


def test_reader_shapes_alignment_and_labels(esp_root):
    S, F = read_spectra(esp_root)
    assert S.shape == (12 * 10, 12103) and len(F) == len(S)          # headerless file: no spectrum lost
    assert list(F["id"]) == list(range(len(F))) and "id" in F.columns
    lab = fault_labels(F)
    assert lab["classes"][0] == "normal" and {"Unbalance", "Misalignment", "Faulty sensor"} <= set(lab["classes"])
    assert lab["fail"].sum() == (F["label"] != "Normal").sum()


def test_unknown_normal_label_stops_with_list_of_labels(esp_root):
    _, F = read_spectra(esp_root)
    F["label"] = F["label"].map({"Normal": "A", "Unbalance": "B", "Misalignment": "C", "Faulty sensor": "D"})
    with pytest.raises(DatasetNotFound, match="normal_labels"):
        fault_labels(F)


def test_misaligned_files_are_rejected(tmp_path):
    make_espset_spectra(tmp_path, np.random.default_rng(1), n_pumps=3, per_pump=2)
    f = pd.read_csv(tmp_path / "ESPset" / "features.csv", sep=";").iloc[:-1]
    f.to_csv(tmp_path / "ESPset" / "features.csv", index=False, sep=";")
    with pytest.raises(DatasetNotFound, match="rows"):
        read_spectra(tmp_path)


def test_band_pool_locates_the_1x_harmonic(esp_root):
    S, _ = read_spectra(esp_root)
    mean, mx = band_pool(S[:4], 50)
    assert mean.shape == (4, 50) and (mx >= mean - 1e-6).all()
    assert int(mx[0].argmax()) == int((3002 / 12103) * 50)          # 1X sits in its own band


def test_default_corpus_still_refuses_spectra(esp_root):
    with pytest.raises(DatasetNotFound, match="frequency-domain"):
        load_espset(esp_root, {"espset": {"mode": "off"}})


def test_separate_experiment_runs_group_wise_and_learns(esp_root, tmp_path):
    cfg = load_config(str(ROOT / "configs" / "smoke.yaml"))
    e = cfg["espset"]["experiment"]
    e["n_seeds"], e["pool_bins"] = 2, 242
    e["xgb"] = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.3}
    e["cnn"] = {**e["cnn"], "epochs": 4, "batch_size": 16, "channels": 8, "patience": 2}
    res = run(cfg, esp_root, tmp_path / "out", log=lambda *a: None, protocol="repeated")
    assert (tmp_path / "out" / "repeated" / "tables.md").exists() and res["summary"]["n_seeds"] == 2
    for m in ("features_xgb", "spectrum_xgb", "spectrum_cnn", "spectrum_cnn_specnorm"):
        s = res["summary"]["models"][m]["auprc"]
        assert np.isfinite(s["mean"])
    # the planted harmonic structure is easy: tree models must beat the ~0.67 fault prevalence clearly
    assert res["summary"]["models"]["features_xgb"]["auprc"]["mean"] > 0.8


def test_bands_mode_enters_unified_corpus_without_time_stressors(esp_root, tmp_path):
    cfg = load_config(str(ROOT / "configs" / "smoke.yaml"),
                      ["data.datasets=[espset]", "espset.mode=bands", "data.stride=1", "data.min_cell=2",
                       "data.source_counts.espset=100", "data.target_counts.espset=100"])
    meta = build_corpus(cfg, esp_root, tmp_path / "proc")
    c = load_corpus(tmp_path / "proc"); c = c.get("corpus", c)
    em = meta["meta"]["datasets"]["espset"]
    assert em["n_target"] == 0 and em["requested_target"] == 100
    assert em["input_axis"] == "frequency"
    assert em["target_domain_policy"] == "disabled_no_time_axis"
    assert not any(em["stressor_rates_target"].values())
    assert (c["domain"] == 0).all() and len(c["X"]) > 0                # no Nigerian-augmented target for ESPset
    g, sp = c["group"], c["split"]
    assert not (set(g[sp == 0]) & set(g[sp == 2])) and not (set(g[sp == 0]) & set(g[sp == 1]))
    assert set(np.unique(c["fail"])) <= {0.0, 1.0} and c["fail"].max() == 1.0
    ser = load_espset_bands(esp_root, {"n_bands": 50}, 50)
    assert ser[0].X.shape == (50, 8) and np.isnan(ser[0].X[:, 2:]).all() and ser[0].meta["axis"] == "frequency"


def test_exclude_labels_drops_sensor_faults(esp_root):
    from src.data.espset_spectral import drop_labels
    S, F = read_spectra(esp_root)
    S2, F2 = drop_labels(S, F, ["faulty sensor"])
    assert len(S2) == len(F2) == (F["label"] != "Faulty sensor").sum()
    assert "Faulty sensor" not in set(F2["label"])
    assert drop_labels(S, F, [])[0] is S


def test_features_id_column_is_not_a_model_feature(esp_root, tmp_path):
    from src.espset_experiment import FEATURE_EXCLUDE
    assert {"id", "esp_id", "label"} <= FEATURE_EXCLUDE


def _tiny_cfg():
    cfg = load_config(str(ROOT / "configs" / "smoke.yaml"))
    e = cfg["espset"]["experiment"]
    e["bootstrap"], e["pool_bins"], e["xgb_pool_bins"] = 50, 242, 60
    e["xgb"] = {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.3}
    e["cnn"] = {**e["cnn"], "epochs": 3, "batch_size": 16, "channels": 8, "patience": 2}
    return cfg


def test_lopo_holds_every_pump_out_exactly_once_and_reports_cluster_ci(esp_root, tmp_path):
    res = run(_tiny_cfg(), esp_root, tmp_path / "out", log=lambda *a: None, protocol="lopo")["result"]
    assert len(res["pumps"]) == 12 and res["n"] == 12 * 10
    for m in ("features_xgb", "spectrum_xgb", "spectrum_cnn", "spectrum_cnn_specnorm"):
        r = res["models"][m]
        lo, hi = r["auprc_ci95"]
        assert 0 <= r["auprc"] <= 1 and lo <= hi
        assert len(r["per_pump_auprc"]) == 12 and set(r["per_class"]) == set(res["classes"])
    assert res["models"]["features_xgb"]["auprc"] > 0.8                 # planted signal is easy for the features
    assert (tmp_path / "out" / "lopo" / "tables.md").exists()
    assert len(list((tmp_path / "out" / "lopo").glob("fold_pump*.json"))) == 12


def test_lopo_split_is_deterministic_and_group_pure(esp_root):
    from src.espset_experiment import lopo_split
    S, F = read_spectra(esp_root)
    groups, fail = F["esp_id"].astype(str).to_numpy(), (F["label"] != "Normal").to_numpy().astype(int)
    a, b = lopo_split(groups, fail, "3", 0.15), lopo_split(groups, fail, "3", 0.15)
    assert (a == b).all()
    assert set(groups[a == 2]) == {"3"} and not (set(groups[a == 0]) & set(groups[a == 1]))
    assert len(np.unique(fail[a == 1])) == 2 and len(np.unique(fail[a == 0])) == 2


def test_cnn_per_spectrum_normalisation_is_invariant_to_overall_amplitude():
    from src.espset_experiment import _cnn
    rng = np.random.default_rng(0)
    X = rng.random((60, 242)).astype(np.float32); y = (X[:, 100] > 0.5).astype(int)
    cfg = {"epochs": 3, "batch_size": 16, "lr": 1e-3, "channels": 8, "patience": 3}
    te = X[40:]
    (a, b), hist = _cnn(X[:30], y[:30], X[30:40], y[30:40], [te, 3.0 * te], 2, cfg, 0, norm="spectrum")
    assert np.allclose(a, b, atol=1e-4)                      # a pump that is simply louder looks identical
    (c, d), _ = _cnn(X[:30], y[:30], X[30:40], y[30:40], [te, 3.0 * te], 2, cfg, 0, norm="bin")
    assert not np.allclose(c, d, atol=1e-3)                  # per-bin standardisation is NOT invariant (the point of comparing both)
    assert len(hist["train_loss"]) >= 1 and hist["best_epoch"] >= 0


def test_cached_folds_are_not_reused_after_a_config_change(esp_root, tmp_path):
    cfg = _tiny_cfg()
    out = tmp_path / "out"
    r1 = run(cfg, esp_root, out, log=lambda *a: None, protocol="lopo")["result"]
    cfg2 = _tiny_cfg(); cfg2["espset"]["exclude_labels"] = ["Faulty sensor"]
    logs: list = []
    r2 = run(cfg2, esp_root, out, log=logs.append, protocol="lopo")["result"]
    assert r2["n"] < r1["n"] and any("different config" in str(x) for x in logs)
    logs.clear()
    run(cfg2, esp_root, out, log=logs.append, protocol="lopo")                  # unchanged config: reuse
    assert not any("different config" in str(x) for x in logs)

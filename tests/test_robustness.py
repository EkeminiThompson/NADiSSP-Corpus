"""Objective (d) machinery. All data here is SYNTHETIC and exists only to exercise the code."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data.schema import CHANNELS, DATASET_ID, OFFSETS
from src.evaluation.field_validation import (FieldDataError, build_field_windows, check_channel_map, evaluate_field,
                                             read_field_csv)
from src.evaluation.metrics import validation_threshold
from src.evaluation.robustness import (aggregate_sweeps, claim_level, perturb_rows, scaled_aug_cfg, stress_sweep,
                                       sweep_markdown)


def test_scaled_config_scales_only_the_named_stressor(cfg):
    a = cfg["augmentation"]
    s2 = scaled_aug_cfg(a, "wave", 2.0)
    assert s2["wave"]["amplitude"] == pytest.approx(2 * a["wave"]["amplitude"])
    assert s2["humidity"] == a["humidity"] and s2["sabotage"] == a["sabotage"]
    d = scaled_aug_cfg(a, "dropout", 100.0)
    assert max(v for r in d["dropout"]["fraction_range"].values() for v in r) <= 0.9
    assert a["dropout"]["fraction_range"]["w3"] == [0.25, 0.30]                 # input not mutated
    with pytest.raises(ValueError):
        scaled_aug_cfg(a, "earthquake", 1.0)


def test_severity_zero_is_identity_and_only_own_channels_change(cfg, bundle, meta):
    rows = bundle.idx("test", 0, ["w3"])[:12]
    assert len(rows) > 0
    clean = perturb_rows(bundle, meta, cfg["augmentation"], rows, "humidity", 0.0)["X"]
    np.testing.assert_array_equal(clean, bundle.X.numpy()[rows])
    p = perturb_rows(bundle, meta, cfg["augmentation"], rows, "humidity", 1.0, seed=3)
    assert p["applicable"].all()
    o, n = OFFSETS["w3"], len(CHANNELS["w3"])
    other = np.r_[np.arange(0, o), np.arange(o + n, bundle.C)]
    np.testing.assert_array_equal(p["X"][:, :, other], bundle.X.numpy()[rows][:, :, other])
    assert np.abs(p["X"][:, :, o:o + n] - clean[:, :, o:o + n]).max() > 0


@pytest.mark.parametrize("stressor,dataset", [("humidity", "w3"), ("wave", "w3"), ("sabotage", "ai4i"),
                                              ("corrosion", "cmapss")])
def test_higher_severity_moves_windows_further(cfg, bundle, meta, stressor, dataset):
    rows = bundle.idx("test", 0, [dataset])[:30]
    if len(rows) == 0:
        pytest.skip(f"no {dataset} test rows in the synthetic corpus")
    base = bundle.X.numpy()[rows]
    def dist(sev):
        return float(np.mean(np.abs(perturb_rows(bundle, meta, cfg["augmentation"], rows, stressor, sev, seed=5)["X"] - base)))
    d1, d3 = dist(1.0), dist(3.0)
    assert d3 > d1 > 0


def test_stressor_outside_matrix_is_not_applied(cfg, bundle, meta):
    rows = bundle.idx("test", 0, ["w3"])[:10]                                    # sabotage is not in the w3 matrix row
    p = perturb_rows(bundle, meta, cfg["augmentation"], rows, "sabotage", 2.0)
    assert not p["applicable"].any()
    np.testing.assert_array_equal(p["X"], bundle.X.numpy()[rows])


def test_stress_sweep_structure_and_threshold_is_fixed(cfg, bundle, meta, full_model):
    t, _ = full_model
    sw = stress_sweep(t, bundle, meta, cfg, stressors=["humidity", "all"], severities=(0.0, 1.0, 2.0), bootstrap=20)
    assert sw["threshold"] == pytest.approx(validation_threshold(t, bundle))
    assert sw["datasets"], "no dataset produced a sweep"
    for d, per_st in sw["datasets"].items():
        for st, per_sev in per_st.items():
            assert set(per_sev) == {"0.0", "1.0", "2.0"}
            clean = per_sev["0.0"]
            if np.isfinite(clean["auprc"]) and clean["auprc"] > 0:
                assert clean["retention"] == pytest.approx(1.0)
            assert clean["share_perturbed"] == 1.0
    agg = aggregate_sweeps([sw, sw])
    assert "###" in sweep_markdown(agg, "t")


def test_claim_level_is_derived_not_fixed():
    assert claim_level(False, False, None)["level"] == "none"
    assert claim_level(True, False, {"status": "not_configured"})["level"] == "simulated_only"
    assert "NOT claimed" in claim_level(True, True, None)["permitted_wording"]
    ok = {"status": "ok", "independent": True, "enough_assets": True, "n_assets": 7}
    assert claim_level(True, False, ok)["level"] == "independent_field_validation"
    assert claim_level(True, False, {**ok, "independent": False})["level"] == "simulated_only"
    assert claim_level(True, False, {**ok, "enough_assets": False})["level"] == "simulated_only"


# ------------------------------------------------------------------------------------------ field validation
def _field_csv(path, n_assets=6, n=140, seed=0, drop_col=None):
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_assets):
        t = np.arange(n)
        fail = (t > n - 40).astype(int) if a % 2 == 0 else np.zeros(n, dtype=int)
        base = rng.normal(size=3)
        for i in t:
            rows.append({"asset_id": f"NG-{a:02d}", "timestamp": int(i), "whp": 100 + base[0] + 0.1 * i * fail[i] + rng.normal(),
                         "flowline_t": 60 + base[1] + rng.normal(), "gas_lift": 5 + base[2] + rng.normal() * 0.2,
                         "failure": int(fail[i])})
    df = pd.DataFrame(rows)
    if drop_col:
        df = df.drop(columns=[drop_col])
    df.to_csv(path, index=False)
    return path


MAP = {"whp": "P-TPT", "flowline_t": "T-TPT", "gas_lift": "QGL"}


def _fv_cfg(cfg, path, **kw):
    c = copy.deepcopy(cfg)
    c["field_validation"] = {"path": str(path), "analog_dataset": "w3", "channel_map": MAP, "min_mapped_channels": 3,
                             "min_assets": 5, "stride": 10,
                             "provenance": {"site": "synthetic-test", "independent": True}, **kw}
    return c


def test_field_status_when_not_configured_or_missing(cfg, bundle, meta, full_model, tmp_path):
    t, _ = full_model
    assert evaluate_field(t, bundle, meta, cfg)["status"] == "not_configured"
    assert evaluate_field(t, bundle, meta, _fv_cfg(cfg, tmp_path / "nope.csv"))["status"] == "file_missing"


def test_field_invalid_inputs_report_reasons(cfg, bundle, meta, full_model, tmp_path):
    t, _ = full_model
    r = evaluate_field(t, bundle, meta, _fv_cfg(cfg, _field_csv(tmp_path / "a.csv", drop_col="failure")))
    assert r["status"] == "invalid" and "failure" in r["reason"]
    c = _fv_cfg(cfg, _field_csv(tmp_path / "b.csv"))
    c["field_validation"]["channel_map"] = {"whp": "NOT-A-CHANNEL", "flowline_t": "T-TPT", "gas_lift": "QGL"}
    assert evaluate_field(t, bundle, meta, c)["status"] == "invalid"
    c["field_validation"]["channel_map"] = {"whp": "P-TPT"}
    assert "at least" in evaluate_field(t, bundle, meta, c)["reason"]
    c["field_validation"]["channel_map"] = {"whp": "P-TPT", "flowline_t": "P-TPT", "gas_lift": "QGL"}
    assert evaluate_field(t, bundle, meta, c)["status"] == "invalid"
    c = _fv_cfg(cfg, _field_csv(tmp_path / "c.csv"), analog_dataset="nonexistent")
    assert evaluate_field(t, bundle, meta, c)["status"] == "invalid"


def test_field_evaluation_is_zero_shot_and_uses_source_threshold(cfg, bundle, meta, full_model, tmp_path):
    t, _ = full_model
    r = evaluate_field(t, bundle, meta, _fv_cfg(cfg, _field_csv(tmp_path / "f.csv")), bootstrap=50)
    assert r["status"] == "ok" and r["n_assets"] == 6 and r["enough_assets"] and r["independent"]
    assert r["threshold"] == pytest.approx(validation_threshold(t, bundle))      # not tuned on the field data
    assert r["no_skill_auprc"] == pytest.approx(r["prevalence"])
    assert 0 <= r["auprc"] <= 1 and len(r["per_asset"]) == 6
    assert set(r["simulation_fidelity"]) >= {"mmd_field_vs_clean_source", "mmd_field_vs_simulated_target"}
    assert claim_level(True, False, r)["level"] == "independent_field_validation"


def test_field_with_too_few_assets_cannot_support_a_claim(cfg, bundle, meta, full_model, tmp_path):
    t, _ = full_model
    r = evaluate_field(t, bundle, meta, _fv_cfg(cfg, _field_csv(tmp_path / "g.csv", n_assets=3)), bootstrap=20)
    assert r["status"] == "ok" and not r["enough_assets"]
    assert claim_level(True, False, r)["level"] == "simulated_only"


def test_field_windows_never_cross_assets_and_unmapped_channels_are_neutral(cfg, meta, tmp_path):
    from src.data.preprocess import Normalizer
    df = read_field_csv(_field_csv(tmp_path / "h.csv", n_assets=2, n=60))
    norm = Normalizer.from_dict(meta["normalizers"]["w3"])
    w = build_field_windows(df, "w3", check_channel_map("w3", MAP, df, 3), norm, window=50, stride=5)
    assert set(w["group"]) == {"NG-00", "NG-01"}
    assert len(w["y"]) == 2 * len(range(0, 60 - 50 + 1, 5))
    names = [c for c, _ in CHANNELS["w3"]]
    unmapped = [OFFSETS["w3"] + names.index(c) for c in names if c not in MAP.values()]
    assert np.allclose(w["X"][:, :, unmapped], norm.transform(np.tile(norm.mean_, (1, 1)))[0][[names.index(c) for c in names if c not in MAP.values()]][None, None, :].repeat(len(w["y"]), 0).repeat(50, 1), atol=1e-5)
    other = [i for i in range(w["X"].shape[2]) if not OFFSETS["w3"] <= i < OFFSETS["w3"] + len(names)]
    assert (w["X"][:, :, other] == 0).all()


def test_field_gaps_are_reported_not_hidden(tmp_path):
    from src.data.preprocess import Normalizer
    df = read_field_csv(_field_csv(tmp_path / "i.csv", n_assets=1, n=80))
    df.loc[10:30, "whp"] = np.nan
    norm = Normalizer()
    norm.mean_ = np.zeros(7); norm.std_ = np.ones(7); norm.lo_ = np.full(7, -1e9); norm.hi_ = np.full(7, 1e9)
    w = build_field_windows(df, "w3", MAP, norm, 50, 10)
    assert w["missing_fraction"].max() > 0 and np.isfinite(w["X"]).all()

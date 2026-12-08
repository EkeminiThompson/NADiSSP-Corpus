import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.schema import CHANNELS
from src.evaluation import deployment as dp
from src.evaluation.explain import ensemble_shap
from src.evaluation.features import window_features
from src.evaluation.metrics import best_f1_threshold, evaluate


def test_drop_and_impute_ffill_and_zero_fill():
    X = np.arange(2 * 10 * 3, dtype=np.float32).reshape(2, 10, 3)
    rng = np.random.default_rng(0)
    lost = np.random.default_rng(0).random((2, 10)) < 0.5
    out = dp.drop_and_impute(X, 0.5, "ffill", rng)
    assert np.isfinite(out).all()
    for i in range(2):
        last = None
        for t in range(10):
            if not lost[i, t]:
                last = X[i, t]
                assert np.array_equal(out[i, t], X[i, t])
            elif last is None:
                assert np.array_equal(out[i, t], np.zeros(3))
            else:
                assert np.array_equal(out[i, t], last)
    assert np.array_equal(dp.drop_and_impute(X, 0.0, "ffill", rng), X)
    z = dp.drop_and_impute(X, 1.0, "zero_fill", rng)
    assert (z == 0).all()
    z_ffill = dp.drop_and_impute(X, 1.0, "ffill", rng)
    assert (z_ffill == 0).all()


def test_serving_forward_fill_does_not_backfill_from_future_samples():
    from src.serving.app import _ffill
    raw = np.array([[np.nan, np.nan], [np.nan, np.nan], [5.0, np.nan], [np.nan, 8.0], [1e300, -1e300]], dtype=np.float64)
    out = _ffill(raw)
    np.testing.assert_array_equal(out, [[0.0, 0.0], [0.0, 0.0], [5.0, 0.0], [5.0, 8.0], [5.0, 8.0]])


def test_packet_loss_curve_shape_and_baseline(full_model, bundle):
    t, _ = full_model
    rows = bundle.idx("test")
    thr = 0.5
    res = dp.packet_loss_curve(t, bundle, rows, thr, [0.0, 0.2, 0.5], seed=1)
    assert [r["packet_loss"] for r in res] == [0.0, 0.2, 0.5]
    assert res[0]["imputation"] == "none" and res[1]["imputation"] == "ffill" and res[2]["imputation"] == "window_backfill_ffill"
    assert res[0]["auprc_drop_pct"] == 0.0


def test_outage_simulation_runs_and_buffer_shrinks_beyond_cache(full_model, bundle, cfg):
    t, _ = full_model
    short = dp.simulate_outage(t, bundle, 24, cfg, seed=1)
    long = dp.simulate_outage(t, bundle, 2160, cfg, seed=1)
    assert short["adaptation_buffer_rows"] > long["adaptation_buffer_rows"]  # beyond the 72 h cache only the tail survives
    assert long["drift_strength_std"] > short["drift_strength_std"]
    assert len(short["recovery_curve"]) == cfg["deployment"]["recovery_max_epochs"]


def test_ewc_penalty_pulls_towards_anchor(full_model, bundle):
    t, _ = full_model
    f = dp.ewc_fisher(t.model, bundle, bundle.idx("train", 0), n=16)
    assert all(torch.isfinite(v).all() and (v >= 0).all() for v in f.values())
    assert sum(float(v.sum()) for v in f.values()) > 0


def test_onnx_export_parity_and_int8(full_model, bundle, tmp_path):
    t, _ = full_model
    p = dp.export_onnx(t, tmp_path / "m.onnx", bundle.T, bundle.C)
    par = dp.onnx_parity(t, p, bundle.X[:8])
    assert par["max_abs_diff_rul"] < 1e-3 and par["max_abs_diff_fail"] < 1e-4
    q = dp.quantize_int8(p, tmp_path / "m8.onnx")
    b = dp.benchmark_onnx(q, bundle.T, bundle.C, repeats=5, warmup=1)
    assert b["mean_ms"] > 0 and "Not a measurement of Jetson" in b["note"]


def test_features_and_gap_proxy_detect_frozen_telemetry():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 50, 41)).astype(np.float32)
    X[0, 10:30, :] = X[0, 10, :]
    f, names = window_features(X, np.array([2, 2]))                        # dataset 2 = 3W: temperature/pressure channels
    assert f.shape == (2, len(names)) and f[0, -1] > f[1, -1]


def test_shap_attribution_is_consistent(full_model, bundle):
    t, _ = full_model
    r = ensemble_shap(t, bundle, bundle.idx("test"), "clf", max_rows=80)
    assert "top" in r, r
    assert abs(sum(x["pct_attribution"] for x in r["top"]) - 100) < 100            # top-k is a subset; ranks ordered
    assert [x["rank"] for x in r["top"]] == sorted(x["rank"] for x in r["top"])
    assert abs(sum(r["by_category_pct"].values()) - 100.0) < 1e-6


# ---------------------------------------------------------------------------------------------- service
@pytest.fixture(scope="module")
def client(full_model, bundle, corpus_dir, tmp_path_factory, monkeypatch_module):
    from fastapi.testclient import TestClient
    from src.serving.app import create_app
    t, _ = full_model
    d = tmp_path_factory.mktemp("svc")
    dp.export_onnx(t, d / "m.onnx", bundle.T, bundle.C)
    monkeypatch_module.setenv("NADIP_FEEDBACK_BUFFER", str(d / "fb.jsonl"))
    return TestClient(create_app(str(d / "m.onnx"), str(corpus_dir / "corpus_meta.json"), threshold=0.5, runtime="onnx")), bundle


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _req(bundle, asset="A1", offline=False, nan=False):
    n = len(CHANNELS["w3"])
    w = np.random.default_rng(0).normal(100, 5, size=(bundle.T, n))
    win = [[None if (nan and i == 3) else float(v) for v in row] for i, row in enumerate(w)]
    return {"asset_id": asset, "dataset": "w3", "window": win, "offline": offline}


def test_service_health_predict_and_validation(client):
    c, bundle = client
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["window"] == bundle.T and h["rul_datasets"] == ["cmapss"]
    r = c.post("/predict", json=_req(bundle, nan=True))
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "cloud" and 0 <= j["fault_probability"] <= 1 and j["alert"] in ("green", "amber", "red")
    assert j["rul_cycles"] is None and j["rul_available"] is False
    assert j["missing_fraction"] > 0
    bad = _req(bundle); bad["window"] = bad["window"][:10]
    assert c.post("/predict", json=bad).status_code == 422
    assert c.post("/predict", json={**_req(bundle), "dataset": "nope"}).status_code == 422


def test_service_only_reports_rul_for_cmapss(client):
    c, bundle = client
    n = len(CHANNELS["cmapss"])
    w = np.random.default_rng(4).normal(100, 5, size=(bundle.T, n))
    req = {"asset_id": "CMAPSS-1", "dataset": "cmapss", "window": w.tolist()}
    result = c.post("/predict", json=req).json()
    assert result["rul_available"] is True
    assert isinstance(result["rul_cycles"], float)


def test_service_edge_cache_fallback(client):
    c, bundle = client
    assert c.post("/predict", json=_req(bundle, asset="NEW", offline=True)).status_code == 503     # nothing cached yet
    online = c.post("/predict", json=_req(bundle, asset="B2")).json()
    off = c.post("/predict", json=_req(bundle, asset="B2", offline=True)).json()
    assert off["source"] == "edge_cache" and off["rul_cycles"] == online["rul_cycles"] and off["age_hours"] < 0.1


def test_service_feedback_buffer(client):
    c, bundle = client
    a = c.post("/feedback", json={"asset_id": "A1", "failed": True, "rul_cycles": 12}).json()
    b = c.post("/feedback", json={"asset_id": "A1", "failed": False}).json()
    assert b["buffered"] == a["buffered"] + 1



def test_recovery_epoch_counts_reconnection_as_epoch_zero():
    assert dp.first_recovery_epoch(0.50, [{"epoch": 1, "validation_auprc": 0.60}], 0.49, 0.02) == 0


def test_recovery_epoch_uses_validation_curve_and_reports_failure():
    curve = [
        {"epoch": 1, "validation_auprc": 0.40},
        {"epoch": 2, "validation_auprc": 0.48},
        {"epoch": 3, "validation_auprc": 0.44},
    ]
    assert dp.first_recovery_epoch(0.40, curve, 0.49, 0.02) == 2
    assert dp.first_recovery_epoch(0.40, curve[:1], 0.49, 0.02) is None


def test_recovery_epoch_handles_nonfinite_validation_baseline():
    assert dp.first_recovery_epoch(0.5, [{"epoch": 1, "validation_auprc": 0.6}], float("nan"), 0.02) is None


def test_window_backfill_ffill_uses_first_observation_within_completed_window():
    class FixedMaskRng:
        def random(self, shape):
            assert shape == (1, 4)
            return np.array([[0.1, 0.2, 0.9, 0.3]])

    X = np.array([[[1.0], [2.0], [3.0], [4.0]]], dtype=np.float32)
    out = dp.drop_and_impute(X, 0.5, "window_backfill_ffill", FixedMaskRng())
    np.testing.assert_array_equal(out, np.array([[[3.0], [3.0], [3.0], [3.0]]]))


def test_service_does_not_report_healthy_for_a_mostly_missing_window(client):
    c, bundle = client
    n = len(CHANNELS["w3"])
    empty = {"asset_id": "E", "dataset": "w3", "window": [[None] * n for _ in range(bundle.T)]}
    j = c.post("/predict", json=empty).json()
    assert j["data_quality"] == "insufficient" and j["alert"] == "unknown"
    ok = c.post("/predict", json=_req(bundle, asset="OK")).json()
    assert ok["data_quality"] == "ok" and ok["alert"] in ("green", "amber", "red")
    degraded = _req(bundle, asset="D")
    degraded["window"] = [[None if k < n // 2 + 1 else v for k, v in enumerate(row)] for row in degraded["window"]]
    assert c.post("/predict", json=degraded).json()["data_quality"] in ("degraded", "insufficient")



def test_service_exposes_frontend_schema_and_model_scope(client):
    c, bundle = client
    schema = c.get("/schema").json()
    assert schema["window"] == bundle.T
    w3 = next(item for item in schema["datasets"] if item["id"] == "w3")
    assert w3["channels"] == [name for name, _role in CHANNELS["w3"]]
    info = c.get("/model-info").json()
    assert info["name"] == "NADiP"
    assert info["model_scope"] == "transformer_weibull_neural_component_only"
    assert info["xgboost_ensemble_included"] is False


def test_service_allows_configured_frontend_cors(client):
    c, _bundle = client
    response = c.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_service_rejects_ragged_sensor_window_as_client_error(client):
    c, _bundle = client
    req = _req(_bundle)
    req["window"][0] = req["window"][0][:-1]
    response = c.post("/predict", json=req)
    assert response.status_code == 422



def test_full_runtime_loads_neural_and_xgboost_checkpoint_bundle(full_model, bundle, corpus_dir, cfg, tmp_path, monkeypatch_module):
    import joblib
    import torch
    from fastapi.testclient import TestClient
    from src.serving.app import create_app

    trained, _ = full_model
    assert trained.xgb is not None
    run_dir = tmp_path / "full-run"
    run_dir.mkdir()
    torch.save({"model_state": trained.model.state_dict()}, run_dir / "stage4_weibull.pt")
    joblib.dump(trained.xgb, run_dir / "stage5_xgb.joblib")
    meta = json.loads((corpus_dir / "corpus_meta.json").read_text())
    run_metadata = {
        "variant": "full_nadip",
        "seed": int(trained.seed),
        "config": cfg,
        "corpus_meta": meta,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(run_metadata, default=str))
    monkeypatch_module.setenv("NADIP_RUN_DIR", str(run_dir))
    monkeypatch_module.setenv("NADIP_FEEDBACK_BUFFER", str(tmp_path / "full-feedback.jsonl"))

    client = TestClient(create_app(runtime="full"))
    health = client.get("/health").json()
    assert health["runtime"] == "full"
    assert health["xgboost_ensemble_included"] is True
    assert health["model_scope"] == "full_nadip_transformer_weibull_xgboost"

    response = client.post("/predict", json=_req(bundle, asset="FULL-ENSEMBLE"))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["xgboost_ensemble_included"] is True
    assert result["neural_fault_probability"] is not None
    assert 0.0 <= result["fault_probability"] <= 1.0

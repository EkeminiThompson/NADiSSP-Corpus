#!/usr/bin/env python
"""Objective 4 deployment evaluation on THIS HOST (not an edge device).

Per seed: neural ONNX parity, INT8 quantisation, XGBoost ONNX export and parity, end-to-end ensemble parity
(ONNX neural -> numpy window features -> ONNX XGBoost -> blend), CPU latency/throughput/size/memory.
Once: API behaviour (validation, missing values, out-of-distribution input, cache fallback, fault injection,
feedback endpoint) through an in-process FastAPI client. Every check records expected and observed.
Nothing is trained. Host numbers are not edge-device numbers.

    python scripts/deployment_evaluation.py --config configs/corpus_v7_missing_aware.yaml --seeds 42 43 \
        --set paths.processed_dir=<corpus> --set paths.checkpoint_dir=<ckpt> --output-dir experiments/<new>
"""
from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path
from unittest import mock

import _boot  # noqa: F401
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.config import add_common_args, load_config, resolve_path
from src.data.schema import CHANNELS
from src.evaluation import deployment as dp
from src.evaluation.cpu_benchmark import host_info, load_trained_for_inference
from src.evaluation.features import window_features
from src.experiment.provenance import write_checksums, write_json
from src.pipeline import get_bundle


class _ExportFull(torch.nn.Module):
    """Neural component with the embedding exposed, so the XGBoost stage can be fed from ONNX outputs."""

    def __init__(self, model, use_weibull):
        super().__init__(); self.m, self.use_weibull = model, use_weibull

    def forward(self, x):
        out = self.m(x)
        rul = self.m.weibull.rul_median(out["z"]) if self.use_weibull else out["rul"]
        return rul.clamp(0, self.m.rul_scale), torch.sigmoid(out["fail_logit"]), out["z"]


def export_full(trained, path, T, C):
    import inspect
    m = _ExportFull(copy.deepcopy(trained.model).cpu().eval(), trained.variant.use_weibull).eval()
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(m, (torch.randn(2, T, C),), str(path), input_names=["window"],
                      output_names=["rul", "fail_prob", "z"],
                      dynamic_axes={k: {0: "batch"} for k in ("window", "rul", "fail_prob", "z")}, opset_version=17, **extra)
    return Path(path)


def timings(fn, repeats=200, warmup=10):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        a = time.perf_counter(); fn(); t.append((time.perf_counter() - a) * 1000)
    t = np.asarray(t)
    return {"mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "repeats": repeats}


def safe(fn):
    try:
        return fn()
    except Exception as exc:   # recorded, never converted into a pass
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def xgb_to_onnx(model, n_features, path):
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = convert_xgboost(model, initial_types=[("Z", FloatTensorType([None, n_features]))], target_opset=15)
    Path(path).write_bytes(onx.SerializeToString())
    return Path(path)


def per_seed(cfg, bundle, meta, seed, work: Path, rows):
    trained = load_trained_for_inference(cfg, bundle, meta, seed)
    X = bundle.X[torch.from_numpy(rows)]
    ids = bundle.dataset[rows]
    y = bundle.fail[torch.from_numpy(rows)].numpy()
    ref = trained.predict(X, ids)
    T, C = bundle.T, bundle.C
    rec = {"seed": seed, "n_rows": int(len(rows))}
    # --- neural ONNX + INT8
    fp32 = dp.export_onnx(trained, work / f"nadip_s{seed}.onnx", T, C)
    int8 = safe(lambda: dp.quantize_int8(fp32, work / f"nadip_s{seed}_int8.onnx"))
    def run(path):
        s = dp.ort_session(path)
        o = [s.run(None, {"window": X.numpy()[i:i + 256]}) for i in range(0, len(X), 256)]
        return np.concatenate([a[0] for a in o]), np.concatenate([a[1] for a in o])
    r32, p32 = run(fp32)
    nr, npf = ref["transformer_rul"], ref["transformer_fail_prob"]
    rec["neural_onnx_fp32"] = {"max_abs_diff_rul": float(np.abs(r32 - nr).max()), "max_abs_diff_fail_prob": float(np.abs(p32 - npf).max()),
                               "auprc_torch": float(average_precision_score(y, npf)), "auprc_onnx": float(average_precision_score(y, p32)),
                               "size_bytes": fp32.stat().st_size, "scope": "neural component only"}
    if isinstance(int8, Path):
        r8, p8 = run(int8)
        has = bundle.has_rul[torch.from_numpy(rows)].numpy().astype(bool)
        rec["neural_onnx_int8"] = {"max_abs_diff_rul_vs_fp32": float(np.abs(r8 - r32).max()), "max_abs_diff_fail_prob_vs_fp32": float(np.abs(p8 - p32).max()),
                                   "auprc": float(average_precision_score(y, p8)), "auprc_delta_vs_fp32": float(average_precision_score(y, p8) - average_precision_score(y, p32)),
                                   "rul_rmse_delta_vs_fp32": (float(np.sqrt(np.mean((r8[has] - bundle.rul[torch.from_numpy(rows)].numpy()[has]) ** 2))
                                                                  - np.sqrt(np.mean((r32[has] - bundle.rul[torch.from_numpy(rows)].numpy()[has]) ** 2))) if has.any() else None),
                                   "size_bytes": int8.stat().st_size, "size_ratio_vs_fp32": int8.stat().st_size / fp32.stat().st_size,
                                   "note": "dynamic INT8 weights; accuracy change is measured, not assumed"}
    else:
        rec["neural_onnx_int8"] = int8
    # --- XGBoost ONNX and end-to-end ensemble
    if trained.xgb is not None:
        full = export_full(trained, work / f"nadip_full_s{seed}.onnx", T, C)
        s = dp.ort_session(full)
        outs = [s.run(None, {"window": X.numpy()[i:i + 256]}) for i in range(0, len(X), 256)]
        rul_o, prob_o, z_o = (np.concatenate([o[k] for o in outs]) for k in range(3))
        feats, _ = window_features(X.numpy(), ids)
        Z = np.concatenate([z_o, feats, rul_o[:, None]], axis=1).astype(np.float32)
        w = trained.xgb["weight"]; rul_f, prob_f = rul_o.copy(), prob_o.copy()
        xr = {}
        for kind in ("reg", "clf"):
            mdl = trained.xgb.get(kind)
            if mdl is None:
                xr[kind] = {"status": "absent"}; continue
            def conv(mdl=mdl, kind=kind):
                p = xgb_to_onnx(mdl, Z.shape[1], work / f"xgb_{kind}_s{seed}.onnx")
                sess = dp.ort_session(p)
                out = sess.run(None, {"Z": Z})
                if kind == "reg":
                    got = np.asarray(out[0]).reshape(-1); want = mdl.predict(Z)
                else:
                    got = np.asarray(out[1])
                    got = np.array([d[1] for d in got]) if got.dtype == object else got[:, 1]
                    want = mdl.predict_proba(Z)[:, 1]
                return got, {"status": "ok", "max_abs_diff_vs_native": float(np.abs(got - want).max()), "size_bytes": p.stat().st_size,
                             "n_rows": int(len(Z))}
            res = safe(lambda: conv())
            if isinstance(res, tuple):
                got, xr[kind] = res
                if kind == "reg":
                    rul_f = (1 - w) * rul_o + w * np.clip(got, 0, trained.model.rul_scale)
                else:
                    prob_f = (1 - w) * prob_o + w * got
            else:
                xr[kind] = res
        rec["xgboost_onnx"] = xr
        if all(v.get("status") == "ok" for v in xr.values() if v.get("status") != "absent"):
            rec["ensemble_end_to_end_onnx"] = {
                "max_abs_diff_rul": float(np.abs(rul_f - ref["rul"]).max()), "max_abs_diff_fail_prob": float(np.abs(prob_f - ref["fail_prob"]).max()),
                "auprc_native": float(average_precision_score(y, ref["fail_prob"])), "auprc_onnx_pipeline": float(average_precision_score(y, prob_f)),
                "note": "ONNX neural -> numpy window features -> ONNX XGBoost -> blend. The serving API does NOT serve this ensemble (neural ONNX only)."}
    # --- host performance
    sess32 = dp.ort_session(fp32); x1 = X.numpy()[:1]; x32 = X.numpy()[:32]
    perf = {"onnx_fp32_batch1": timings(lambda: sess32.run(None, {"window": x1}))}
    if isinstance(int8, Path):
        s8 = dp.ort_session(int8); perf["onnx_int8_batch1"] = timings(lambda: s8.run(None, {"window": x1}))
    b32 = timings(lambda: sess32.run(None, {"window": x32}), repeats=50)
    perf["onnx_fp32_batch32"] = {**b32, "throughput_seq_per_s": 32000.0 / b32["mean_ms"]}
    torch.set_num_threads(1)
    with torch.no_grad():
        perf["torch_neural_batch1"] = timings(lambda: trained.model(x1_t := X[:1]))
        perf["full_ensemble_native_batch1"] = timings(lambda: trained.predict(X[:1], ids[:1]), repeats=100)
    perf["peak_rss_mb_process"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    perf["note"] = "this host only; process-wide peak RSS includes the corpus in memory"
    rec["host_performance"] = perf
    return rec, fp32


def api_checks(cfg, bundle, meta_path, onnx_path, work: Path):
    from fastapi.testclient import TestClient
    import os
    from src.serving.app import create_app
    os.environ["NADIP_FEEDBACK_BUFFER"] = str(work / "feedback.jsonl")
    client = TestClient(create_app(str(onnx_path), str(meta_path), threshold=0.5))
    rng = np.random.default_rng(0)
    T = bundle.T
    nw, nc = len(CHANNELS["w3"]), len(CHANNELS["cmapss"])
    def win(c, mean=100.0, sd=5.0, nan_frac=0.0):
        w = rng.normal(mean, sd, size=(T, c)); m = rng.random(w.shape) < nan_frac
        return [[None if m[i, j] else float(w[i, j]) for j in range(c)] for i in range(T)]
    checks = []
    def add(name, expected, observed, ok, **extra):
        checks.append({"check": name, "expected": expected, "observed": observed, "pass": bool(ok), **extra})
    def post(body):
        r = client.post("/predict", json=body); return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else None)
    h = client.get("/health").json()
    add("health", "status ok", h.get("status"), h.get("status") == "ok", detail=h)
    for ds, c in (("w3", nw), ("cmapss", nc)):
        code, j = post({"asset_id": f"v-{ds}", "dataset": ds, "window": win(c)})
        ok = code == 200 and 0 <= j["fault_probability"] <= 1 and (j["rul_cycles"] is not None) == (ds == "cmapss")
        add(f"valid_{ds}", "200, probability in [0,1], RUL only for cmapss", code, ok)
    code, j = post({"asset_id": "miss", "dataset": "w3", "window": win(nw, nan_frac=0.3)})
    add("missing_30pct", "200 with missing_fraction ~0.3, data_quality degraded", code,
        code == 200 and 0.2 < j["missing_fraction"] < 0.4 and j.get("data_quality") in ("ok", "degraded"), missing_fraction=j and j.get("missing_fraction"))
    code, j = post({"asset_id": "allmiss", "dataset": "w3", "window": [[None] * nw for _ in range(T)]})
    add("all_values_missing", "200, alert 'unknown', data_quality 'insufficient' (never a healthy alert)", code,
        code == 200 and j.get("alert") == "unknown" and j.get("data_quality") == "insufficient", alert=j and j.get("alert"))
    code, j = post({"asset_id": "huge", "dataset": "w3", "window": win(nw, mean=1e39)})
    add("values_beyond_float32", "200, treated as missing", code, code == 200 and j["missing_fraction"] > 0.9, missing_fraction=j and j.get("missing_fraction"))
    for name, body in {"wrong_length": {"asset_id": "a", "dataset": "w3", "window": win(nw)[:T - 1]},
                       "wrong_channels": {"asset_id": "a", "dataset": "w3", "window": win(nw + 1)},
                       "empty_window": {"asset_id": "a", "dataset": "w3", "window": []},
                       "unknown_dataset": {"asset_id": "a", "dataset": "nope", "window": win(nw)},
                       "non_numeric": {"asset_id": "a", "dataset": "w3", "window": [["x"] * nw for _ in range(T)]},
                       "missing_field": {"dataset": "w3", "window": win(nw)}}.items():
        code, _ = post(body); add(f"reject_{name}", "422", code, code == 422)
    # out-of-distribution (outputs must stay finite and bounded; alert behaviour is reported, not judged)
    meta = json.loads(Path(meta_path).read_text()); rec = meta["normalizers"]["w3"]
    mu, sd_ = np.asarray(rec["mean"]), np.asarray(rec["std"])
    def ood(name, window):
        code, j = post({"asset_id": f"ood-{name}", "dataset": "w3", "window": window})
        add(f"ood_{name}", "200, finite probability in [0,1]", code, code == 200 and 0 <= j["fault_probability"] <= 1,
            fault_probability=j and j["fault_probability"], alert=j and j["alert"])
    ood("training_mean_constant", [list(map(float, mu)) for _ in range(T)])
    ood("x1000_scale", [[float(v) * 1000 for v in row] for row in np.tile(mu, (T, 1)) + rng.normal(0, 1, (T, nw)) * sd_])
    ood("negative_extreme", [[-1e12] * nw for _ in range(T)])
    ood("white_noise_at_training_scale", (np.tile(mu, (T, 1)) + rng.normal(0, 1, (T, nw)) * sd_).tolist())
    # cache / outage behaviour
    code, _ = post({"asset_id": "never-seen", "dataset": "w3", "window": win(nw), "offline": True})
    add("offline_without_cache", "503", code, code == 503)
    w = win(nw); online = post({"asset_id": "cached", "dataset": "w3", "window": w})[1]
    code, off = post({"asset_id": "cached", "dataset": "w3", "window": w, "offline": True})
    add("offline_with_cache", "200 from edge_cache equal to last online prediction", code,
        code == 200 and off["source"] == "edge_cache" and off["fault_probability"] == online["fault_probability"])
    short = TestClient(create_app(str(onnx_path), str(meta_path), threshold=0.5, ))
    os.environ["NADIP_CACHE_HOURS"] = "0.00001"
    try:
        short = TestClient(create_app(str(onnx_path), str(meta_path), threshold=0.5))
    finally:
        os.environ.pop("NADIP_CACHE_HOURS", None)
    short.post("/predict", json={"asset_id": "e", "dataset": "w3", "window": w}); time.sleep(0.1)
    code = short.post("/predict", json={"asset_id": "e", "dataset": "w3", "window": w, "offline": True}).status_code
    add("cache_expiry", "503 after the cache limit", code, code == 503)
    import onnxruntime as ort
    with mock.patch.object(ort.InferenceSession, "run", side_effect=RuntimeError("injected inference failure")):
        c1 = post({"asset_id": "cached", "dataset": "w3", "window": w}); c2 = post({"asset_id": "uncached", "dataset": "w3", "window": w})
    add("inference_failure_with_cache", "200 from edge_cache", c1[0], c1[0] == 200 and c1[1]["source"] == "edge_cache")
    add("inference_failure_without_cache", "503, not a crash", c2[0], c2[0] == 503)
    # feedback endpoint
    ok = client.post("/feedback", json={"asset_id": "x", "failed": True}).status_code
    bad = client.post("/feedback", json={"asset_id": "x"}).status_code
    add("feedback_accepts_valid", "200", ok, ok == 200); add("feedback_rejects_invalid", "422", bad, bad == 422)
    # latency / throughput through the in-process client
    body = {"asset_id": "perf", "dataset": "w3", "window": win(nw)}
    lat = timings(lambda: client.post("/predict", json=body), repeats=200)
    t0 = time.perf_counter(); n = 300
    for i in range(n):
        client.post("/predict", json=body)
    thr = n / (time.perf_counter() - t0)
    return {"checks": checks, "n_pass": sum(c["pass"] for c in checks), "n_checks": len(checks),
            "request_latency": {**lat, "scope": "in-process FastAPI TestClient, single window, includes JSON and normalisation; no network"},
            "sequential_throughput_req_per_s": thr,
            "not_implemented_safeguards": ["authentication/authorisation", "rate limiting", "request-size limit beyond shape validation",
                                          "TLS (deployment-layer concern)", "request logging and metrics (only /health counters exist)",
                                          "batch endpoint (one window per request)", "serving of the XGBoost ensemble"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-rows", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=False)
    work = out / "_work"; work.mkdir()
    bundle, meta = get_bundle(cfg)
    test = bundle.idx("test")
    rows = np.sort(np.random.default_rng(0).choice(test, size=min(a.n_rows, len(test)), replace=False))
    seeds_out, first = [], None
    for s in a.seeds:
        rec, onnx = per_seed(cfg, bundle, meta, s, work, rows)
        seeds_out.append(rec); first = first or onnx
        print(f"seed {s}: ensemble parity", rec.get("ensemble_end_to_end_onnx", {}).get("max_abs_diff_fail_prob"), flush=True)
    meta_path = Path(resolve_path(cfg, "processed_dir")) / "corpus_meta.json"
    api = api_checks(cfg, bundle, meta_path, first, work)
    import shutil; shutil.rmtree(work)
    write_json({"host": host_info(), "scope_note": "host measurements only; edge-device latency is blocked (no hardware)",
                "corpus_fingerprint": meta.get("fingerprint"), "seeds": a.seeds, "test_rows_sampled": int(len(rows)),
                "per_seed": seeds_out, "api": api}, out / "deployment_evaluation.json")
    write_checksums(out)
    print(f"API checks: {api['n_pass']}/{api['n_checks']} passed")
    for c in api["checks"]:
        if not c["pass"]:
            print("  FAIL", c["check"], c["expected"], c["observed"])


if __name__ == "__main__":
    main()

"""FastAPI inference service for NADiP.

Set NADIP_RUNTIME=full to load the trained transformer-Weibull checkpoint and
stage-5 XGBoost ensemble from NADIP_RUN_DIR. Set NADIP_RUNTIME=onnx for the
lighter ONNX neural-component-only path.

Full runtime expects run_metadata.json, stage4_weibull.pt and
stage5_xgb.joblib in the selected run directory. The metadata contains the
checkpoint-matched fitted preprocessing statistics.
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..data.loaders import never_observed_mask
from ..data.preprocess import Normalizer
from ..data.representation import is_centred, masks_missing
from ..data.schema import CHANNELS, DATASET_ID, N_CHANNELS, to_unified


class PredictRequest(BaseModel):
    asset_id: str = Field(min_length=1, max_length=128)
    dataset: str
    window: List[List[Optional[float]]] = Field(
        description="T x C_dataset raw sensor values; null or blank CSV cells are missing."
    )
    offline: bool = False


class FeedbackRequest(BaseModel):
    asset_id: str
    failed: bool
    rul_cycles: Optional[float] = None
    window: Optional[List[List[Optional[float]]]] = None
    dataset: Optional[str] = None


def _ffill(x: np.ndarray) -> np.ndarray:
    """Causal per-channel forward fill; leading/all-missing values are zero-initialised."""
    values = np.asarray(x, dtype=np.float64).copy()
    invalid = (~np.isfinite(values)) | (np.abs(values) > np.finfo(np.float32).max)
    values[invalid] = np.nan
    out = values.astype(np.float32)
    for j in range(out.shape[1]):
        valid = np.flatnonzero(np.isfinite(out[:, j]))
        if len(valid) == 0:
            out[:, j] = 0.0
            continue
        positions = np.searchsorted(valid, np.arange(len(out)), side="right") - 1
        leading = positions < 0
        positions = np.maximum(positions, 0)
        out[:, j] = out[valid[positions], j]
        out[leading, j] = 0.0
    return out


def create_app(
    model_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    threshold: Optional[float] = None,
    runtime: Optional[str] = None,
) -> FastAPI:
    runtime = (runtime or os.environ.get("NADIP_RUNTIME", "full")).strip().lower()
    if runtime not in {"full", "onnx"}:
        raise ValueError("NADIP_RUNTIME must be 'full' or 'onnx'")

    thr = float(threshold if threshold is not None else os.environ.get("NADIP_THRESHOLD", 0.5))
    cache_hours = float(os.environ.get("NADIP_CACHE_HOURS", 72))
    buffer_path = Path(os.environ.get("NADIP_FEEDBACK_BUFFER", "feedback_buffer.jsonl"))
    critical_rul = float(os.environ.get("NADIP_CRITICAL_RUL", 30))
    early_rul = float(os.environ.get("NADIP_EARLY_RUL", 70))
    max_missing = float(os.environ.get("NADIP_MAX_MISSING", 0.8))
    degraded_missing = float(os.environ.get("NADIP_DEGRADED_MISSING", 0.3))

    sess = None
    trained = None
    if runtime == "full":
        import joblib
        import torch
        from ..models.nadip import NADIP
        from ..training.runner import DEVICE, Trained
        from ..training.variants import VARIANTS

        run_dir = Path(os.environ.get("NADIP_RUN_DIR", "models"))
        run_meta_path = run_dir / "run_metadata.json"
        neural_path = run_dir / "stage4_weibull.pt"
        xgb_path = run_dir / "stage5_xgb.joblib"
        for required in (run_meta_path, neural_path, xgb_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Full NADiP runtime requires {required}. Run scripts/export_serving_model.py first."
                )
        run = json.loads(run_meta_path.read_text(encoding="utf-8"))
        variant_name = run.get("variant", "full_nadip")
        seed = int(run.get("seed", -1))
        if variant_name not in VARIANTS or not VARIANTS[variant_name].use_xgb or not VARIANTS[variant_name].use_weibull:
            raise ValueError("Full runtime requires a checkpoint with both Weibull and XGBoost stages.")
        cfg, meta = run["config"], run["corpus_meta"]
        n_channels = int(meta.get("n_channels", N_CHANNELS))
        if n_channels != N_CHANNELS:
            raise ValueError(f"Checkpoint schema has {n_channels} channels; this service expects {N_CHANNELS}.")
        torch.set_num_threads(max(1, int(os.environ.get("NADIP_TORCH_THREADS", "1"))))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        model = NADIP(n_channels=n_channels, mcfg=cfg["model"], rul_scale=float(cfg["data"]["rul_cap"]))
        checkpoint = torch.load(neural_path, map_location="cpu", weights_only=False)
        state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        xgb_models = joblib.load(xgb_path)
        trained = Trained(variant=VARIANTS[variant_name], seed=seed, model=model, xgb=xgb_models)
        model_label = f"{variant_name}_seed{seed}"
        model_scope = "full_nadip_transformer_weibull_xgboost"
        xgboost_included = True
    else:
        import onnxruntime as ort
        model_path = model_path or os.environ.get("NADIP_MODEL", "models/nadip.onnx")
        meta_path = meta_path or os.environ.get("NADIP_META", "models/corpus_meta.json")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"NADiP ONNX model not found at {model_path}. Run scripts/export_serving_model.py first.")
        if not Path(meta_path).is_file():
            raise FileNotFoundError(f"NADiP corpus metadata not found at {meta_path}.")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        model_label = Path(model_path).name
        model_scope = "transformer_weibull_neural_component_only"
        xgboost_included = False

    if any(is_centred(value) for value in meta["normalizers"].values()):
        raise ValueError("window_centred corpora are a sensitivity analysis and are not supported for serving")
    norms = {name: Normalizer.from_dict(value) for name, value in meta["normalizers"].items()}
    window = int(meta["window"])
    cache: "OrderedDict[str, dict]" = OrderedDict()

    app = FastAPI(
        title="NADiP Predictive Maintenance API",
        description="Research prototype for multivariate industrial sensor-window prognostics.",
        version="1.2.0",
    )
    origins = [value.strip() for value in os.environ.get(
        "NADIP_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if value.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    def tier(rul: Optional[float], probability: float) -> str:
        if probability >= thr or (rul is not None and rul <= critical_rul):
            return "red"
        if probability >= thr / 2 or (rul is not None and rul <= early_rul):
            return "amber"
        return "green"

    def from_cache(asset: str) -> Optional[dict]:
        entry = cache.get(asset)
        if entry is None:
            return None
        age_h = (time.time() - entry["ts"]) / 3600.0
        if age_h > cache_hours:
            return None
        return {**entry["pred"], "source": "edge_cache", "age_hours": age_h}

    @app.get("/")
    def root():
        return {"service": "NADiP Predictive Maintenance API", "docs": "/docs", "health": "/health"}

    @app.get("/health")
    def health():
        return {
            "status": "ok", "model": model_label, "runtime": runtime, "model_scope": model_scope,
            "xgboost_ensemble_included": xgboost_included, "window": window, "n_channels": N_CHANNELS,
            "cache_entries": len(cache), "cache_limit_hours": cache_hours,
            "datasets": sorted(norms),
            "rul_datasets": sorted(
                name for name, value in meta.get("datasets", {}).items() if value.get("has_rul", False)
            ),
        }

    @app.get("/schema")
    def schema():
        """Exact sensor channel order and sequence length expected by trained preprocessing."""
        return {
            "window": window,
            "datasets": [
                {
                    "id": name, "label": name.upper(),
                    "channels": [channel for channel, _role in CHANNELS[name]],
                    "has_rul": bool(meta.get("datasets", {}).get(name, {}).get("has_rul", False)),
                }
                for name in sorted(norms)
            ],
        }

    @app.get("/model-info")
    def model_info():
        return {
            "name": "NADiP", "version": app.version, "model_file": model_label,
            "runtime": runtime, "model_scope": model_scope,
            "xgboost_ensemble_included": xgboost_included,
            "preprocessing": "causal forward-fill, source-fitted IQR clipping, source-fitted z-score, dataset channel mapping",
            "window": window, "datasets": sorted(norms),
            "research_status": "research_prototype", "field_validated_in_nigeria": False,
        }

    @app.post("/predict")
    def predict(req: PredictRequest):
        if req.dataset not in norms:
            raise HTTPException(422, f"unknown or unfitted dataset '{req.dataset}' (known: {sorted(norms)})")
        if req.offline:
            hit = from_cache(req.asset_id)
            if hit is None:
                raise HTTPException(503, "offline and no cached prediction younger than the cache limit")
            return hit
        try:
            try:
                raw = np.array(
                    [[np.nan if value is None else value for value in row] for row in req.window],
                    dtype=np.float64,
                )
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"window must be a rectangular numeric matrix: {exc}") from exc
            n_channels = len(CHANNELS[req.dataset])
            if raw.ndim != 2 or raw.shape[1] != n_channels or raw.shape[0] != window:
                raise HTTPException(422, f"window must be {window} x {n_channels} for dataset '{req.dataset}', got {list(raw.shape)}")
            norm = norms[req.dataset]
            z = norm.transform(norm.clip(_ffill(raw)))
            if masks_missing(meta["normalizers"][req.dataset]):
                observed = np.where(np.abs(raw) > np.finfo(np.float32).max, np.nan, raw)
                z = np.where(never_observed_mask(observed), 0.0, z).astype(np.float32)
            x = to_unified(req.dataset, z[None]).astype(np.float32)

            neural_probability = None
            if runtime == "full":
                import torch
                from ..data.schema import DATASET_ID
                output = trained.predict(torch.from_numpy(x), np.asarray([DATASET_ID[req.dataset]], dtype=np.int64))
                probability = float(output["fail_prob"][0])
                neural_probability = float(output.get("transformer_fail_prob", output["fail_prob"])[0])
                rul_raw = float(output["rul"][0])
            else:
                rul_output, probability_output = sess.run(None, {"window": x})
                probability = float(probability_output[0])
                rul_raw = float(rul_output[0])

            rul_available = bool(meta.get("datasets", {}).get(req.dataset, {}).get("has_rul", False))
            rul_value = rul_raw if rul_available else None
            missing_fraction = float(
                ((~np.isfinite(raw)) | (np.abs(raw) > np.finfo(np.float32).max)).mean()
            )
            quality = (
                "insufficient" if missing_fraction >= max_missing
                else "degraded" if missing_fraction >= degraded_missing
                else "ok"
            )
            pred = {
                "rul_cycles": rul_value, "rul_available": rul_available,
                "fault_probability": probability, "neural_fault_probability": neural_probability,
                "alert": tier(rul_value, probability) if quality != "insufficient" else "unknown",
                "source": "cloud", "missing_fraction": missing_fraction, "data_quality": quality,
                "model_scope": model_scope, "xgboost_ensemble_included": xgboost_included,
            }
        except HTTPException:
            raise
        except Exception as exc:
            hit = from_cache(req.asset_id)
            if hit is None:
                raise HTTPException(503, f"inference failed and nothing cached: {type(exc).__name__}: {exc}") from exc
            return hit
        cache[req.asset_id] = {"ts": time.time(), "pred": pred}
        cache.move_to_end(req.asset_id)
        while len(cache) > 10_000:
            cache.popitem(last=False)
        return pred

    @app.post("/feedback")
    def feedback(fb: FeedbackRequest):
        buffer_path.parent.mkdir(parents=True, exist_ok=True)
        with open(buffer_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({**fb.model_dump(), "ts": time.time()}) + "\n")
        with open(buffer_path, encoding="utf-8") as stream:
            count = sum(1 for _ in stream)
        return {"buffered": count}

    return app

"""FastAPI inference service for the NADiP neural prognostics component.

The ONNX artifact is exported from a trained full_nadip checkpoint. The ONNX
serving graph contains the transformer + Weibull neural component; the
stage-5 XGBoost ensemble is not included in this ONNX artifact and is disclosed
by /model-info. It must not be described as full-ensemble inference.

Run:
  NADIP_MODEL=models/nadip.onnx NADIP_META=models/corpus_meta.json \
    uvicorn --factory src.serving.app:create_app --host 0.0.0.0 --port 8000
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
from ..data.schema import CHANNELS, N_CHANNELS, to_unified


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
) -> FastAPI:
    import onnxruntime as ort

    model_path = model_path or os.environ.get("NADIP_MODEL", "models/nadip.onnx")
    meta_path = meta_path or os.environ.get("NADIP_META", "models/corpus_meta.json")
    thr = float(threshold if threshold is not None else os.environ.get("NADIP_THRESHOLD", 0.5))
    cache_hours = float(os.environ.get("NADIP_CACHE_HOURS", 72))
    buffer_path = Path(os.environ.get("NADIP_FEEDBACK_BUFFER", "feedback_buffer.jsonl"))
    critical_rul = float(os.environ.get("NADIP_CRITICAL_RUL", 30))
    early_rul = float(os.environ.get("NADIP_EARLY_RUL", 70))
    max_missing = float(os.environ.get("NADIP_MAX_MISSING", 0.8))
    degraded_missing = float(os.environ.get("NADIP_DEGRADED_MISSING", 0.3))

    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"NADiP ONNX model not found at {model_path}. Run scripts/export_serving_model.py first."
        )
    if not Path(meta_path).is_file():
        raise FileNotFoundError(
            f"NADiP corpus metadata not found at {meta_path}. Export it with the serving model."
        )
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if any(is_centred(v) for v in meta["normalizers"].values()):
        raise ValueError("window_centred corpora are a sensitivity analysis and are not supported for serving")
    norms = {k: Normalizer.from_dict(v) for k, v in meta["normalizers"].items()}
    window = int(meta["window"])
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    cache: "OrderedDict[str, dict]" = OrderedDict()

    app = FastAPI(
        title="NADiP Predictive Maintenance API",
        description="Research prototype for sensor-window prognostics and fault-risk estimation.",
        version="1.1.0",
    )
    origins = [v.strip() for v in os.environ.get(
        "NADIP_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if v.strip()]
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
            "status": "ok",
            "model": Path(model_path).name,
            "model_scope": "transformer_weibull_neural_component_only",
            "xgboost_ensemble_included": False,
            "window": window,
            "n_channels": N_CHANNELS,
            "cache_entries": len(cache),
            "cache_limit_hours": cache_hours,
            "datasets": sorted(norms),
            "rul_datasets": sorted(
                k for k, value in meta.get("datasets", {}).items() if value.get("has_rul", False)
            ),
        }

    @app.get("/schema")
    def schema():
        """Return the exact channel order and window length expected by the trained preprocessing pipeline."""
        return {
            "window": window,
            "datasets": [
                {
                    "id": name,
                    "label": name.upper(),
                    "channels": [channel for channel, _role in CHANNELS[name]],
                    "has_rul": bool(meta.get("datasets", {}).get(name, {}).get("has_rul", False)),
                }
                for name in sorted(norms)
            ],
        }

    @app.get("/model-info")
    def model_info():
        return {
            "name": "NADiP",
            "version": app.version,
            "model_file": Path(model_path).name,
            "model_scope": "transformer_weibull_neural_component_only",
            "xgboost_ensemble_included": False,
            "preprocessing": "causal forward-fill, source-fitted IQR clipping, source-fitted z-score, dataset channel mapping",
            "window": window,
            "datasets": sorted(norms),
            "research_status": "research_prototype",
            "field_validated_in_nigeria": False,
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
                raise HTTPException(
                    422,
                    f"window must be {window} x {n_channels} for dataset '{req.dataset}', got {list(raw.shape)}",
                )
            norm = norms[req.dataset]
            z = norm.transform(norm.clip(_ffill(raw)))
            if masks_missing(meta["normalizers"][req.dataset]):
                observed = np.where(np.abs(raw) > np.finfo(np.float32).max, np.nan, raw)
                z = np.where(never_observed_mask(observed), 0.0, z).astype(np.float32)
            x = to_unified(req.dataset, z[None]).astype(np.float32)
            rul, probability = sess.run(None, {"window": x})
            rul_available = bool(meta.get("datasets", {}).get(req.dataset, {}).get("has_rul", False))
            rul_value = float(rul[0]) if rul_available else None
            missing_fraction = float(
                ((~np.isfinite(raw)) | (np.abs(raw) > np.finfo(np.float32).max)).mean()
            )
            quality = (
                "insufficient" if missing_fraction >= max_missing
                else "degraded" if missing_fraction >= degraded_missing
                else "ok"
            )
            pred = {
                "rul_cycles": rul_value,
                "rul_available": rul_available,
                "fault_probability": float(probability[0]),
                "alert": tier(rul_value, float(probability[0])) if quality != "insufficient" else "unknown",
                "source": "cloud",
                "missing_fraction": missing_fraction,
                "data_quality": quality,
                "model_scope": "transformer_weibull_neural_component_only",
                "xgboost_ensemble_included": False,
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
        with open(buffer_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**fb.model_dump(), "ts": time.time()}) + "\n")
        with open(buffer_path, encoding="utf-8") as f:
            count = sum(1 for _ in f)
        return {"buffered": count}

    return app

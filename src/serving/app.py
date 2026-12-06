"""FastAPI inference service around the exported ONNX model.

    NADIP_MODEL=models/nadip.onnx NADIP_META=data/processed/corpus_meta.json \
        uvicorn --factory src.serving.app:create_app --port 8000

Endpoints
  GET  /health    liveness + model/caches state (used by the Docker healthcheck)
  POST /predict   raw sensor window -> fault probability and three-tier alert; RUL is returned only for datasets with RUL labels.
                  The window is preprocessed exactly as in training: forward-fill, source-fitted IQR clip, z-score.
                  With "offline": true (simulated link loss) or if inference fails, the last cached prediction for
                  the asset is returned with source="edge_cache" while it is younger than the cache limit (72 h).
  POST /feedback  post-maintenance outcome appended to a JSONL buffer for the buffered batch update of Fig. 3.7.
                  Retraining itself is offline (src/evaluation/deployment.py: EWC update); this service never
                  retrains in place.

The alert thresholds are deployment settings, not results: red = fault probability >= threshold or RUL <= critical_rul;
amber = fault probability >= threshold / 2 or RUL <= early_degradation_rul; otherwise green.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..data.loaders import never_observed_mask
from ..data.preprocess import Normalizer
from ..data.representation import is_centred, masks_missing
from ..data.schema import CHANNELS, DATASETS, OFFSETS, N_CHANNELS, to_unified


class PredictRequest(BaseModel):
    asset_id: str
    dataset: str = Field(description="dataset present in the trained corpus metadata")
    window: List[List[Optional[float]]] = Field(description="T x C_dataset raw sensor values (null = missing), schema channel order")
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


def create_app(model_path: Optional[str] = None, meta_path: Optional[str] = None, threshold: Optional[float] = None) -> FastAPI:
    import onnxruntime as ort
    model_path = model_path or os.environ.get("NADIP_MODEL", "models/nadip.onnx")
    meta_path = meta_path or os.environ.get("NADIP_META", "data/processed/corpus_meta.json")
    thr = float(threshold if threshold is not None else os.environ.get("NADIP_THRESHOLD", 0.5))
    cache_hours = float(os.environ.get("NADIP_CACHE_HOURS", 72))
    buffer_path = Path(os.environ.get("NADIP_FEEDBACK_BUFFER", "feedback_buffer.jsonl"))
    critical_rul = float(os.environ.get("NADIP_CRITICAL_RUL", 30))
    early_rul = float(os.environ.get("NADIP_EARLY_RUL", 70))
    max_missing = float(os.environ.get("NADIP_MAX_MISSING", 0.8))      # at or above: no alert is issued
    degraded_missing = float(os.environ.get("NADIP_DEGRADED_MISSING", 0.3))

    meta = json.load(open(meta_path))
    if any(is_centred(v) for v in meta["normalizers"].values()):
        raise ValueError("window_centred corpora are a sensitivity analysis and are not supported for serving")
    norms = {k: Normalizer.from_dict(v) for k, v in meta["normalizers"].items()}
    window = int(meta["window"])
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    cache: "OrderedDict[str, dict]" = OrderedDict()

    app = FastAPI(title="NADIP inference service", version="1.0")

    def tier(rul: Optional[float], p: float) -> str:
        if p >= thr or (rul is not None and rul <= critical_rul):
            return "red"
        if p >= thr / 2 or (rul is not None and rul <= early_rul):
            return "amber"
        return "green"

    def from_cache(asset: str) -> Optional[dict]:
        e = cache.get(asset)
        if e is None:
            return None
        age_h = (time.time() - e["ts"]) / 3600.0
        if age_h > cache_hours:
            return None
        return {**e["pred"], "source": "edge_cache", "age_hours": age_h}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": Path(model_path).name, "window": window, "n_channels": N_CHANNELS,
                "cache_entries": len(cache), "cache_limit_hours": cache_hours, "datasets": sorted(norms),
                "rul_datasets": sorted(k for k, v in meta.get("datasets", {}).items() if v.get("has_rul", False))}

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
            raw = np.array([[np.nan if v is None else v for v in row] for row in req.window], dtype=np.float64)
            n_ch = len(CHANNELS[req.dataset])
            if raw.ndim != 2 or raw.shape[1] != n_ch or raw.shape[0] != window:
                raise HTTPException(422, f"window must be {window} x {n_ch} for dataset '{req.dataset}', got {list(raw.shape)}")
            norm = norms[req.dataset]
            z = norm.transform(norm.clip(_ffill(raw)))
            if masks_missing(meta["normalizers"][req.dataset]):
                z = np.where(never_observed_mask(np.where(np.abs(raw) > np.finfo(np.float32).max, np.nan, raw)),
                             0.0, z).astype(np.float32)
            x = to_unified(req.dataset, z[None]).astype(np.float32)
            rul, p = sess.run(None, {"window": x})
            rul_available = bool(meta.get("datasets", {}).get(req.dataset, {}).get("has_rul", False))
            rul_value = float(rul[0]) if rul_available else None
            pred = {"rul_cycles": rul_value, "rul_available": rul_available,
                    "fault_probability": float(p[0]), "alert": tier(rul_value, float(p[0])),
                    "source": "cloud", "missing_fraction": float(((~np.isfinite(raw)) | (np.abs(raw) > np.finfo(np.float32).max)).mean())}
            quality = ("insufficient" if pred["missing_fraction"] >= max_missing
                       else "degraded" if pred["missing_fraction"] >= degraded_missing else "ok")
            pred["data_quality"] = quality
            if quality == "insufficient":                        # a mostly-empty window must never read as "healthy"
                pred["alert"] = "unknown"
        except HTTPException:
            raise
        except Exception as e:                                   # inference failure -> edge-cache fallback
            hit = from_cache(req.asset_id)
            if hit is None:
                raise HTTPException(503, f"inference failed and nothing cached: {e}")
            return hit
        cache[req.asset_id] = {"ts": time.time(), "pred": pred}
        cache.move_to_end(req.asset_id)
        while len(cache) > 10_000:
            cache.popitem(last=False)
        return pred

    @app.post("/feedback")
    def feedback(fb: FeedbackRequest):
        buffer_path.parent.mkdir(parents=True, exist_ok=True)
        with open(buffer_path, "a") as f:
            f.write(json.dumps({**fb.model_dump(), "ts": time.time()}) + "\n")
        n = sum(1 for _ in open(buffer_path))
        return {"buffered": n}

    return app

#!/usr/bin/env python
"""Export a trained NADiP checkpoint into the inference bundle used by the API.

Example:
  python scripts/export_serving_model.py \
    --config configs/mac_cpu_experiment.yaml --seed 42 \
    --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed \
    --output-dir models

The ONNX graph is the transformer + Weibull neural component. Stage-5 XGBoost
is loaded and verified as part of checkpoint resolution, but is not embedded
in the ONNX graph; model_manifest.json records this boundary explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.pipeline import get_bundle
from src.evaluation.cpu_benchmark import load_trained_for_inference
from src.evaluation.deployment import export_onnx, onnx_parity


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", default="full_nadip")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    bundle, meta = get_bundle(cfg)
    trained = load_trained_for_inference(cfg, bundle, meta, args.seed, args.variant)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(cfg["_root"]) / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "nadip.onnx"
    export_onnx(trained, model_path, bundle.T, bundle.C)
    parity_rows = min(64, len(bundle.X))
    parity = onnx_parity(trained, model_path, bundle.X[:parity_rows])
    if parity["max_abs_diff_rul"] >= 1e-3 or parity["max_abs_diff_fail"] >= 1e-4:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX parity check failed; model was not accepted: {parity}")

    source_meta = resolve_path(cfg, "processed_dir") / "corpus_meta.json"
    if not source_meta.is_file():
        model_path.unlink(missing_ok=True)
        raise FileNotFoundError(f"Corpus metadata not found: {source_meta}")
    meta_path = output_dir / "corpus_meta.json"
    shutil.copy2(source_meta, meta_path)

    manifest = {
        "model_name": "NADiP",
        "variant": args.variant,
        "seed": int(args.seed),
        "format": "ONNX",
        "model_file": model_path.name,
        "metadata_file": meta_path.name,
        "window": int(bundle.T),
        "unified_channels": int(bundle.C),
        "datasets": sorted(meta.get("normalizers", {}).keys()),
        "corpus_fingerprint": meta.get("fingerprint"),
        "model_scope": "transformer_weibull_neural_component_only",
        "xgboost_ensemble_included": False,
        "xgboost_checkpoint_loaded_and_verified": bool(trained.xgb is not None),
        "parity": parity,
        "parity_rows": int(parity_rows),
        "model_sha256": sha256(model_path),
        "metadata_sha256": sha256(meta_path),
        "research_status": "research_prototype",
        "field_validated_in_nigeria": False,
        "warning": (
            "The ONNX endpoint serves the transformer-Weibull neural component only. "
            "It does not include the stage-5 XGBoost ensemble and is not a field-validated production system."
        ),
    }
    manifest_path = output_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "exported",
        "model": str(model_path),
        "metadata": str(meta_path),
        "manifest": str(manifest_path),
        "parity": parity,
        "model_scope": manifest["model_scope"],
        "xgboost_ensemble_included": False,
    }, indent=2))


if __name__ == "__main__":
    main()

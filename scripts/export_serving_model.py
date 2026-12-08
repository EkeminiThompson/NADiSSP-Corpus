#!/usr/bin/env python
"""Export an existing NADiP checkpoint directory as a self-contained API bundle.

Default uses the committed, provenance-bearing seed-42 full_nadip run. No
raw/processed dataset is needed: run_metadata.json contains the fitted
normalisers and exact model configuration used by that checkpoint.

Example:
  python scripts/export_serving_model.py
  python scripts/export_serving_model.py --run-dir checkpoints/.../seed43/<config-id> --seed 43

The ONNX graph is the transformer + Weibull neural component. Stage-5 XGBoost
is loaded and verified but is not embedded in this ONNX graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import torch

import _boot  # noqa: F401
from src.data.schema import N_CHANNELS
from src.evaluation.deployment import export_onnx, onnx_parity
from src.models.nadip import NADIP
from src.training.runner import Trained
from src.training.variants import VARIANTS

DEFAULT_RUN_DIR = "checkpoints/nadip_mac_cpu_multiseed/full_nadip/seed42/8feca1f4694f1847"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", default="full_nadip")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    run_meta_path = run_dir / "run_metadata.json"
    neural_path = run_dir / "stage4_weibull.pt"
    xgb_path = run_dir / "stage5_xgb.joblib"
    for required in (run_meta_path, neural_path, xgb_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required trained-run artefact is missing: {required}")

    run = json.loads(run_meta_path.read_text(encoding="utf-8"))
    if int(run.get("seed", -1)) != args.seed or run.get("variant") != args.variant:
        raise ValueError(
            f"Run metadata identifies variant={run.get('variant')} seed={run.get('seed')}; "
            f"requested variant={args.variant} seed={args.seed}."
        )
    cfg, meta = run["config"], run["corpus_meta"]
    n_channels, window = int(meta.get("n_channels", N_CHANNELS)), int(meta["window"])
    if n_channels != N_CHANNELS:
        raise ValueError(f"Checkpoint schema expects {n_channels} channels; current code schema has {N_CHANNELS}.")

    variant_spec = VARIANTS[args.variant]
    model = NADIP(n_channels=n_channels, mcfg=cfg["model"], rul_scale=float(cfg["data"]["rul_cap"]))
    checkpoint = torch.load(neural_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    xgb_models = joblib.load(xgb_path)
    trained = Trained(variant=variant_spec, seed=args.seed, model=model, xgb=xgb_models)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "nadip.onnx"
    export_onnx(trained, model_path, window, n_channels)

    # Deterministic parity probes; these are graph-equivalence checks, not model-accuracy tests.
    probe = torch.randn(8, window, n_channels, generator=torch.Generator(device="cpu").manual_seed(20261208))
    parity = onnx_parity(trained, model_path, probe)
    if parity["max_abs_diff_rul"] >= 1e-3 or parity["max_abs_diff_fail"] >= 1e-4:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX parity check failed; model was not accepted: {parity}")

    # Smoke-test the complete native inference path, including stage-five XGBoost.
    import numpy as np
    dataset_ids = np.zeros(len(probe), dtype=np.int64)
    native_output = trained.predict(probe, dataset_ids)
    native_probability = np.asarray(native_output["fail_prob"])
    native_rul = np.asarray(native_output["rul"])
    native_ok = (
        np.isfinite(native_probability).all()
        and np.isfinite(native_rul).all()
        and ((native_probability >= 0.0) & (native_probability <= 1.0)).all()
    )
    if not native_ok:
        model_path.unlink(missing_ok=True)
        raise RuntimeError("Full native neural + XGBoost inference smoke test produced invalid outputs.")

    # Copy the complete checkpoint bundle for the full PyTorch + XGBoost API runtime.
    shutil.copy2(run_meta_path, output_dir / "run_metadata.json")
    shutil.copy2(neural_path, output_dir / "stage4_weibull.pt")
    shutil.copy2(xgb_path, output_dir / "stage5_xgb.joblib")

    meta_path = output_dir / "corpus_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "model_name": "NADiP",
        "variant": args.variant,
        "seed": int(args.seed),
        "source_run_directory": str(run_dir.relative_to(root)) if run_dir.is_relative_to(root) else str(run_dir),
        "source_git_commit": run.get("git_commit"),
        "protocol_version": run.get("protocol_version"),
        "format": "ONNX auxiliary graph + PyTorch/XGBoost native checkpoint bundle",
        "model_file": model_path.name,
        "metadata_file": meta_path.name,
        "window": window,
        "unified_channels": n_channels,
        "datasets": sorted(meta.get("normalizers", {}).keys()),
        "corpus_fingerprint": meta.get("fingerprint"),
        "model_scope": "full_nadip_checkpoint_bundle_for_native_runtime",
        "native_runtime_xgboost_ensemble_included": True,
        "onnx_scope": "transformer_weibull_neural_component_only",
        "onnx_xgboost_ensemble_included": False,
        "xgboost_checkpoint_loaded_and_verified": True,
        "parity": parity,
        "parity_rows": int(len(probe)),
        "native_inference_smoke_test": {"status": "passed", "rows": int(len(probe)), "xgboost_included": True},
        "model_sha256": sha256(model_path),
        "metadata_sha256": sha256(meta_path),
        "run_metadata_sha256": sha256(output_dir / "run_metadata.json"),
        "stage4_checkpoint_sha256": sha256(output_dir / "stage4_weibull.pt"),
        "stage5_xgboost_sha256": sha256(output_dir / "stage5_xgb.joblib"),
        "research_status": "research_prototype",
        "field_validated_in_nigeria": False,
        "warning": "The native full runtime uses both stage-4 neural weights and stage-5 XGBoost. The auxiliary ONNX graph contains only the transformer-Weibull neural component. Neither path is field-validated in Nigeria.",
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
        "xgboost_ensemble_included": True,
        "onnx_model_scope": manifest["onnx_scope"],
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Automated readiness audit for Objective 2 (NADiP framework).

This script audits implementation/configuration evidence and optionally runs the
full test suite. It deliberately does NOT launch the 140-run experiment
matrices, change model architecture, or claim that an unimplemented scientific
component exists.

Usage:
    python scripts/objective2_readiness.py
    python scripts/objective2_readiness.py --skip-tests
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "xgboost": "xgboost",
    "yaml": "PyYAML",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "pytest": "pytest",
}
EXPECTED_VARIANTS = {
    "full_nadip", "source_pretrained_transformer", "source_only_xgboost",
    "source_only_transformer", "source_only_lstm", "grl_only",
    "simclr_only", "grl_weibull", "no_grl", "no_simclr",
    "no_weibull", "no_pretrain", "no_3w_espset", "no_xgb",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def inspect_repository(root: Path = ROOT) -> dict[str, Any]:
    model_path = root / "src/models/nadip.py"
    runner_path = root / "src/training/runner.py"
    variants_path = root / "src/training/variants.py"
    config_path = root / "configs/dissertation_full.yaml"
    model = read_text(model_path)
    runner = read_text(runner_path)
    variants_source = read_text(variants_path)
    config_source = read_text(config_path)

    checks = {
        "transformer_backbone": "class TimeSeriesTransformer" in model and "TransformerEncoder" in model,
        "masked_reconstruction_head": "reconstruction_head" in model and "def reconstruct" in model,
        "contrastive_objective": "def nt_xent_loss" in model and "stage2_simclr" in runner,
        "gradient_reversal": "class GradientReversal" in model and "GradientReversalFunction" in model,
        "binary_domain_discriminator": "domain_disc" in model and "domain_logit" in model,
        "dataset_domain_discriminator": "dataset_disc" in model and "dataset_domain_logit" in model,
        "weibull_survival_head": "class WeibullPHHead" in model and "def nll" in model,
        "checkpoint_integrity_and_resume": "_load_checkpoint" in runner and "_atomic_torch_save" in runner,
        "full_scale_config_present": config_path.is_file(),
        "variant_registry_present": "VARIANTS" in variants_source,
    }
    variant_names = sorted(name for name in EXPECTED_VARIANTS if f'Variant("{name}"' in variants_source or f'Variant(\'{name}\'' in variants_source or f'FULL = Variant("{name}"' in variants_source)
    checks["all_14_variants_declared"] = len(variant_names) == 14

    missing = [name for name, ok in checks.items() if not ok]
    asset_adapter_tokens = ("asset_adapter", "asset_embedding", "asset_conditioned", "asset_specific_adapter")
    dedicated_asset_adapter_detected = any(token in (model + runner).lower() for token in asset_adapter_tokens)

    return {
        "checks": checks,
        "missing_implementation_evidence": missing,
        "declared_variant_count_detected": len(variant_names),
        "dedicated_asset_adapter_detected": dedicated_asset_adapter_detected,
        "architecture_review": (
            "Dedicated asset-conditioned adapter code detected; inspect its implementation and tests."
            if dedicated_asset_adapter_detected else
            "No dedicated asset-conditioned adapter detected by this source audit. "
            "A research/design decision is required before adding one; dataset discrimination is not equivalent."
        ),
        "full_config": {
            "transformer_layers_12": "num_layers: 12" in config_source,
            "d_model_192": "d_model: 192" in config_source,
            "stage1_50_epochs": "epochs: 50" in config_source,
            "stage2_100_epochs": "epochs: 100" in config_source,
            "stage3_50_epochs": config_source.count("epochs: 50") >= 2,
            "stage4_20_epochs": "epochs: 20" in config_source,
        },
    }


def dependency_audit() -> dict[str, str]:
    return {
        package: ("available" if importlib.util.find_spec(module) else "missing")
        for module, package in REQUIRED_MODULES.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true", help="perform source/config audit without running pytest")
    args = parser.parse_args()

    audit = inspect_repository()
    dependencies = dependency_audit()
    missing_dependencies = [name for name, status in dependencies.items() if status == "missing"]

    test_result: dict[str, Any] = {"status": "skipped", "return_code": None, "output": ""}
    if not args.skip_tests:
        if missing_dependencies:
            test_result = {
                "status": "blocked_missing_dependencies",
                "return_code": None,
                "output": "Missing Python modules: " + ", ".join(missing_dependencies),
            }
        else:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=ROOT, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=False,
            )
            test_result = {
                "status": "passed" if proc.returncode == 0 else "failed",
                "return_code": proc.returncode,
                "output": proc.stdout,
            }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "implementation_audit": audit,
        "dependencies": dependencies,
        "test_suite": test_result,
        "experiment_policy": "No 140-run v7/v7c matrices were launched by this script.",
    }

    out_dir = ROOT / "results/objective2_readiness"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Objective 2 automated readiness report",
        "",
        f"- Generated (UTC): {report['generated_utc']}",
        f"- Python: {sys.version.split()[0]}",
        f"- Platform: {platform.platform()}",
        "",
        "## Source/configuration checks",
        "",
    ]
    lines.extend(f"- [{'x' if ok else ' '}] {name.replace('_', ' ')}" for name, ok in audit["checks"].items())
    lines += [
        "",
        f"- Declared variants detected: {audit['declared_variant_count_detected']}/14",
        f"- Dedicated asset adapter detected: {audit['dedicated_asset_adapter_detected']}",
        f"- Architecture review: {audit['architecture_review']}",
        "",
        "## Dependencies",
        "",
    ]
    lines.extend(f"- {name}: {status}" for name, status in dependencies.items())
    lines += [
        "",
        "## Full test suite",
        "",
        f"- Status: **{test_result['status']}**",
        f"- Return code: {test_result['return_code']}",
        "",
        "~~~text",
        test_result["output"].rstrip(),
        "~~~",
        "",
        "## Scope safeguard",
        "",
        report["experiment_policy"],
        "This report is a software-readiness audit, not evidence of predictive superiority or objective completion.",
        "",
    ]
    (out_dir / "latest.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {out_dir / 'latest.json'}")
    print(f"Saved: {out_dir / 'latest.md'}")

    if audit["missing_implementation_evidence"]:
        return 2
    if test_result["status"] in {"failed", "blocked_missing_dependencies"}:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

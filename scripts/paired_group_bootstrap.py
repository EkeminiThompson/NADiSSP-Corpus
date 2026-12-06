"""Paired group-cluster bootstrap: full NADIP versus source-only transformer."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Make the repository root importable when this file is run from scripts/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from src.config import add_common_args, load_config, resolve_path
from src.evaluation.metrics import validation_threshold
from src.pipeline import get_bundle
from src.protocol import PROTOCOL_VERSION
from src.training.runner import train_variant
from src.training.variants import VARIANTS


def metric_values(y, p, rul, rul_pred, has_rul, threshold):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    has_rul = np.asarray(has_rul, dtype=bool)

    ap = float("nan")
    f1 = float("nan")
    rmse = float("nan")

    if len(y) and np.unique(y).size == 2:
        ap = float(average_precision_score(y, p))
        f1 = float(f1_score(y, (p >= threshold).astype(int), zero_division=0))

    if has_rul.any():
        rmse = float(np.sqrt(np.mean(
            (np.asarray(rul)[has_rul] - np.asarray(rul_pred)[has_rul]) ** 2
        )))

    return {"auprc": ap, "f1": f1, "rul_rmse": rmse}


def paired_bootstrap(y, full, source, rul, has_rul, groups,
                     full_threshold, source_threshold, n_boot=2000, seed=42):
    """Resample identical whole groups for both models in every replicate."""
    y = np.asarray(y)
    rul = np.asarray(rul)
    has_rul = np.asarray(has_rul, dtype=bool)
    groups = np.asarray(groups).astype(str)
    n = len(y)
    arrays = {
        "rul": rul,
        "has_rul": has_rul,
        "groups": groups,
        "full.fail_prob": np.asarray(full["fail_prob"]),
        "full.rul": np.asarray(full["rul"]),
        "source.fail_prob": np.asarray(source["fail_prob"]),
        "source.rul": np.asarray(source["rul"]),
    }
    mismatched = {name: len(value) for name, value in arrays.items() if len(value) != n}
    if mismatched:
        raise ValueError(f"All bootstrap inputs must have {n} rows; mismatches: {mismatched}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1; got {n_boot}")
    if len(groups) == 0:
        raise ValueError("Paired group bootstrap requires at least one row.")
    unique = np.unique(groups)

    if len(unique) < 2:
        raise RuntimeError(
            f"Paired group bootstrap requires at least 2 groups; found {len(unique)}"
        )

    members = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)

    # Positive values favour full NADIP for all three outcomes.
    differences = {"auprc": [], "f1": [], "rul_rmse": []}

    for _ in range(n_boot):
        chosen = rng.integers(0, len(members), size=len(members))
        ix = np.concatenate([members[j] for j in chosen])

        fm = metric_values(
            y[ix], full["fail_prob"][ix], rul[ix], full["rul"][ix],
            has_rul[ix], full_threshold,
        )
        sm = metric_values(
            y[ix], source["fail_prob"][ix], rul[ix], source["rul"][ix],
            has_rul[ix], source_threshold,
        )

        for key in ("auprc", "f1"):
            if np.isfinite(fm[key]) and np.isfinite(sm[key]):
                differences[key].append(fm[key] - sm[key])

        if np.isfinite(fm["rul_rmse"]) and np.isfinite(sm["rul_rmse"]):
            differences["rul_rmse"].append(sm["rul_rmse"] - fm["rul_rmse"])

    result = {
        "method": "paired_percentile_group_cluster_bootstrap",
        "n_groups": int(len(unique)),
        "n_failure_positive_groups": int(sum(
            np.any(y[groups == group] == 1) for group in unique
        )),
        "n_boot_requested": int(n_boot),
        "direction": "positive differences favour full NADIP",
        "differences": {},
    }

    for key, values in differences.items():
        values = np.asarray(values, dtype=float)
        result["differences"][key] = {
            "valid_replicates": int(len(values)),
            "mean_difference": float(np.mean(values)) if len(values) else None,
            "ci95_low": float(np.quantile(values, 0.025)) if len(values) else None,
            "ci95_high": float(np.quantile(values, 0.975)) if len(values) else None,
        }

    return result


def _json_safe(value):
    """Convert NumPy scalars and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    if out_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; choose a new path: {out_dir}"
        )

    cfg = load_config(args.config, args.overrides)
    bundle, meta = get_bundle(cfg)
    ckpt_root = resolve_path(cfg, "checkpoint_dir")

    # Match train_variant() exactly: this identifier is the run/config directory,
    # not the corpus fingerprint.
    config_payload = json.dumps(
        {"protocol_version": PROTOCOL_VERSION, "config": cfg, "corpus_meta": meta},
        sort_keys=True, separators=(",", ":"), default=str,
    )
    checkpoint_config_id = hashlib.sha256(
        config_payload.encode("utf-8")
    ).hexdigest()[:16]
    corpus_fingerprint = meta.get("fingerprint")
    if not corpus_fingerprint:
        raise RuntimeError("Loaded corpus metadata has no fingerprint; refusing to report unverified provenance.")

    required = []
    run_metadata_paths = []
    for seed in args.seeds:
        full_root = ckpt_root / "full_nadip" / f"seed{seed}" / checkpoint_config_id
        source_root = (
            ckpt_root / "source_only_transformer" / f"seed{seed}" / checkpoint_config_id
        )
        required.extend([
            full_root / "stage1_industrial_pretrain.pt",
            full_root / "stage2_simclr.pt",
            full_root / "stage3_joint.pt",
            full_root / "stage4_weibull.pt",
            full_root / "stage5_xgb.joblib",
            source_root / "stage3_joint.pt",
        ])
        run_metadata_paths.extend([
            (full_root / "run_metadata.json", "full_nadip", seed),
            (source_root / "run_metadata.json", "source_only_transformer", seed),
        ])

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required checkpoint(s) missing. No training was started:\n"
            + "\n".join(missing)
        )

    # Refuse to load checkpoints whose recorded provenance does not match the
    # current corpus, config, variant, and seed.
    provenance_errors = []
    for path, expected_variant, expected_seed in run_metadata_paths:
        if not path.is_file():
            provenance_errors.append(f"{path}: missing run_metadata.json")
            continue
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            provenance_errors.append(f"{path}: unreadable metadata ({exc})")
            continue
        expected = {
            "variant": expected_variant,
            "seed": int(expected_seed),
            "config_id": checkpoint_config_id,
            "corpus_fingerprint": corpus_fingerprint,
        }
        mismatches = {
            key: {"expected": value, "found": saved.get(key)}
            for key, value in expected.items()
            if saved.get(key) != value
        }
        if mismatches:
            provenance_errors.append(f"{path}: {json.dumps(mismatches, sort_keys=True)}")
    if provenance_errors:
        raise RuntimeError(
            "Checkpoint provenance verification failed; no predictions were run:\n"
            + "\n".join(provenance_errors)
        )

    rows = bundle.idx("test", 1)
    if len(rows) == 0:
        raise RuntimeError("No target-domain test rows found.")

    y = bundle.fail[rows].numpy().astype(int)
    rul = bundle.rul[rows].numpy()
    has_rul = bundle.has_rul[rows].numpy().astype(bool)
    groups = np.asarray([
        f"{int(bundle.dataset[i])}:{bundle.group[i]}" for i in rows
    ], dtype=str)

    out_dir.mkdir(parents=True)
    report = {
        "analysis": "paired full-NADIP versus source-only target-test comparison",
        "seeds": list(args.seeds),
        "test_domain": "target",
        "n_test_rows": int(len(rows)),
        "n_test_groups": int(len(np.unique(groups))),
        "bootstrap_replicates_per_seed": int(args.bootstrap_reps),
        "threshold_protocol": "separate frozen source-validation threshold per model",
        "test_labels_used_for_threshold_selection": False,
        "checkpoint_retraining_requested": False,
        "corpus_fingerprint": corpus_fingerprint,
        "checkpoint_config_id": checkpoint_config_id,
        "checkpoint_provenance_verified": True,
        "per_seed": {},
    }

    for seed in args.seeds:
        print(f"[seed {seed}] loading existing checkpoints", flush=True)

        full = train_variant(
            cfg, bundle, meta, VARIANTS["full_nadip"], seed,
            ckpt_root=ckpt_root, force=False,
        )
        source = train_variant(
            cfg, bundle, meta, VARIANTS["source_only_transformer"], seed,
            ckpt_root=ckpt_root, force=False,
        )

        full_threshold = validation_threshold(
            full, bundle, source_only=True
        )
        source_threshold = validation_threshold(
            source, bundle, source_only=True
        )

        print(f"[seed {seed}] predicting identical target test rows", flush=True)
        full_pred = full.predict(bundle.X[rows], bundle.dataset[rows])
        source_pred = source.predict(bundle.X[rows], bundle.dataset[rows])

        full_point = metric_values(
            y, full_pred["fail_prob"], rul, full_pred["rul"],
            has_rul, full_threshold,
        )
        source_point = metric_values(
            y, source_pred["fail_prob"], rul, source_pred["rul"],
            has_rul, source_threshold,
        )

        paired = paired_bootstrap(
            y, full_pred, source_pred, rul, has_rul, groups,
            full_threshold, source_threshold,
            n_boot=args.bootstrap_reps,
            seed=seed + 10000,
        )

        np.savez_compressed(
            out_dir / f"paired_test_predictions_seed{seed}.npz",
            rows=rows,
            groups=groups,
            dataset=bundle.dataset[rows],
            y_fail=y,
            rul_true=rul,
            has_rul=has_rul,
            full_fail_prob=full_pred["fail_prob"],
            source_fail_prob=source_pred["fail_prob"],
            full_rul=full_pred["rul"],
            source_rul=source_pred["rul"],
            full_threshold=np.asarray(full_threshold),
            source_threshold=np.asarray(source_threshold),
        )

        report["per_seed"][str(seed)] = {
            "n_rows": int(len(rows)),
            "n_groups": int(len(np.unique(groups))),
            "full_nadip_threshold": float(full_threshold),
            "source_only_threshold": float(source_threshold),
            "full_nadip_point_metrics": full_point,
            "source_only_point_metrics": source_point,
            "paired_group_bootstrap": paired,
        }

        print(
            f"[seed {seed}] full AUPRC={full_point['auprc']:.4f}; "
            f"source AUPRC={source_point['auprc']:.4f}; "
            f"paired AUPRC difference="
            f"{paired['differences']['auprc']['mean_difference']}",
            flush=True,
        )

    report_path = out_dir / "paired_group_bootstrap.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"wrote": str(report_path), "seeds": args.seeds}, indent=2))


if __name__ == "__main__":
    main()

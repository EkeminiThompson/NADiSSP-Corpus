#!/usr/bin/env python
"""Audit a built corpus for leakage, label, split and metadata invariants."""
import argparse
import json
from pathlib import Path

import numpy as np

import _boot  # noqa: F401
from src.data.schema import DATASETS, STRESSORS


def audit_corpus(processed_dir: Path):
    processed_dir = Path(processed_dir)
    npz_path = processed_dir / "corpus.npz"
    meta_path = processed_dir / "corpus_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Expected both {npz_path} and {meta_path}; build the candidate corpus first."
        )
    meta = json.loads(meta_path.read_text())
    with np.load(npz_path, allow_pickle=True) as z:
        arrays = {key: z[key] for key in z.files}

    required = {
        "X", "rul", "fail", "event", "has_rul", "survival_event", "domain",
        "split", "dataset", "label_avail", "n_gaps", "flags", "group", "base",
    }
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f"Corpus is missing required arrays: {missing}")

    X = arrays["X"]
    rul = arrays["rul"]
    has_rul = arrays["has_rul"].astype(bool)
    survival = arrays["survival_event"]
    domain = arrays["domain"].astype(int)
    split = arrays["split"].astype(int)
    dataset = arrays["dataset"].astype(int)
    label_avail = arrays["label_avail"].astype(bool)
    group = arrays["group"].astype(str)
    base = arrays["base"].astype(int)
    fail = arrays["fail"].astype(int)
    event = arrays["event"].astype(int)
    flags = arrays["flags"]

    n = len(X)
    errors, warnings = [], []
    if int(meta.get("n_total", n)) != n:
        errors.append("corpus_meta n_total does not match corpus.npz row count")
    if int(meta.get("n_source", np.sum(domain == 0))) != int(np.sum(domain == 0)):
        errors.append("corpus_meta n_source does not match corpus.npz")
    if int(meta.get("n_target", np.sum(domain == 1))) != int(np.sum(domain == 1)):
        errors.append("corpus_meta n_target does not match corpus.npz")
    if X.ndim != 3:
        errors.append(f"X must be rank-3, got shape {X.shape}")
    if not np.isfinite(X).all():
        errors.append(f"X contains {int((~np.isfinite(X)).sum())} non-finite values")
    if not set(np.unique(domain)).issubset({0, 1}):
        errors.append("domain contains values outside {0,1}")
    if not set(np.unique(split)).issubset({0, 1, 2}):
        errors.append("split contains values outside {0,1,2}")
    if not set(np.unique(survival)).issubset({0, 1, False, True}):
        errors.append("survival_event is not binary")
    if np.any((survival > 0) & ~has_rul):
        errors.append("survival_event=1 occurs on a row without RUL")
    if np.any(has_rul & ~np.isfinite(rul)):
        errors.append("has_rul is true where RUL is non-finite")
    if np.any(~has_rul & np.isfinite(rul)):
        errors.append("RUL is finite where has_rul is false")
    if np.any((domain == 0) & (base != -1)):
        errors.append("source rows must have base=-1")

    # A target row must point to its exact source parent and inherit its group and split.
    target_rows = np.flatnonzero(domain == 1)
    if len(target_rows):
        target_base = base[target_rows]
        in_range = (target_base >= 0) & (target_base < n)
        if not in_range.all():
            errors.append(f"{int((~in_range).sum())} target rows have invalid source-parent indices")
        else:
            if np.any(domain[target_base] != 0):
                errors.append("target base mapping points to a non-source row")
            if np.any(dataset[target_base] != dataset[target_rows]):
                errors.append("target/source parent dataset mismatch")
            if np.any(group[target_base] != group[target_rows]):
                errors.append("target/source parent group mismatch")
            if np.any(split[target_base] != split[target_rows]):
                errors.append("target/source parent split mismatch")

    # The same physical well/engine/simulation must never cross splits.
    group_splits = {}
    for d, g, s in zip(dataset, group, split):
        group_splits.setdefault((int(d), str(g)), set()).add(int(s))
    leaking_groups = [
        {"dataset": DATASETS[d], "group": g, "splits": sorted(v)}
        for (d, g), v in group_splits.items() if len(v) > 1
    ]
    if leaking_groups:
        errors.append(f"{len(leaking_groups)} dataset/group identities occur in multiple splits")

    if not label_avail[domain == 0].all():
        errors.append("some source rows are marked as unavailable labels")
    target_label_fraction = (
        float(label_avail[domain == 1].mean()) if np.any(domain == 1) else float("nan")
    )
    if np.any(domain == 1) and abs(
        target_label_fraction - float(meta.get("target_label_fraction", target_label_fraction))
    ) > 0.10:
        warnings.append("realised target label availability differs from the configured fraction by >10 percentage points")

    per_dataset = {}
    for d_idx, name in enumerate(DATASETS):
        rows = dataset == d_idx
        if not rows.any():
            continue
        source_rows = rows & (domain == 0)
        target_rows_for_dataset = rows & (domain == 1)
        target_parent_ids = base[target_rows_for_dataset]
        valid_dataset_parents = target_parent_ids[(target_parent_ids >= 0) & (target_parent_ids < n)]
        per_dataset[name] = {
            "n_rows": int(rows.sum()),
            "source_rows": int(np.sum(rows & (domain == 0))),
            "target_rows": int(np.sum(rows & (domain == 1))),
            "groups_total": int(len(np.unique(group[rows]))),
            "groups_by_split": {
                label: int(len(np.unique(group[rows & (split == split_id)])))
                for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
            },
            "rows_by_split": {
                label: int(np.sum(rows & (split == split_id)))
                for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
            },
            "failure_prevalence": float(fail[rows].mean()),
            "failure_prevalence_by_split": {
                label: float(fail[rows & (split == split_id)].mean())
                if np.any(rows & (split == split_id)) else None
                for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
            },
            "source_failure_prevalence": float(fail[source_rows].mean()) if source_rows.any() else None,
            "source_failure_prevalence_by_split": {
                label: float(fail[source_rows & (split == split_id)].mean())
                if np.any(source_rows & (split == split_id)) else None
                for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
            },
            "target_labelled_failure_prevalence_by_split": {
                label: float(fail[target_rows_for_dataset & label_avail & (split == split_id)].mean())
                if np.any(target_rows_for_dataset & label_avail & (split == split_id)) else None
                for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
            },
            "target_unique_parent_count": int(len(np.unique(valid_dataset_parents))),
            "target_parent_reuse_count": int(len(target_parent_ids) - len(np.unique(valid_dataset_parents))),
            "target_max_views_per_parent": int(np.bincount(valid_dataset_parents).max()) if len(valid_dataset_parents) else 0,
            "n_with_rul": int(np.sum(rows & has_rul)),
            "n_survival_events": int(np.sum(rows & (survival > 0))),
            "event_group_coverage": meta.get("datasets", {}).get(name, {}).get("split_event_group_counts", {}),
            "provenance_group_coverage": meta.get("datasets", {}).get(name, {}).get("split_provenance_group_counts", {}),
            "raw_missing_fraction_by_channel": meta.get("datasets", {}).get(name, {}).get("raw_missing_fraction_by_channel", {}),
            "real_fraction_source": meta.get("datasets", {}).get(name, {}).get("real_fraction_source"),
        }

    split_counts = {
        label: int(np.sum(split == split_id))
        for split_id, label in ((0, "train"), (1, "validation"), (2, "test"))
    }
    target_flags = flags[domain == 1]
    stressor_rates = {
        name: float(target_flags[:, i].mean())
        if target_flags.ndim == 2 and target_flags.shape[1] > i and len(target_flags) else None
        for i, name in enumerate(STRESSORS)
    }
    if meta.get("shortfalls"):
        warnings.extend(meta["shortfalls"])
    if meta.get("prevalence_outside_8_20pct"):
        warnings.append("training failure prevalence outside configured 8-20% audit band: "
                        + ", ".join(meta["prevalence_outside_8_20pct"]))

    valid_global_parents = base[target_rows][(base[target_rows] >= 0) & (base[target_rows] < n)]
    report = {
        "status": "PASS" if not errors else "FAIL",
        "processed_dir": str(processed_dir),
        "n_total": int(n),
        "X_shape": list(X.shape),
        "X_dtype": str(X.dtype),
        "n_source": int(np.sum(domain == 0)),
        "n_target": int(np.sum(domain == 1)),
        "split_counts": split_counts,
        "missing_datasets": meta.get("missing_datasets", {}),
        "shortfalls": meta.get("shortfalls", []),
        "target_label_fraction_configured": meta.get("target_label_fraction"),
        "target_label_fraction_realised": target_label_fraction,
        "group_leakage_count": len(leaking_groups),
        "target_parent_mapping": {
            "n_target": int(len(target_rows)),
            "n_valid_parent_indices": int(np.sum((base[target_rows] >= 0) & (base[target_rows] < n))),
            "n_unique_source_parents": int(len(np.unique(valid_global_parents))),
            "n_reused_parent_views": int(len(target_rows) - len(np.unique(valid_global_parents))),
            "max_views_per_source_parent": int(np.bincount(valid_global_parents).max()) if len(valid_global_parents) else 0,
        },
        "survival": {
            "n_with_rul": int(has_rul.sum()),
            "n_events": int(np.sum(survival > 0)),
            "n_censored_with_rul": int(np.sum(has_rul & (survival == 0))),
            "n_without_rul": int((~has_rul).sum()),
        },
        "target_stressor_rates": stressor_rates,
        "datasets": per_dataset,
        "errors": errors,
        "warnings": warnings,
    }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir", default="data/processed_candidate_v2")
    ap.add_argument("--output", default=None, help="default: corpus_audit.json beside corpus.npz")
    args = ap.parse_args()
    report = audit_corpus(Path(args.processed_dir))
    output = Path(args.output) if args.output else Path(args.processed_dir) / "corpus_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=True))
    print(f"CORPUS AUDIT: {report['status']}")
    print(f"rows={report['n_total']} source={report['n_source']} target={report['n_target']} "
          f"shape={report['X_shape']} splits={report['split_counts']}")
    for name, item in report["datasets"].items():
        print(f"{name}: rows={item['n_rows']} groups={item['groups_total']} "
              f"groups/split={item['groups_by_split']} RUL={item['n_with_rul']} "
              f"events={item['n_survival_events']}")
        if name == "w3":
            print("  event groups:", item["event_group_coverage"])
            print("  provenance groups:", item["provenance_group_coverage"])
    print(f"group leakage={report['group_leakage_count']} "
          f"target-label-fraction={report['target_label_fraction_realised']:.3f}")
    if report["missing_datasets"]:
        print("missing datasets:", report["missing_datasets"])
    for warning in report["warnings"]:
        print("WARNING:", warning)
    for error in report["errors"]:
        print("ERROR:", error)
    print(f"wrote {output}")
    if report["errors"]:
        raise SystemExit(2)

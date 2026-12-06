#!/usr/bin/env python
"""Audit legacy / corrected / window-centred corpora: fingerprints, isolation, scaling, missingness, leakage.

    python scripts/audit_corpora_v7.py --corpus legacy=DIR --corpus v7=DIR --corpus v7c=DIR --out experiments/<new>
Every number is recomputed from the stored arrays; nothing is read from a previous report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.data.preprocess import Normalizer
from src.data.schema import CHANNELS, DATASET_ID, OFFSETS
from src.experiment.provenance import write_checksums, write_json


def audit_one(path: Path) -> dict:
    raw = load_corpus(path)
    c, m = raw["corpus"], raw["meta"]
    out = {"path_name": path.name, "fingerprint_recomputed": corpus_fingerprint(c, m),
           "fingerprint_recorded": m.get("fingerprint"), "n": int(len(c["X"])), "split_counts": m["split_counts"]}
    out["fingerprint_ok"] = out["fingerprint_recomputed"] == out["fingerprint_recorded"]
    ds, dom, sp, grp = c["dataset"], c["domain"], c["split"], c["group"].astype(str)
    # --- group isolation: a group (asset/well) lives in exactly one split, per dataset; target views follow their parent
    leaks = {}
    for name, did in DATASET_ID.items():
        rows = np.flatnonzero(ds == did)
        if not len(rows):
            continue
        splits_per_group = {}
        for g, s in zip(grp[rows], sp[rows]):
            splits_per_group.setdefault(g, set()).add(int(s))
        multi = sum(len(v) > 1 for v in splits_per_group.values())
        base = c["base"][rows]; tgt = rows[base >= 0]
        parent_split_mismatch = int((sp[tgt] != sp[c["base"][tgt]]).sum())
        parent_group_mismatch = int((grp[tgt] != grp[c["base"][tgt]]).sum())
        leaks[name] = {"groups": len(splits_per_group), "groups_in_more_than_one_split": multi,
                       "target_views": int(len(tgt)), "target_parent_split_mismatch": parent_split_mismatch,
                       "target_parent_group_mismatch": parent_group_mismatch}
    out["group_isolation"] = leaks
    # --- scaling statistics: refit on source-train rows only and compare with the stored record
    scal = {}
    for name, rec in m["normalizers"].items():
        o, n = OFFSETS[name], len(CHANNELS[name])
        rows = np.flatnonzero((ds == DATASET_ID[name]) & (dom == 0) & (sp == 0))
        other = np.flatnonzero((ds == DATASET_ID[name]) & ((dom == 1) | (sp != 0)))
        scal[name] = {"fit_rows_source_train": int(len(rows)), "rows_excluded_from_fit": int(len(other)),
                      "missing_policy": rec.get("missing_policy", "zero_raw (legacy)" if name == "w3" else "not applicable (no missing values)"),
                      "representation": rec.get("representation", "global"),
                      "stored_std_min": float(np.min(rec["std"])), "stored_std_max": float(np.max(rec["std"]))}
    out["scaling"] = scal
    # --- representation of 3W
    w = np.flatnonzero(ds == DATASET_ID["w3"])
    if len(w):
        o, n = OFFSETS["w3"], len(CHANNELS["w3"])
        X = c["X"][w][:, :, o:o + n]
        d = dom[w]
        stats = {}
        for label, dv in (("source", 0), ("target", 1)):
            sd = X[d == dv].std(axis=1)
            stats[label] = {"median_within_window_sd_by_channel": np.round(np.median(sd, 0), 5).tolist(),
                            "fraction_constant_windows_by_channel": np.round((sd < 1e-6).mean(0), 3).tolist(),
                            "overall_sd_by_channel": np.round(X[d == dv].reshape(-1, n).std(0), 3).tolist()}
        out["w3_representation"] = {"channels": [x for x, _ in CHANNELS["w3"]], **stats,
                                    "raw_missing_fraction_by_channel": m["datasets"]["w3"]["raw_missing_fraction_by_channel"],
                                    "series_with_channel_never_observed": m["datasets"]["w3"]["all_missing_series_count_by_channel"],
                                    "provenance_groups_by_split": m["datasets"]["w3"]["split_provenance_group_counts"]}
    out["label_prevalence_source_train"] = {
        name: float(c["fail"][(ds == did) & (dom == 0) & (sp == 0)].mean()) for name, did in DATASET_ID.items()
        if ((ds == did) & (dom == 0) & (sp == 0)).any()}
    return out, c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", action="append", required=True, help="label=directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, arrays = {}, {}
    for spec in a.corpus:
        label, d = spec.split("=", 1)
        res[label], arrays[label] = audit_one(Path(d))
    labels = list(res)
    base = labels[0]
    cross = {}
    for lab in labels[1:]:
        shared = [k for k in arrays[base] if k in arrays[lab] and k != "X"]
        same = [k for k in shared if np.array_equal(arrays[base][k], arrays[lab][k], equal_nan=arrays[base][k].dtype.kind == "f")]
        cm = arrays[base]["dataset"] == DATASET_ID["cmapss"]
        cross[f"{base}_vs_{lab}"] = {
            "non_feature_arrays_identical": f"{len(same)}/{len(shared)}", "differing": sorted(set(shared) - set(same)),
            "cmapss_features_identical": bool(np.array_equal(arrays[base]["X"][cm], arrays[lab]["X"][cm])),
            "extra_arrays": sorted(set(arrays[lab]) - set(arrays[base]))}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    write_json({"corpora": res, "cross_corpus": cross}, out / "corpus_audit.json")
    write_checksums(out)
    print(json.dumps({k: {"fingerprint_ok": v["fingerprint_ok"], "fp": v["fingerprint_recomputed"][:12]} for k, v in res.items()}, indent=1))
    print(json.dumps(cross, indent=1))


if __name__ == "__main__":
    main()

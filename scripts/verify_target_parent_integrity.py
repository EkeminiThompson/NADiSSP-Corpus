#!/usr/bin/env python
"""Read-only verification of target-parent integrity in a corpus.npz.

Does not modify the corpus. Prints the five checks and exits non-zero on failure.

Usage:
    python scripts/verify_target_parent_integrity.py data/processed_candidate_v5/corpus.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def verify(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    domain = z["domain"]
    base = z["base"]
    dataset = z["dataset"]
    group = z["group"]
    split = z["split"]

    tgt = domain == 1
    src = domain == 0
    n_tgt = int(tgt.sum())
    parents = base[tgt]
    unique_parents = int(np.unique(parents).size)

    # 1. bounds
    in_bounds = bool(np.all((parents >= 0) & (parents < len(domain))))
    # 2. parents are source
    parents_are_source = bool(np.all(domain[parents] == 0)) if in_bounds else False
    # 3–5. dataset / group / split match
    ds_match = bool(np.all(dataset[parents] == dataset[tgt])) if in_bounds else False
    grp_match = bool(np.all(group[parents] == group[tgt])) if in_bounds else False
    split_match = bool(np.all(split[parents] == split[tgt])) if in_bounds else False
    source_sentinel = bool(np.all(base[src] == -1))

    return {
        "n_target": n_tgt,
        "n_unique_parents": unique_parents,
        "in_bounds": in_bounds,
        "parents_are_source": parents_are_source,
        "dataset_match": ds_match,
        "group_match": grp_match,
        "split_match": split_match,
        "source_sentinel_minus_one": source_sentinel,
        "overall": all([in_bounds, parents_are_source, ds_match, grp_match, split_match]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path, help="path to corpus.npz")
    a = ap.parse_args()
    if not a.corpus.exists():
        print(f"corpus not found: {a.corpus}", file=sys.stderr)
        sys.exit(2)
    r = verify(a.corpus)
    for k, v in r.items():
        print(f"{k}: {v}")
    sys.exit(0 if r["overall"] else 1)


if __name__ == "__main__":
    main()

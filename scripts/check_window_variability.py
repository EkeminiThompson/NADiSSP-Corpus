#!/usr/bin/env python
"""How much within-window signal each channel carries after normalisation, clean source vs simulated target.

A scaling diagnostic for Objective 1: where clean windows are almost constant relative to the
between-asset spread, shift statistics standardised on source features are inflated.
"""
import argparse
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.config import ROOT
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint
from src.data.schema import CHANNELS, OFFSETS
from src.experiment.provenance import git_state, write_checksums, write_json
from src.training.data import Bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    out = Path(a.output_dir)
    if (out / "window_variability.json").exists():
        raise SystemExit(f"{out} already holds a result")
    raw = load_corpus(a.processed_dir)
    bundle = Bundle(raw["corpus"], raw["meta"])
    rows_out = []
    for name in bundle.present_datasets():
        o, n = OFFSETS[name], len(CHANNELS[name])
        for domain, label in ((0, "source"), (1, "target")):
            sd = bundle.X[bundle.idx("train", domain, [name])][:, :, o:o + n].numpy().std(axis=1)
            rows_out += [{"dataset": name, "domain": label, "channel": c, "median_within_window_sd": float(np.median(sd[:, j])),
                          "n_windows": int(len(sd))} for j, (c, _) in enumerate(CHANNELS[name])]
    write_json({"unit": "normalised (source-train z-score) units; train split", "rows": rows_out,
                "corpus_fingerprint": corpus_fingerprint(raw["corpus"], raw["meta"]), "git": git_state(ROOT)},
               out / "window_variability.json")
    write_checksums(out)
    for r in rows_out:
        if r["dataset"] == "w3":
            print(r["domain"], r["channel"], round(r["median_within_window_sd"], 5))


if __name__ == "__main__":
    main()

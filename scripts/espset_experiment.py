#!/usr/bin/env python
"""Separate ESPset experiment on the published spectra (spectrum.csv + features.csv in data/raw/ESPset/).

    python scripts/espset_experiment.py                         # leave-one-pump-out (default, espset.experiment.protocol)
    python scripts/espset_experiment.py --protocol repeated --seeds 3

Writes results/espset/<protocol>/{fold*/seed*.json, summary.json, tables.md}. Reported separately from the
time-series study. Resumable: finished folds/seeds are reused (delete the folder to recompute).
"""
import argparse

import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.espset_experiment import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--seeds", type=int, default=None, help="repeated protocol only")
    ap.add_argument("--protocol", choices=["lopo", "repeated"], default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    raw = a.raw_dir or resolve_path(cfg, "raw_dir")
    out = resolve_path(cfg, "results_dir") / "espset"
    protocol = a.protocol or cfg["espset"]["experiment"].get("protocol", "lopo")
    run(cfg, raw, out, a.seeds, protocol=protocol)
    print((out / protocol / "tables.md").read_text())

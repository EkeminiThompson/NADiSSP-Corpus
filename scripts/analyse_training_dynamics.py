#!/usr/bin/env python
"""GRL/SimCLR training-dynamics summary from recorded run histories (no training).

For each variant and stage-3 epoch: mean (over seeds) discriminator accuracy, GRL lambda, domain and contrastive
losses; stage-2 NT-Xent first/last epoch. Discriminator accuracy near 1.0 = the encoder is NOT confusing the
discriminator (alignment not achieved); near 0.5 = confused; the GRL lambda shows how much adversarial signal
reached the encoder. Short schedules (the reduced profile has 2 stage-3 epochs) limit what this can show.

    python scripts/analyse_training_dynamics.py --experiment-dir experiments/<dir> --out experiments/<new>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.experiment.provenance import write_checksums, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exp = Path(a.experiment_dir)
    res = {}
    for vdir in sorted((exp / "runs").iterdir()):
        recs = [json.loads(p.read_text()) for p in sorted(vdir.glob("seed*.json")) if "failed" not in p.name]
        recs = [r for r in recs if r["status"] == "ok"]
        if not recs:
            continue
        out = {"n_seeds": len(recs)}
        s3 = [r["history"].get("stage3_joint", []) for r in recs]
        if all(s3):
            n = min(len(h) for h in s3)
            out["stage3_epochs_common"] = n
            for key in ("disc_acc", "grl_lambda", "domain", "dataset_domain", "contrastive", "task_cls", "task_rul", "val_source"):
                if all(key in h[0] for h in s3):
                    arr = np.array([[h[i][key] for i in range(n)] for h in s3], dtype=float)
                    out[key] = {"mean_by_epoch": np.nanmean(arr, 0).round(4).tolist(),
                                "sd_by_epoch": np.nanstd(arr, 0, ddof=1).round(4).tolist() if len(arr) > 1 else None}
            out["stage3_epochs_run_min_max"] = [min(len(h) for h in s3), max(len(h) for h in s3)]
        s2 = [r["history"].get("stage2_simclr", []) for r in recs]
        if all(s2):
            first = np.array([h[0]["nt_xent"] for h in s2]); last = np.array([h[-1]["nt_xent"] for h in s2])
            out["stage2_nt_xent_first_last_mean"] = [float(first.mean()), float(last.mean())]
            out["stage2_epochs"] = len(s2[0])
        res[vdir.name] = out
    o = Path(a.out); o.mkdir(parents=True, exist_ok=False)
    write_json({"experiment_dir": str(exp), "variants": res}, o / "training_dynamics.json")
    write_checksums(o)
    for v in ("full_nadip", "no_grl", "grl_only", "simclr_only", "no_simclr"):
        d = res.get(v, {})
        print(v, {k: d[k]["mean_by_epoch"] for k in ("disc_acc", "grl_lambda", "domain", "contrastive") if k in d},
              d.get("stage2_nt_xent_first_last_mean"), d.get("stage3_epochs_run_min_max"))


if __name__ == "__main__":
    main()

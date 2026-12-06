#!/usr/bin/env python
"""Measure one training step of the configured model on THIS device and extrapolate the full experiment.

A planning estimate, not a result: it counts forward/backward sample passes at full schedules
(no early stopping) and ignores CPU-side augmentation, evaluation and XGBoost, so it is a lower
bound on wall time at the same throughput, apart from time saved by early stopping.
"""
import argparse
import time

import _boot  # noqa: F401
import numpy as np
import torch

from src.config import add_common_args, load_config
from src.data import load_corpus
from src.experiment.provenance import environment, git_state, write_json
from src.config import ROOT
from src.training.data import Bundle
from src.training.runner import DEVICE, build_model
from src.training.variants import VARIANTS


def sample_passes(cfg, bundle, v) -> int:
    t = cfg["training"]
    ds = list(v.datasets) if v.datasets else None
    if v.kind != "nadip":
        return 0
    n_s = len(bundle.idx("train", 0, ds))
    n_t = len(bundle.idx("train", 1, ds)) if v.uses_target else 0
    total = 0
    if v.use_pretrained and t["stage1_industrial_pretrain"]["enabled"]:
        total += 3 * min(n_s, t["stage1_industrial_pretrain"]["rows_per_epoch"]) * t["stage1_industrial_pretrain"]["epochs"]
    if v.use_simclr and n_t:
        total += 2 * min(n_t, t["stage2_simclr"]["rows_per_epoch"]) * t["stage2_simclr"]["epochs"]
    per_row = 1 + (1 if n_t else 0) + (2 if v.use_simclr and n_t else 0)
    return int(total + per_row * n_s * t["stage3_joint"]["epochs"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    raw = load_corpus(a.processed_dir)
    bundle = Bundle(raw["corpus"], raw["meta"])
    model = build_model(cfg, bundle.C).train()
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    bs = cfg["training"]["batch_size"]
    x = bundle.X[:bs].to(DEVICE)

    def step():
        out = model(x)
        loss = out["proj"].pow(2).mean() + out["fail_logit"].mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    step()
    t0 = time.time()
    for _ in range(a.steps):
        step()
    per_sample = (time.time() - t0) / a.steps / bs
    variants = {n: sample_passes(cfg, bundle, v) for n, v in VARIANTS.items()
                if n not in ("source_only_xgboost", "source_only_lstm")}
    from scripts.run_experiment import DEFAULT_VARIANTS
    per_seed = sum(variants.get(n, 0) for n in DEFAULT_VARIANTS)
    report = {
        "kind": "planning_estimate_not_a_result", "environment": environment(), "git": git_state(ROOT),
        "device": DEVICE.type, "torch_threads": torch.get_num_threads(), "batch_size": bs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds_per_training_sample_pass": per_sample,
        "sample_passes_per_run": variants,
        "hours_per_run": {n: p * per_sample / 3600 for n, p in variants.items()},
        "hours_full_variant_set_one_seed": per_seed * per_sample / 3600,
        "hours_full_variant_set_ten_seeds": 10 * per_seed * per_sample / 3600,
        "hours_headline_pair_ten_seeds": 10 * (variants["full_nadip"] + variants["source_only_transformer"]) * per_sample / 3600,
    }
    write_json(report, __import__("pathlib").Path(a.output))
    for key in ("seconds_per_training_sample_pass", "hours_headline_pair_ten_seeds", "hours_full_variant_set_ten_seeds"):
        print(key, round(report[key], 4))


if __name__ == "__main__":
    main()

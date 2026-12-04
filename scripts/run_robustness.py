#!/usr/bin/env python
"""Objective (d): robustness and generalisability under Nigerian operating conditions.

    python scripts/run_robustness.py --seeds 10                  # severity sweep + field validation (if configured)
    python scripts/run_robustness.py --seeds 3 --protocol loso   # unseen-stressor test (retrains one corpus per stressor)
    python scripts/run_robustness.py --protocol loso --loso-stressors wave sabotage

Needs a prepared corpus (scripts/prepare_corpus.py). `loso` also needs the raw data. Writes results/robustness/:
  sweep_<variant>_seed<k>.json, loso_<stressor>_<variant>_seed<k>.json, field.json, summary.json, report.md
The report's claim level is computed from what was run, not written by hand.
"""
import argparse
import copy
import json
from pathlib import Path

import _boot  # noqa: F401
import numpy as np

from src.config import add_common_args, load_config, resolve_path
from src.data import build_corpus, load_corpus
from src.data.schema import STRESSORS
from src.evaluation.field_validation import evaluate_field
from src.evaluation.robustness import aggregate_sweeps, claim_level, stress_sweep, sweep_markdown
from src.evaluation.stats import paired_comparison
from src.pipeline import config_fingerprint, dump, get_bundle, seeds_for
from src.training.data import Bundle
from src.training.runner import train_variant
from src.training.variants import VARIANTS


def _cached(path: Path, fp: str):
    if path.exists():
        r = json.load(open(path))
        if r.get("config_fingerprint") == fp:
            return r
    return None


def run_sweep(cfg, out, seeds, log):
    bundle, meta = get_bundle(cfg)
    rb = cfg["robustness"]
    fp = config_fingerprint(cfg, meta)
    per_variant, field = {}, {}
    for name in rb["variants"]:
        recs = []
        for s in seeds:
            path = out / f"sweep_{name}_seed{s}.json"
            r = _cached(path, fp)
            if r is None:
                log(f"=== sweep | {name} | seed {s}")
                t = train_variant(cfg, bundle, meta, VARIANTS[name], s, ckpt_root=resolve_path(cfg, "checkpoint_dir"), log=log)
                r = {"config_fingerprint": fp, "variant": name, "seed": s,
                     "sweep": stress_sweep(trained=t, bundle=bundle, meta=meta, cfg=cfg, stressors=rb["stressors"],
                                           severities=rb["severities"], seed=s, bootstrap=int(rb["bootstrap"]))}
                if name == "full_nadip":
                    r["field"] = evaluate_field(t, bundle, meta, cfg, seed=s)
                dump(r, path)
            recs.append(r)
        per_variant[name] = recs
        if name == "full_nadip" and recs:
            field = recs[0].get("field", {})
    return per_variant, field


def run_loso(cfg, out, seeds, only, log):
    raw = resolve_path(cfg, "raw_dir")
    rb = cfg["robustness"]
    res = {}
    for st in only:
        c2 = copy.deepcopy(cfg)
        c2["augmentation"]["matrix"] = {d: [x for x in v if x != st] for d, v in cfg["augmentation"]["matrix"].items()}
        proc = resolve_path(cfg, "processed_dir") / f"loso_{st}"
        if not (proc.exists() and any(proc.glob("*"))):
            log(f"=== loso | building corpus without '{st}' -> {proc}")
            build_corpus(c2, raw, proc)
        r = load_corpus(proc)
        bundle, meta = Bundle(r["corpus"], r["meta"]), r["meta"]
        fp = config_fingerprint(c2, meta)
        for name in rb["loso_variants"]:
            for s in seeds:
                path = out / f"loso_{st}_{name}_seed{s}.json"
                rec = _cached(path, fp)
                if rec is None:
                    log(f"=== loso | unseen={st} | {name} | seed {s}")
                    t = train_variant(c2, bundle, meta, VARIANTS[name], s,
                                      ckpt_root=resolve_path(cfg, "checkpoint_dir") / f"loso_{st}", log=log)
                    rec = {"config_fingerprint": fp, "variant": name, "seed": s, "unseen": st,
                           "sweep": stress_sweep(t, bundle, meta, c2, stressors=[st], severities=[0.0, 1.0, 2.0], seed=s,
                                                 bootstrap=int(rb["bootstrap"]), aug_cfg=cfg["augmentation"])}
                    dump(rec, path)
                res.setdefault(st, {}).setdefault(name, []).append(rec)
    return res


def report(cfg, per_variant, field, loso, seeds) -> str:
    cl = claim_level(bool(per_variant and any(per_variant.values())), bool(loso), field or None)
    L = ["# Objective (d): robustness and generalisability", "",
         f"**Evidence level: `{cl['level']}`.** {cl['permitted_wording']}", "",
         "All stressor conditions are SIMULATED (Tables 3.9a/3.9b applied to public datasets). Severity 1.0 is the "
         "nominal dissertation condition; 2.0 and 3.0 are harsher than anything the model was trained on.", ""]
    agg = {}
    for name, recs in per_variant.items():
        if not recs:
            continue
        agg[name] = aggregate_sweeps([r["sweep"] for r in recs])
        L.append(sweep_markdown(agg[name], f"Severity sweep — {name} ({len(recs)} seeds; cell = AUPRC (retention vs clean))"))
    if {"full_nadip", "source_only_transformer"} <= set(agg):
        L += ["### Retention: full NADIP vs source-only transformer (paired over seeds)", "",
              "| dataset | stressor | severity | NADIP retention | source-only retention | diff | p |", "|---|---|---|---|---|---|---|"]
        L.insert(len(L) - 2, "Many comparisons are listed; p-values are UNCORRECTED. Report the pattern across stressors, not single cells. "
                 "Retention above 100% means the perturbed score exceeded the clean score, which is noise or a favourable shift, not robustness.")
        L.insert(len(L) - 2, "")
        a_recs, b_recs = per_variant["full_nadip"], per_variant["source_only_transformer"]
        common = sorted({r["seed"] for r in a_recs} & {r["seed"] for r in b_recs})
        A = {r["seed"]: r["sweep"] for r in a_recs}; B = {r["seed"]: r["sweep"] for r in b_recs}
        for d, stm in agg["full_nadip"].items():
            for st, sevm in stm.items():
                for sev in sevm:
                    if float(sev) not in (1.0, 2.0):
                        continue
                    a = [A[s]["datasets"][d][st][sev]["retention"] for s in common]
                    b = [B[s]["datasets"].get(d, {}).get(st, {}).get(sev, {}).get("retention", np.nan) for s in common]
                    if len(common) >= 2 and not (np.isnan(a).any() or np.isnan(b).any()):
                        pc = paired_comparison(a, b)
                        L.append(f"| {d} | {st} | x{sev} | {np.mean(a):.3f} | {np.mean(b):.3f} | {np.mean(a) - np.mean(b):+.3f} | {pc.get('p', float('nan')):.3g} |")
        L.append("")
    if loso:
        L += ["### Unseen-stressor test", "",
              "Retention = AUPRC under the stressor ÷ clean AUPRC of the SAME model. Compared across corpora by retention "
              "(not raw AUPRC) because the corpora use different random splits.", "",
              "| dataset | stressor | model | retention x1 SEEN in training | retention x1 UNSEEN | gap (seen − unseen) |", "|---|---|---|---|---|---|"]
        for st, per_model in loso.items():
            for name, recs in per_model.items():
                unseen = aggregate_sweeps([r["sweep"] for r in recs])
                seen = agg.get(name, {})
                for d, stm in unseen.items():
                    u = stm.get(st, {}).get("1.0", {}).get("retention", {})
                    sn = seen.get(d, {}).get(st, {}).get("1.0", {}).get("retention", {})
                    if u.get("n") and sn.get("n"):
                        L.append(f"| {d} | {st} | {name} | {sn['mean']:.3f} | {u['mean']:.3f} | {sn['mean'] - u['mean']:+.3f} |")
        L.append("")
    L += ["### Field validation (independent data)", ""]
    st = (field or {}).get("status", "not_run")
    if st == "ok":
        ci = field["auprc_ci95"]
        L += [f"- assets: {field['n_assets']}, windows: {field['n_windows']}, prevalence {field['prevalence']:.3f} (= no-skill AUPRC)",
              f"- AUPRC {field['auprc']:.3f}" + (f" [95% CI {ci[0]:.3f}, {ci[1]:.3f}, resampling assets]" if ci else ""),
              f"- F1 {field['f1']:.3f} at threshold {field['threshold']:.3f} ({field['threshold_source']})",
              f"- provenance: {json.dumps(field['provenance'])}; independent={field['independent']}; enough assets={field['enough_assets']}"]
        sf = field.get("simulation_fidelity")
        if sf:
            L.append(f"- simulation fidelity (MMD, lower = closer to field): vs clean source {sf['mmd_field_vs_clean_source']:.4f}, "
                     f"vs simulated Nigerian target {sf['mmd_field_vs_simulated_target']:.4f}")
    else:
        L.append(f"Status: `{st}`. " + (field or {}).get("note", (field or {}).get("reason", "")) +
                 " No claim of validation on real Nigerian operational data can be made from this run.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--protocol", choices=["sweep", "loso"], default="sweep")
    ap.add_argument("--loso-stressors", nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = resolve_path(cfg, "results_dir") / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    seeds = seeds_for(cfg, a.seeds)
    per_variant, field = run_sweep(cfg, out, seeds, print)
    loso = run_loso(cfg, out, seeds, a.loso_stressors or list(STRESSORS), print) if a.protocol == "loso" else {}
    md = report(cfg, per_variant, field, loso, seeds)
    (out / "report.md").write_text(md)
    dump({"field": field, "claim": claim_level(bool(per_variant), bool(loso), field or None)}, out / "summary.json")
    print(md)

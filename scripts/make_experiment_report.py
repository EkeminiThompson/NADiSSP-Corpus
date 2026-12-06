#!/usr/bin/env python
"""Tables (Markdown + JSON) and figures generated ONLY from saved experiment and diagnostic outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _boot  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiment.provenance import verify_checksums, write_checksums, write_json

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6b6b"
SCOPES = (("target", "Simulated target domain (held-out test)"), ("overall", "All held-out test rows"),
          ("source", "Source domain (held-out test)"), ("cmapss_target", "CMAPSS target"),
          ("w3_target", "3W target"))
METRICS = (("auprc", "AUPRC", 3), ("f1", "F1", 3), ("rul_rmse", "RUL RMSE (cycles, CMAPSS only)", 2))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(s, digits):
    if not s:
        return "n/a"
    return f"{s['mean']:.{digits}f} [{s['ci95_low']:.{digits}f}, {s['ci95_high']:.{digits}f}]"


def tables(agg, label):
    lines = [f"# {label}", "", f"Experiment fingerprint `{agg['experiment_fingerprint']}`  ",
             f"Corpus fingerprint `{agg['corpus_fingerprint']}`", "",
             "Mean [95% t interval] across training seeds. Corpus and split are fixed. "
             "The target domain is simulated from public benchmarks; it is not Nigerian telemetry.", ""]
    for scope, title in SCOPES:
        lines += [f"## {title}", "", "| Variant | " + " | ".join(m[1] for m in METRICS) + " | seeds |",
                  "|---|" + "---|" * (len(METRICS) + 1)]
        for name, v in agg["variants"].items():
            block = v["metrics"].get(scope, {})
            lines.append(f"| {name} | " + " | ".join(cell(block.get(m), d) for m, _, d in METRICS)
                         + f" | {len(v['seeds_completed'])} |")
        lines.append("")
    for single, title in ((True, "Single-factor paired contrasts"),
                          (False, "Whole-framework contrasts (several factors differ: descriptive, not component attribution)")):
        lines += [f"## {title}", "", "Positive favours the first-named variant (RMSE sign reversed). "
                  + ("Holm correction is applied over the single-factor family, per scope and metric." if single else ""), ""]
        for scope, scope_title in SCOPES:
            lines += [f"### {scope_title}", "",
                      "| Contrast | Metric | Difference [95% CI] | p | Holm p | dz | n |", "|---|---|---|---|---|---|---|"]
            for e in agg["contrasts"].values():
                if e["single_factor"] != single:
                    continue
                for m, mlabel, d in METRICS:
                    r = e["results"].get(scope, {}).get(m)
                    if not r:
                        continue
                    holm = f"{r['p_holm']:.4f}" if "p_holm" in r else "—"
                    lines.append(f"| {e['treatment']} − {e['reference']} | {mlabel.split(' (')[0]} | "
                                 f"{r['mean_diff']:+.{d}f} [{r['ci95_low']:+.{d}f}, {r['ci95_high']:+.{d}f}] | "
                                 f"{r['p']:.4f} | {holm} | {r['cohens_dz']:+.2f} | {r['n']} |")
            lines.append("")
    lines += ["## What each contrast changes", ""]
    lines += [f"- `{e['treatment']} − {e['reference']}`: {e['what_differs']}" for e in agg["contrasts"].values()]
    return "\n".join(lines) + "\n"


def style(ax):
    ax.grid(axis="x", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def figure_variants(agg, out, label):
    names = list(agg["variants"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), sharey=True)
    for ax, (m, mlabel, _) in zip(axes, METRICS):
        for i, n in enumerate(names):
            s = agg["variants"][n]["metrics"].get("target", {}).get(m)
            if s:
                ax.errorbar(s["mean"], i, xerr=[[s["mean"] - s["ci95_low"]], [s["ci95_high"] - s["mean"]]],
                            fmt="o", color=BLUE, markersize=7, capsize=3, linewidth=2)
        style(ax)
        ax.set_title(mlabel + ("  (lower is better)" if m == "rul_rmse" else ""), fontsize=10)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle(f"{label}\nSimulated target domain, held-out test: mean and 95% CI over seeds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_variants_target.png", dpi=170)
    plt.close(fig)


def figure_contrasts(agg, out, label):
    items = [e for e in agg["contrasts"].values() if e["single_factor"]]
    names = [f"{e['treatment']} − {e['reference']}" for e in items]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    for ax, (m, mlabel, _) in zip(axes, METRICS):
        for i, e in enumerate(items):
            r = e["results"].get("target", {}).get(m)
            if r:
                sig = r.get("p_holm", 1.0) < 0.05
                ax.errorbar(r["mean_diff"], i, xerr=[[r["mean_diff"] - r["ci95_low"]], [r["ci95_high"] - r["mean_diff"]]],
                            fmt="o", color=BLUE, markerfacecolor=BLUE if sig else "white", markersize=7,
                            capsize=3, linewidth=2)
        ax.axvline(0, color=GREY, linewidth=1)
        style(ax)
        ax.set_title(mlabel.split(" (")[0] + (" improvement" if m == "rul_rmse" else " difference"), fontsize=10)
    axes[0].set_yticks(range(len(names)), names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(f"{label}\nSingle-factor paired contrasts, simulated target. Right of zero favours the first-named; "
                 "filled marker: Holm-adjusted p < 0.05", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_single_factor_contrasts.png", dpi=170)
    plt.close(fig)


def figure_shift(diag, out):
    agg = load(diag / "input_space_aggregate.json")
    rows = agg["per_stressor"]
    channels = agg["per_channel"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [1, 1.1]})
    labels = [f"{r['dataset']} · {r['stressor']}" for r in rows]
    axes[0].barh(range(len(rows)), [r["mmd"]["mean"] for r in rows], height=0.6, color=BLUE)
    axes[0].set_yticks(range(len(rows)), labels, fontsize=8)
    axes[0].set_title("One stressor at a time (counterfactual)", fontsize=10)
    axes[1].barh(range(len(channels)), [c["mmd"]["mean"] for c in channels], height=0.6, color=BLUE)
    axes[1].set_yticks(range(len(channels)), [f"{c['dataset']} · {c['channel']}" for c in channels], fontsize=7)
    axes[1].set_title("Per channel, all configured stressors", fontsize=10)
    for ax in axes:
        style(ax)
        ax.invert_yaxis()
        ax.set_xlabel("MMD, clean source vs simulated target")
    fig.suptitle("Input-space shift (mean over diagnostic seeds). Simulated stressors, not field data.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_input_shift.png", dpi=170)
    plt.close(fig)


def figure_representation(diag, out):
    agg = load(diag / "representation_aggregate.json")
    metrics = (("mmd", "Embedding MMD"), ("domain_probe_balanced_accuracy", "Source/target probe balanced accuracy"))
    scopes = ["pooled", "cmapss", "w3"]
    fig, axes = plt.subplots(len(agg), 2, figsize=(11, 2.4 * len(agg) + 1), sharex="col")
    for row, (label, e) in zip(axes, agg.items()):
        for ax, (m, title) in zip(row, metrics):
            for k, (role, color) in enumerate((("reference", ORANGE), ("adapted", BLUE))):
                for i, scope in enumerate(scopes):
                    s = e["scopes"][scope][m][role]
                    ax.errorbar(s["mean"], i + (k - 0.5) * 0.25,
                                xerr=[[s["mean"] - s["ci95_low"]], [s["ci95_high"] - s["mean"]]],
                                fmt="o" if k == 0 else "s", color=color, capsize=3, linewidth=2,
                                label=("reference model" if k == 0 else "adapted model") if i == 0 else None)
            style(ax)
            ax.set_yticks(range(len(scopes)), scopes)
            ax.set_ylim(len(scopes) - 0.5, -0.5)
            ax.set_title(f"{e['adapted']} vs {e['reference']}\n{title}", fontsize=8)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Representation shift on held-out test rows (mean and 95% CI over training seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_representation_shift.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--diagnostics-dir", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--label", required=True, help="e.g. 'REDUCED-SCALE pilot ...'; printed on every table/figure")
    a = ap.parse_args()
    exp, out = Path(a.experiment_dir), Path(a.output_dir)
    for d in [exp] + ([Path(a.diagnostics_dir)] if a.diagnostics_dir else []):
        problems = verify_checksums(d)
        if problems:
            raise SystemExit(f"{d} fails checksum verification: {problems[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.facecolor": "white"})
    agg = load(exp / "aggregate.json")
    (out / "tables.md").write_text(tables(agg, a.label), encoding="utf-8")
    write_json({"label": a.label, "source": exp.as_posix(), "variants": agg["variants"],
                "contrasts": agg["contrasts"]}, out / "tables.json")
    figure_variants(agg, out, a.label)
    figure_contrasts(agg, out, a.label)
    if a.diagnostics_dir:
        figure_shift(Path(a.diagnostics_dir), out)
        figure_representation(Path(a.diagnostics_dir), out)
    write_checksums(out)
    print("report ->", out)


if __name__ == "__main__":
    main()

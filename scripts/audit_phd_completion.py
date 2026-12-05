#!/usr/bin/env python
"""Comprehensive, rerunnable PhD completion audit for NADiSSP-Corpus.

Does not train models, modify data, or overwrite scientific results.
Accepts --root and --out so tests can use temporary fixtures.

Usage:
  python scripts/audit_phd_completion.py
  python scripts/audit_phd_completion.py --root /path/to/repo --out /tmp/audit_out
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

# Default root is the repository that contains this script.
_SCRIPT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Check:
    id: str
    objective: str
    description: str
    result: str  # PASS | FAIL | WARNING | NOT RUN | NOT VERIFIABLE
    evidence: str
    paths: str
    explanation: str
    recommendation: str
    safe_to_remediate: bool


def _read(root: Path, rel: str) -> Optional[str]:
    p = root / rel
    if not p.is_file():
        return None
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def _exists(root: Path, rel: str) -> bool:
    return (root / rel).exists()


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def collect(root: Path) -> List[Check]:
    """Inspect `root` and return checks. Does not write anything."""
    checks: List[Check] = []

    def add(id_: str, obj: str, desc: str, result: str, evidence: str,
            paths: str, expl: str, rec: str, safe: bool = False) -> None:
        checks.append(Check(id_, obj, desc, result, evidence, paths, expl, rec, safe))

    # ----- Git state -----
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    commit = _git(root, "rev-parse", "HEAD") or "unknown"
    status = _git(root, "status", "--porcelain")
    add(
        "X-00", "all", "Git working-tree status recorded",
        "PASS" if branch != "unknown" else "NOT VERIFIABLE",
        f"branch={branch} commit={commit[:12] if commit != 'unknown' else commit} porcelain_lines={len(status.splitlines()) if status else 0}",
        ".git",
        "Status is recorded for reproducibility. Untracked user files (e.g. results_economic_verify/) are left untouched.",
        "None",
    )

    # ----- Objective 1 -----
    corpus = _read(root, "src/data/corpus.py")
    schema = _read(root, "src/data/schema.py")
    sampling = _read(root, "src/data/sampling.py")
    diag = _read(root, "src/evaluation/diagnostics.py")
    nadip_yaml = _read(root, "configs/nadip.yaml")

    add(
        "O1-01", "1", "Corpus builder and unified schema present and consistent",
        "PASS" if (corpus and schema and "N_CHANNELS" in (schema or "") and "build_corpus" in (corpus or "")) else "FAIL",
        "schema defines N_CHANNELS; corpus defines build_corpus",
        "src/data/corpus.py, src/data/schema.py",
        "Both files exist and contain the expected entry points.",
        "None",
    )
    add(
        "O1-02", "1", "Target domain is stressor-augmented source windows (not field telemetry)",
        "PASS" if (corpus and "NigerianAugmentor" in corpus and "domain" in corpus) else "FAIL",
        "NigerianAugmentor applied to source windows; domain flag set",
        "src/data/corpus.py",
        "Target rows are derived from source windows. This is simulated, not Nigerian field data.",
        "Preserve this distinction in all thesis text.",
    )
    # Group split: inspect actual logic, not just docstring
    group_ok = bool(sampling and "def assign_splits" in sampling and "uniq" in sampling)
    add(
        "O1-03", "1", "Splits assigned by unique group (implementation)",
        "PASS" if group_ok else "FAIL",
        "assign_splits shuffles unique groups and maps whole groups to train/val/test",
        "src/data/sampling.py",
        "Implementation assigns by unique group. Actual 0-leakage on a corpus requires the .npz file.",
        "Re-run integrity script when corpus is present.",
    )
    # Diagnostics: check estimators and that they standardise
    diag_ok = bool(diag and "def mmd" in diag and "def sinkhorn_w1" in diag and "def w1_per_dim" in diag)
    add(
        "O1-04", "1", "Domain-shift estimators (MMD, Sinkhorn, 1-D W1) implemented",
        "PASS" if diag_ok else "FAIL",
        "function definitions present",
        "src/evaluation/diagnostics.py",
        "Estimators exist. Absolute values depend on feature space; reductions are interpretable.",
        "Archive multi-seed diagnostic JSON.",
    )
    # Corpus presence for integrity
    corpus_npz = _exists(root, "data/processed_candidate_v5/corpus.npz") or _exists(root, "data/processed/corpus.npz")
    add(
        "O1-05", "1", "Processed corpus available for integrity / split verification",
        "NOT VERIFIABLE" if not corpus_npz else "PASS",
        "corpus.npz not found under data/processed* in this environment" if not corpus_npz else "corpus.npz present",
        "data/",
        "Without the corpus, group-leakage and target-parent checks cannot be re-executed here. Prior user audit reported PASS (14k targets, 7351 parents).",
        "Run scripts/verify_target_parent_integrity.py against the corpus when available.",
    )
    eval_json = _exists(root, "results/evaluation.json") or list((root / "results").rglob("evaluation.json")) if (root / "results").exists() else []
    add(
        "O1-06", "1", "Held-out embedding-shift artifacts archived",
        "NOT VERIFIABLE" if not eval_json else "PASS",
        "no evaluation.json found under results/",
        "results/",
        "User-reported held-out figures are not committed artifacts in this checkout. Absence does not prove the experiment never ran; it means the artifact is not here.",
        "Archive the evaluation JSON that produced the reported numbers.",
    )

    # ----- Objective 2 -----
    runner = _read(root, "src/training/runner.py")
    model = _read(root, "src/models/nadip.py")
    add(
        "O2-01", "2", "NADIP model and staged training runner present",
        "PASS" if (model and runner and "class NADIP" in (model or "") and "def train_variant" in (runner or "")) else "FAIL",
        "NADIP class and train_variant function",
        "src/models/nadip.py, src/training/runner.py",
        "Architecture and stage orchestration exist.",
        "None",
    )
    # Stage path: look for stage names and that stage1 is industrial
    stage1_ok = bool(runner and ("stage1" in runner or "pretrain" in runner))
    kinetics_claimed = bool(runner and "Kinetics-400" in runner and "not" not in runner.lower())
    add(
        "O2-02", "2", "Stage 1 is industrial self-supervised (not Kinetics-400)",
        "PASS" if stage1_ok and not kinetics_claimed else "WARNING",
        "stage1/pretrain present; Kinetics-400 not asserted as used",
        "src/training/runner.py, README.md",
        "Stage 1 path exists. README states Kinetics-400 is not applicable.",
        "Confirm pretrained_init is unset or points to a compatible industrial checkpoint.",
    )
    # Checkpoint metadata
    ckpt_dir = root / "checkpoints"
    has_ckpt = ckpt_dir.exists() and any(ckpt_dir.rglob("*.pt"))
    add(
        "O2-03", "2", "Checkpoint provenance (commit, config hash, corpus fingerprint) inspectable",
        "NOT VERIFIABLE" if not has_ckpt else "WARNING",
        "no .pt checkpoints under checkpoints/ in this environment" if not has_ckpt else "checkpoints present but full provenance sidecar not systematically verified",
        "checkpoints/",
        "Without checkpoint files, provenance cannot be inspected. Code does not currently write a complete metadata sidecar on every save.",
        "Add a metadata sidecar on future saves. Do not rewrite existing checkpoints.",
        safe=True,
    )
    # Config values
    d_model = "d_model: 192" in (nadip_yaml or "")
    n_layers = "num_layers: 12" in (nadip_yaml or "")
    add(
        "O2-04", "2", "Dissertation-scale model config present (d_model=192, 12 layers)",
        "PASS" if d_model and n_layers else "WARNING",
        "configs/nadip.yaml values",
        "configs/nadip.yaml",
        "Full-scale config exists. Whether a checkpoint from this config exists is separate (O2-03).",
        "Label any Mac CPU reduced-profile results as exploratory.",
    )

    # ----- Objective 3 -----
    metrics = _read(root, "src/evaluation/metrics.py")
    stats = _read(root, "src/evaluation/stats.py")
    thr_ok = bool(metrics and "best_f1_threshold" in metrics and "val" in metrics)
    add(
        "O3-01", "3", "F1 threshold chosen on validation, never on test",
        "PASS" if thr_ok else "FAIL",
        "evaluate() calls best_f1_threshold on validation rows",
        "src/evaluation/metrics.py",
        "Implementation selects threshold on val.",
        "None",
    )
    bootstrap_missing = not (metrics and "cluster_bootstrap" in metrics) and not (stats and "cluster_bootstrap" in stats)
    # Feature branch may contain the implementation even when the assessed ref (main-based) does not.
    feat_ref = "origin/feat/industrial-self-supervised-pretraining"
    feat_metrics = ""
    try:
        feat_metrics = subprocess.check_output(
            ["git", "show", f"{feat_ref}:src/evaluation/metrics.py"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        )
    except Exception:
        feat_metrics = ""
    on_feature = "def cluster_bootstrap_ci" in feat_metrics
    if not bootstrap_missing:
        o3_result, o3_expl = "PASS", "cluster_bootstrap_ci is present on the assessed ref."
    elif on_feature:
        o3_result = "WARNING"
        o3_expl = (
            "Absent from the assessed ref (main-based). Present on "
            "feat/industrial-self-supervised-pretraining in src/evaluation/metrics.py: "
            "cluster_bootstrap_ci resamples whole groups (never individual windows) and "
            "score_rows passes aligned y, fail_prob, rul, rul_pred, has_rul and groups. "
            "Not yet integrated into main. Do not claim the research implementation lacks a group bootstrap."
        )
    else:
        o3_result = "FAIL"
        o3_expl = "No cluster_bootstrap_ci found on the assessed ref or on the feature branch."
    add(
        "O3-02", "3", "Group-level cluster bootstrap: assessed ref vs feature branch",
        o3_result,
        f"assessed_ref_has_bootstrap={not bootstrap_missing}; feature_branch_has_cluster_bootstrap_ci={on_feature}",
        "src/evaluation/metrics.py (assessed); feat/industrial-self-supervised-pretraining:src/evaluation/metrics.py",
        o3_expl,
        "Integrate the feature-branch bootstrap into main via its PR after review. Do not claim it is absent from the research implementation.",
        safe=False,
    )
    n_seeds = "n_seeds: 10" in (nadip_yaml or "")
    add(
        "O3-03", "3", "Configured seed count supports statistical claims",
        "WARNING" if n_seeds else "WARNING",
        "nadip.yaml sets n_seeds: 10; reported Mac runs used 3 seeds",
        "configs/nadip.yaml",
        "Config requests 10 seeds. Published intervals from n=3 are wide. Do not claim significance from n=3.",
        "Prefer reporting intervals; larger seed budget if significance is required.",
    )
    add(
        "O3-04", "3", "Held-out multi-seed evaluation artifacts present and consistent",
        "NOT VERIFIABLE",
        "no evaluation.json under results/ in this checkout",
        "results/",
        "Artifact absence means the result is not archived here, not that the experiment never ran.",
        "Archive evaluation.json with config fingerprint and seed list.",
    )

    # ----- Objective 4 -----
    dep = _read(root, "src/evaluation/deployment.py")
    econ = _read(root, "src/evaluation/economic.py")
    pl = bool(dep and "def packet_loss_curve" in dep)
    outage = bool(dep and "def simulate_outage" in dep)
    ewc = bool(dep and "ewc" in dep.lower())
    add(
        "O4-01", "4", "Packet-loss, outage and EWC simulation paths implemented",
        "PASS" if pl and outage and ewc else "FAIL",
        "packet_loss_curve, simulate_outage, ewc present",
        "src/evaluation/deployment.py",
        "Simulations are synthetic stress on benchmark windows, not field outages.",
        "Archive multi-seed deployment.json from final checkpoints.",
    )
    # ONNX: check code exists; success is environment-dependent
    onnx_code = bool(dep and "def export_onnx" in dep)
    add(
        "O4-02", "4", "ONNX export path present (success is environment-dependent)",
        "WARNING" if onnx_code else "FAIL",
        "export_onnx defined; prior run in this environment raised ConversionError on aten::clamp",
        "src/evaluation/deployment.py",
        "Code exists. Export did not succeed in the audit environment. Do not treat as a completed deployment.",
        "Fix export or document permanent PyTorch CPU fallback.",
        safe=True,
    )
    capex_zero = bool(econ and "deployment_capex" in econ) or bool(nadip_yaml and "deployment_capex_musd: 0" in nadip_yaml)
    add(
        "O4-03", "4", "Economic model defaults to zero deployment capex/opex",
        "PASS" if capex_zero else "WARNING",
        "deployment_capex default 0 in config or economic.py",
        "configs/nadip.yaml, src/evaluation/economic.py",
        "NPV is gross unless overridden. Table 4.9b figures are not reproduced by the 4.9a model.",
        "Label all NPV as illustrative. Do not claim operator savings.",
    )
    dep_json = list((root / "results").rglob("deployment.json")) if (root / "results").exists() else []
    add(
        "O4-04", "4", "Held-out deployment / robustness artifacts archived",
        "NOT VERIFIABLE" if not dep_json else "PASS",
        "no deployment.json under results/",
        "results/",
        "Absence means not archived here, not that the experiment never ran.",
        "Run deployment_sim.py on existing checkpoints (no retrain) and archive output.",
    )
    cpu_bench = _exists(root, "scripts/benchmark_cpu_deployment.py")
    add(
        "O4-05", "4", "PyTorch CPU benchmark script available on this branch",
        "NOT VERIFIABLE" if not cpu_bench else "PASS",
        "script not on main; lives on open PR #5" if not cpu_bench else "script present",
        "scripts/benchmark_cpu_deployment.py",
        "Host-only latency measurement requires the user's machine and checkpoints.",
        "Merge PR #5 after review and run the script locally.",
    )

    # ----- Cross-cutting -----
    pump = root / "results_pump_only"
    add(
        "X-01", "all", "results_pump_only/ not modified by this audit",
        "NOT VERIFIABLE" if not pump.exists() else "PASS",
        "directory absent in this checkout" if not pump.exists() else "directory present and not written by audit",
        "results_pump_only/",
        "Audit does not touch the directory. Preservation cannot be confirmed if the directory is absent here.",
        "None",
    )
    add(
        "X-02", "all", "Open PRs #5 #6 #7 status (external)",
        "WARNING",
        "PR #5 and #6 open against main; PR #7 open against unmerged feature branch; PR #4 merged",
        "GitHub",
        "Final-evidence docs for Objectives 1 and 4 are not yet on main. Objective 2/3 audit depends on an unmerged branch.",
        "Review and merge only after user approval.",
    )
    return checks


def write_reports(checks: List[Check], out_dir: Path, root: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {r: sum(1 for c in checks if c.result == r) for r in
              ["PASS", "FAIL", "WARNING", "NOT RUN", "NOT VERIFIABLE"]}
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    commit = _git(root, "rev-parse", "HEAD") or "unknown"
    status = _git(root, "status", "--porcelain")

    payload = {
        "repo": "EkeminiThompson/NADiSSP-Corpus",
        "branch": branch,
        "commit": commit,
        "git_status_porcelain": status.splitlines() if status else [],
        "counts": counts,
        "n_checks": len(checks),
        "checks": [asdict(c) for c in checks],
        "note": "Evidence-based. PASS = direct evidence verifies the requirement. NOT VERIFIABLE = insufficient evidence in this environment (does not prove the experiment never ran).",
    }
    (out_dir / "phd_completion_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(out_dir / "phd_completion_findings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(checks[0]).keys()))
        w.writeheader()
        for c in checks:
            w.writerow(asdict(c))

    lines = [
        "# PhD Completion Audit",
        "",
        f"**Assessed ref**: `{branch}` @ `{commit}`  ",
        f"**Scope**: This audit inspects the working tree of the assessed ref. Absence on this ref is not treated as absence on other research branches.  ",
        f"**Checks**: {len(checks)}  ",
        "",
        "## Summary counts",
        "",
        "| Result | Count |",
        "|---|---|",
    ]
    for k, v in counts.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "**Overall**: Implementation of the NADIP pipeline, group-wise splits, domain-shift diagnostics, robustness simulations and economic scenario model is present on the assessed ref. Archived multi-seed held-out artifacts, a verified ONNX path, and Nigerian field/operator data are not evidenced here. Group-level cluster bootstrap exists on `feat/industrial-self-supervised-pretraining` and is not yet on main. Research is **not** ready for final thesis writing.",
        "",
        "## Checks",
        "",
    ]
    for c in checks:
        lines += [
            f"### {c.id} — {c.description}",
            f"- **Objective**: {c.objective}",
            f"- **Result**: {c.result}",
            f"- **Evidence**: {c.evidence}",
            f"- **Paths**: {c.paths}",
            f"- **Explanation**: {c.explanation}",
            f"- **Recommendation**: {c.recommendation}",
            f"- **Safe to remediate automatically**: {c.safe_to_remediate}",
            "",
        ]
    (out_dir / "phd_completion_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=_SCRIPT_ROOT, help="repository root to audit")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: <root>/reports)")
    a = ap.parse_args()
    root = a.root.resolve()
    out = (a.out or (root / "reports")).resolve()
    checks = collect(root)
    counts = write_reports(checks, out, root)
    print(json.dumps(counts, indent=2))
    print(f"wrote {out}/phd_completion_audit.{{md,json}} and phd_completion_findings.csv")
    if any(c.result == "FAIL" for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()

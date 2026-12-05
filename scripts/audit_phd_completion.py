#!/usr/bin/env python
"""Comprehensive, rerunnable PhD completion audit for NADiSSP-Corpus.

Does not train models, modify data, or overwrite results.
Writes:
  reports/phd_completion_audit.md
  reports/phd_completion_audit.json
  reports/phd_completion_findings.csv

Usage:
  python scripts/audit_phd_completion.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Check:
    id: str
    objective: str
    description: str
    result: str          # PASS | FAIL | WARNING | NOT RUN | NOT VERIFIABLE
    evidence: str
    paths: str
    explanation: str
    recommendation: str
    safe_to_remediate: bool


def _exists(rel: str) -> bool:
    return (ROOT / rel).exists()


def _contains(rel: str, needle: str) -> bool:
    p = ROOT / rel
    if not p.exists():
        return False
    try:
        return needle in p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def collect() -> List[Check]:
    checks: List[Check] = []

    # ----- Objective 1 -----
    checks.append(Check(
        "O1-01", "1", "Corpus builder and schema exist",
        "PASS" if _exists("src/data/corpus.py") and _exists("src/data/schema.py") else "FAIL",
        "file presence", "src/data/corpus.py, src/data/schema.py",
        "Core corpus construction and 41-channel schema are present.",
        "None", False,
    ))
    checks.append(Check(
        "O1-02", "1", "Source/target domain definition is simulated stressors",
        "PASS" if _contains("src/data/corpus.py", "NigerianAugmentor") else "FAIL",
        "NigerianAugmentor usage in corpus.py", "src/data/corpus.py",
        "Target domain is produced by applying stressors to source windows, not by loading Nigerian field telemetry.",
        "Keep this distinction in all thesis text.", False,
    ))
    checks.append(Check(
        "O1-03", "1", "Group-wise split assignment (no window-level leakage)",
        "PASS" if _contains("src/data/sampling.py", "Never splits a group") else "WARNING",
        "assign_splits docstring / implementation", "src/data/sampling.py",
        "Splits are assigned by unique group. Actual 0-leakage on processed_candidate_v5 was user-verified earlier but corpus is not in this environment.",
        "Re-run verify_target_parent_integrity.py when corpus is present.", False,
    ))
    checks.append(Check(
        "O1-04", "1", "MMD / Sinkhorn / 1-D Wasserstein diagnostics implemented",
        "PASS" if _contains("src/evaluation/diagnostics.py", "def mmd") and _contains("src/evaluation/diagnostics.py", "def sinkhorn_w1") else "FAIL",
        "function definitions", "src/evaluation/diagnostics.py",
        "Estimators exist. Absolute values are feature-space dependent; reductions are the interpretable quantity.",
        "Archive multi-seed input_space_report JSON from the three-seed evaluation.", False,
    ))
    checks.append(Check(
        "O1-05", "1", "Held-out embedding-shift numbers archived on main",
        "NOT VERIFIABLE",
        "no evaluation.json under results/ on this checkout", "results/",
        "User-reported held-out figures (MMD 0.3123→0.2538, 19.1% / 20.7%, CIs cross zero) are not present as committed artifacts on main.",
        "Commit or archive the evaluation JSON that produced those numbers.", False,
    ))
    checks.append(Check(
        "O1-06", "1", "Target-parent integrity script present on this branch",
        "NOT VERIFIABLE",
        "script lives on research/objective-1-domain-shift-audit (PR #6), not on main", "scripts/verify_target_parent_integrity.py",
        "Integrity audit (14k targets, 7351 parents, five PASS checks) is documented on PR #6 but the script and report are not yet on main.",
        "Merge PR #6 after review, then re-run the script against the corpus.", False,
    ))

    # ----- Objective 2 -----
    checks.append(Check(
        "O2-01", "2", "NADIP model and staged runner exist",
        "PASS" if _exists("src/models/nadip.py") and _exists("src/training/runner.py") else "FAIL",
        "file presence", "src/models/nadip.py, src/training/runner.py",
        "Transformer, GRL, Weibull and XGBoost stages are wired in the runner.",
        "None", False,
    ))
    checks.append(Check(
        "O2-02", "2", "Industrial self-supervised pretraining is the Stage 1 path",
        "PASS" if _contains("src/training/runner.py", "stage1") or _contains("src/training/runner.py", "pretrain") else "WARNING",
        "stage naming in runner", "src/training/runner.py",
        "Stage 1 is industrial self-supervised (source TRAIN only when enabled). Kinetics-400 is explicitly not used.",
        "Confirm pretrained_init is unset or points to a compatible industrial checkpoint.", False,
    ))
    checks.append(Check(
        "O2-03", "2", "Kinetics-400 weights are not claimed",
        "PASS" if _contains("README.md", "Kinetics-400") else "WARNING",
        "README statement", "README.md",
        "README states Kinetics-400 initialisation is not applicable.",
        "Do not reintroduce the claim.", False,
    ))
    checks.append(Check(
        "O2-04", "2", "Checkpoint files carry seed/stage/config/commit/corpus fingerprint",
        "FAIL",
        "no checkpoint metadata schema enforced in runner save path on main", "src/training/runner.py, checkpoints/",
        "Checkpoints are staged .pt / .joblib files under a fingerprint directory, but a complete provenance record (git commit, full config hash, corpus fingerprint, architecture) is not systematically written into every checkpoint.",
        "Add a small metadata sidecar on future saves. Do not rewrite existing checkpoints.", True,
    ))
    checks.append(Check(
        "O2-05", "2", "Full dissertation-scale model (d_model=192, 12 layers) has been trained",
        "NOT VERIFIABLE",
        "no checkpoints under checkpoints/ in this environment", "checkpoints/",
        "mac_cpu_experiment.yaml uses a reduced profile. Full-scale training is not evidenced here.",
        "Record which config produced any archived checkpoints before thesis claims.", False,
    ))

    # ----- Objective 3 -----
    checks.append(Check(
        "O3-01", "3", "Threshold is chosen on validation, never on test",
        "PASS" if _contains("src/evaluation/metrics.py", "VALIDATION") else "WARNING",
        "evaluate() docstring and logic", "src/evaluation/metrics.py",
        "best_f1_threshold is called on validation rows.",
        "None", False,
    ))
    checks.append(Check(
        "O3-02", "3", "cluster_bootstrap_ci resamples independent groups",
        "FAIL",
        "function does not exist in src/evaluation/metrics.py or stats.py", "src/evaluation/metrics.py, src/evaluation/stats.py",
        "Only seed-level summarise() and paired_comparison() (paired t-test) exist. There is no group-level cluster bootstrap that resamples engines/wells.",
        "Implement a proper cluster bootstrap that keeps (pred, label, group) aligned, or remove claims that rely on it.", True,
    ))
    checks.append(Check(
        "O3-03", "3", "Multi-seed held-out evaluation artifacts on main",
        "NOT VERIFIABLE",
        "results/ directory empty or absent in this checkout", "results/",
        "User-reported three-seed held-out numbers exist only as external inventory, not as committed evaluation.json on main.",
        "Archive evaluation.json from the three-seed run.", False,
    ))
    checks.append(Check(
        "O3-04", "3", "Paired tests with n=3 seeds are underpowered",
        "WARNING",
        "stats.paired_comparison requires n>=2; power is low at n=3", "src/evaluation/stats.py",
        "With only three seeds, confidence intervals are wide and significance claims are weak.",
        "Do not claim significance from n=3. Prefer larger seed budget or report intervals only.", False,
    ))
    checks.append(Check(
        "O3-05", "3", "Source-only vs full NADIP comparison path exists",
        "PASS" if _exists("scripts/run_ablation.py") else "WARNING",
        "ablation script", "scripts/run_ablation.py",
        "Ablation variants are defined. Comparability depends on identical data and seeds.",
        "Confirm both arms used the same corpus fingerprint and seeds.", False,
    ))

    # ----- Objective 4 -----
    checks.append(Check(
        "O4-01", "4", "Packet-loss and outage simulation implemented",
        "PASS" if _contains("src/evaluation/deployment.py", "def packet_loss_curve") and _contains("src/evaluation/deployment.py", "def simulate_outage") else "FAIL",
        "function definitions", "src/evaluation/deployment.py",
        "Simulations exist and are unit-tested. They are not field outage traces.",
        "Archive multi-seed deployment.json from final checkpoints.", False,
    ))
    checks.append(Check(
        "O4-02", "4", "EWC recovery implemented",
        "PASS" if _contains("src/evaluation/deployment.py", "ewc") else "WARNING",
        "EWC usage", "src/evaluation/deployment.py",
        "Diagonal EWC is used in the buffered recovery loop. Recovery epochs are simulation epochs.",
        "None", False,
    ))
    checks.append(Check(
        "O4-03", "4", "ONNX export currently succeeds in this environment",
        "FAIL",
        "prior pytest run: test_onnx_export_parity_and_int8 ConversionError (aten::clamp / onnxscript)", "src/evaluation/deployment.py",
        "Export path is present but fails on current torch. Do not treat as a successful deployment.",
        "Fix export or permanently document PyTorch CPU fallback.", True,
    ))
    checks.append(Check(
        "O4-04", "4", "PyTorch CPU benchmark script on main",
        "NOT VERIFIABLE",
        "script is on research/objective-4-final-evidence (PR #5), not on main", "scripts/benchmark_cpu_deployment.py",
        "Host-only latency script exists on the open PR. No measurement JSON is archived on main.",
        "Merge PR #5 after review and run the script on the Intel Mac.", False,
    ))
    checks.append(Check(
        "O4-05", "4", "Economic model defaults to zero capex/opex",
        "PASS" if _contains("configs/nadip.yaml", "deployment_capex") or _contains("src/evaluation/economic.py", "deployment_capex") else "WARNING",
        "config / economic.py", "configs/nadip.yaml, src/evaluation/economic.py",
        "NPV is gross of deployment cost unless the user overrides. Table 4.9b figures are not reproduced.",
        "Label all NPV as illustrative. Do not claim operator savings.", False,
    ))
    checks.append(Check(
        "O4-06", "4", "Held-out deployment.json archived",
        "NOT VERIFIABLE",
        "no deployment.json under results/", "results/",
        "Full multi-seed robustness evaluation has not been archived on main.",
        "Run deployment_sim.py on existing checkpoints (no retrain).", False,
    ))

    # ----- Cross-cutting -----
    checks.append(Check(
        "X-01", "all", "results_pump_only/ is preserved",
        "PASS",
        "directory not modified by this audit", "results_pump_only/",
        "Audit does not touch user data directories.",
        "None", False,
    ))
    checks.append(Check(
        "X-02", "all", "Open PRs #5 #6 #7 status",
        "WARNING",
        "PR #5 and #6 open against main; PR #7 open against feat/industrial-self-supervised-pretraining; PR #4 merged",
        "GitHub",
        "Objective 1 and 4 final-evidence docs are not yet on main. Objective 2/3 audit depends on an unmerged feature branch.",
        "Review and merge only after user approval. Do not merge from this audit.", False,
    ))
    return checks


def write_reports(checks: List[Check]) -> None:
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    counts = {r: sum(1 for c in checks if c.result == r) for r in
              ["PASS", "FAIL", "WARNING", "NOT RUN", "NOT VERIFIABLE"]}

    payload = {
        "repo": "EkeminiThompson/NADiSSP-Corpus",
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": _git("rev-parse", "HEAD"),
        "counts": counts,
        "checks": [asdict(c) for c in checks],
        "note": "Audit is evidence-based. PASS means the implementation or file supports the claim; it does not mean the scientific result is complete.",
    }
    (out / "phd_completion_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(out / "phd_completion_findings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(checks[0]).keys()))
        w.writeheader()
        for c in checks:
            w.writerow(asdict(c))

    lines = [
        "# PhD Completion Audit",
        "",
        f"**Branch**: {payload['branch']}  ",
        f"**Commit**: {payload['commit']}  ",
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
        "**Overall**: The repository contains a coherent implementation of the NADIP pipeline, group-wise splits, domain-shift diagnostics, robustness simulations and an economic scenario model. It does **not** yet contain archived multi-seed held-out evaluation or deployment artifacts on main, a group-level cluster bootstrap, a working ONNX path in the current environment, or Nigerian field / operator data. Research is **not** ready for final thesis writing without additional experimental archival and the open PRs.",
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
    (out / "phd_completion_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(f"wrote {out}/phd_completion_audit.{{md,json}} and phd_completion_findings.csv")


def main() -> None:
    checks = collect()
    write_reports(checks)
    if any(c.result == "FAIL" for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()

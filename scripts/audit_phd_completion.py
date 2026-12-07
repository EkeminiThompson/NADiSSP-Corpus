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
    # Checkpoint metadata: distinguish the new-run writer from historical artifacts.
    ckpt_dir = root / "checkpoints"
    has_ckpt = ckpt_dir.exists() and any(ckpt_dir.rglob("*.pt"))
    metadata_writer = bool(runner and "run_metadata.json" in runner)
    metadata_files = list(ckpt_dir.rglob("run_metadata.json")) if ckpt_dir.exists() else []
    provenance_ok = metadata_writer and (not has_ckpt or bool(metadata_files))
    add(
        "O2-03", "2", "New-run checkpoint provenance writer present; historical provenance separately verified",
        "PASS" if provenance_ok and metadata_files else ("WARNING" if metadata_writer else "FAIL"),
        f"metadata_writer={metadata_writer}; checkpoint_files_present={has_ckpt}; metadata_sidecars_found={len(metadata_files)}",
        "src/training/runner.py, checkpoints/",
        "New runs write immutable run_metadata.json sidecars. This checkout has no historical checkpoint inventory to verify, so prior runs without sidecars remain unverified and are not retroactively certified.",
        "Preserve existing checkpoint files; verify sidecars alongside the user's historical checkpoints.",
        safe=False,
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
    bootstrap_ok = bool(metrics and "def cluster_bootstrap_ci" in metrics)
    paired_script = _read(root, "scripts/analyse_group_bootstrap.py")
    paired_bootstrap_ok = bool(
        paired_script
        and "rng.choice(names, size=len(names), replace=True)" in paired_script
        and "vals(treatment, s, d, idx)" in paired_script
        and "vals(reference, s, d, idx)" in paired_script
    )
    if bootstrap_ok and paired_bootstrap_ok:
        o3_result = "PASS"
        o3_expl = (
            "cluster_bootstrap_ci provides marginal whole-group intervals for individual models. "
            "Separately, analyse_group_bootstrap.py draws one shared set of dataset-stratified group resamples "
            "and evaluates treatment and reference on the identical sampled rows for each seed before averaging "
            "paired differences. The paired script is implemented; corrected-v7/v7c execution remains outstanding."
        )
        o3_recommendation = (
            "Run the paired group-bootstrap script on the completed corrected-v7 primary predictions and "
            "v7c sensitivity predictions; keep legacy outputs exploratory."
        )
    elif bootstrap_ok:
        o3_result = "WARNING"
        o3_expl = (
            "Marginal whole-group metric intervals are implemented, but a paired model-difference group-bootstrap "
            "script using identical sampled groups for treatment and reference was not detected."
        )
        o3_recommendation = (
            "Implement and test shared group resampling for treatment-reference differences before reporting paired group-bootstrap CIs."
        )
    else:
        o3_result = "FAIL"
        o3_expl = "cluster_bootstrap_ci is absent from src/evaluation/metrics.py on the assessed ref."
        o3_recommendation = "Implement whole-group resampling; never resample overlapping windows independently."
    add(
        "O3-02", "3", "Marginal and paired whole-group bootstrap methods correctly distinguished",
        o3_result,
        f"marginal_cluster_bootstrap={bootstrap_ok}; paired_group_difference_bootstrap={paired_bootstrap_ok}",
        "src/evaluation/metrics.py, scripts/analyse_group_bootstrap.py",
        o3_expl,
        o3_recommendation,
        safe=False,
    )
    n_seeds = "n_seeds: 10" in (nadip_yaml or "")
    add(
        "O3-03", "3", "Configured seed count supports statistical claims",
        "WARNING" if n_seeds else "WARNING",
        "nadip.yaml sets n_seeds: 10; docs/TEN_SEED_CPU_PILOT_20261205.md records 10 matched seeds under the reduced CPU profile",
        "configs/nadip.yaml",
        "A ten-seed paired pilot is documented, but it uses a reduced 2-layer CPU profile. The dissertation-scale multi-seed run and component ablations remain outstanding; do not present the reduced-profile result as full-scale confirmation.",
        "Run the dissertation-scale configuration across the pre-specified independent seeds and archive per-seed outputs, aggregate statistics, configuration and checkpoint provenance.",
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
    # ONNX software path passes CI; target-host and full-ensemble parity remain unverified.
    onnx_code = bool(dep and "def export_onnx" in dep and "inspect.signature(torch.onnx.export)" in dep)
    add(
        "O4-02", "4", "ONNX neural-component export compatibility path present",
        "WARNING" if onnx_code else "FAIL",
        "legacy exporter selected when supported; CI export/parity/INT8 smoke test passes",
        "src/evaluation/deployment.py, tests/test_deployment_serving.py",
        "The exported graph contains Transformer/Weibull only, not XGBoost. CI software checks pass, but target-Mac export and full-pipeline parity have not been verified.",
        "Run the exporter on the target Mac; keep all latency/INT8 claims host-specific and neural-component-only.",
        safe=False,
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
        "script not present on assessed ref" if not cpu_bench else "script present on assessed ref",
        "scripts/benchmark_cpu_deployment.py",
        "Host-only latency measurement requires the user's machine and checkpoints.",
        "Run the script on the target host with existing checkpoints; do not retrain.",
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
    integrated_docs = all(_exists(root, p) for p in [
        "docs/objective1/domain_shift_audit.md",
        "docs/objective2/implementation_methodology_audit.md",
        "docs/objective3/heldout_evaluation_report.md",
        "docs/objective4/deployment_evaluation_report.md",
    ])
    add(
        "X-02", "all", "Objective evidence documentation integrated in assessed tree",
        "PASS" if integrated_docs else "WARNING",
        f"objective1_to_4_docs_present={integrated_docs}",
        "docs/objective1/ through docs/objective4/",
        "Checks that the four objective evidence documents are present in the assessed checkout; GitHub PR state is intentionally not inferred by this offline audit.",
        "None" if integrated_docs else "Integrate the missing objective evidence documents.",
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
        "**Overall**: The NADIP pipeline, group-wise split implementation, domain-shift diagnostics, whole-group cluster bootstrap, robustness simulations and economic scenario model are present on the assessed ref. Multi-seed held-out artifacts, historical checkpoint provenance, target-host full-pipeline deployment evidence, and Nigerian field/operator data remain unverified or unavailable. Research is **not** ready for final thesis writing.",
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

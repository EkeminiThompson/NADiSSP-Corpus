# Remediation Log — Comprehensive PhD Completion Audit

**Assessed source branch**: `research/comprehensive-phd-completion-audit` (merged into `main` through PR #8).  
**Date**: 2026-12-05 (updated)

## Safe fixes completed

1. **Audit script accepts `--root` and `--out`**  
   - Defect: tests ran against the real repository and could overwrite committed reports.  
   - Change: `collect(root)` and `write_reports(checks, out_dir, root)` are pure with respect to the caller-supplied paths. CLI defaults remain the real repo and `reports/`.

2. **Deeper checks**  
   - Inspect actual config values (`d_model`, `num_layers`, `n_seeds`, `deployment_capex`).  
   - Inspect stage entry points (`train_variant`, `best_f1_threshold` on val, estimator definitions).  
   - Distinguish missing artifacts (`NOT VERIFIABLE`) from defects (`FAIL`).  
   - Record git branch, commit and porcelain status.  
   - Do not mark preservation PASS without the directory being present.

3. **Complete, consistent reports**  
   - JSON contains the full `checks` array plus `counts` and `n_checks`.  
   - CSV contains every check.  
   - Markdown, JSON and CSV are regenerated from the same execution.

4. **Isolated unit tests**  
   - Temporary fixtures only.  
   - Assert exit status, report consistency, missing bootstrap, missing files, unavailable corpus, and that committed reports are not modified.

## Correction (final)

- **O3-02**: `cluster_bootstrap_ci` is integrated on `main` (`src/evaluation/metrics.py`). It resamples whole dataset/group clusters and produces marginal intervals. It does **not** provide paired group-bootstrap intervals for NADIP-minus-comparator differences or joint source/target paired resampling. The completion audit therefore distinguishes the implemented marginal bootstrap from the still-missing paired group-difference bootstrap.
- Audit scope is explicit: assessed ref is recorded; absence on main is not treated as absence on other branches.
- Reports regenerated from a clean working tree after the correction commit.

## Integration completed

The following existing PRs have been merged into `main` using merge commits (no squash merges):

| PR | Objective / scope | Merge commit |
|---|---|---|
| #2 | ESPset RUL and frequency augmentation | `fe53d36ad661ef3f7611edcd84b76aea96a30945` |
| #3 | Industrial self-supervised pretraining, NADIP and checkpoint provenance | `a2e822f0a1ebe7c22b606768c473d6e0e5565581` |
| #7 | Objectives 2–3 methodology and held-out evaluation audit | `de504fa4ce82a2078825a274f36a3f58fd43b341` |
| #5 | Objective 4 inference-only benchmark, deployment and economic evidence | `ed14160a5fc4ec82d4024043c67f0e6d59a6ba61` |
| #6 | Objective 1 domain-shift evidence and target-parent integrity | `3f3abd6c831eb9d32743c961cdacf69e43d075bd` |
| #8 | Comprehensive PhD completion audit and remediation checks | `6db45ecb195b3387893ad7c4afe266421ecbdb6e` |
| #9 | Final consistency corrections across objective documentation | `8529da3cb233630f6ee635186593d37960cb6f1d` |

All six PRs listed above, including PR #8 (comprehensive completion audit), were merged with GitHub merge commits. PR #8 merged on 2026-12-05; there are no outstanding PRs from this integration sequence.

## Verification and remaining evidence gates

- **CI:** full test suites passed on the final source trees for PR #2, #3, #5, #6, and #7. The PR #5 high-loss packet-loss assertion was updated to expect the documented edge-cache strategy; the edge-cache test also covers all-missing windows.
- **Objective 1:** the read-only multi-seed input-space report is integrated and restricted to held-out test rows. The user generated and validated the three-seed JSON locally on `data/processed_candidate_v5` on 2026-12-05; the result is not yet confirmed as a tracked repository artifact.
- **Objective 2:** new runs write immutable run metadata. Historical checkpoints without sidecars remain unverified; no retroactive provenance is claimed.
- **Objective 3:** whole-group cluster bootstrap is now on main. Its current intervals are marginal; paired group-bootstrap intervals for model differences are not implemented.
- **Objective 4:** inference-only loading and end-to-end CPU benchmark code are integrated. The multi-seed deployment JSON and host latency JSON still require the user's existing corpus and checkpoints. The exporter CI path passes, but target-Mac export and full-pipeline parity remain unverified; XGBoost is not included in ONNX.
- **Research limitations:** simulated target stressors are not Nigerian field telemetry. Economic results remain illustrative without operator cost data. Three-seed CPU-profile results remain exploratory and do not establish statistical superiority.

## Still outstanding before dissertation completion

1. Add the validated local `input_space_shift.json` to the evidence archive with its config, corpus path/provenance and seed list; do not describe the fixed-corpus composite MMD as a three-seed confidence interval.
2. Run and archive `deployment.json` and `cpu_deployment_benchmark.json` against existing checkpoints; do not retrain unless explicitly approved.
3. Verify run metadata against historical checkpoints and recover their original config/seed provenance where possible.
4. If the thesis requires paired model-difference uncertainty, implement a paired group bootstrap using identical sampled groups for both models.
5. Verify ONNX on the target Mac and retain the explicit neural-only/XGBoost exclusion; do not claim full ensemble parity.
6. Obtain Nigerian field telemetry and operator cost data before claiming field generalisation or measured operator savings.
7. Complete dissertation-scale evaluation on suitable compute, or formally scope the thesis around the exploratory reduced-scale evidence.

No raw data, processed corpora, checkpoints or existing evaluation outputs were modified by these cross-PR fixes.

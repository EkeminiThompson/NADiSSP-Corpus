# Objective 2 — reduced-scale empirical evaluation

**Status: COMPLETE (reduced-scale empirical ablation and seed reproducibility only).**

## Evidence archived

The existing experiment `experiments/20261205_reduced_cpu_ablation_v1/` contains:

- A manifest identifying the reduced-CPU protocol and corpus fingerprint.
- A seed-completion ledger with 14 variants and seeds 42–51, all marked `ok` (140/140 runs).
- An aggregate report with paired-seed contrasts, confidence intervals, effect sizes and p-values.

The experiment is a reduced-scale ablation, not the dissertation's full-scale confirmatory protocol. Its configuration uses a smaller model and shortened training schedule (for example, a 2-layer, 64-dimensional Transformer and short training stages).

## Interpretation

This evidence is sufficient to mark the **reduced-scale empirical ablation and reproducibility exercise** complete. It provides multi-seed benchmark evidence and an auditable record of the completed reduced-scale runs.

The results are domain- and metric-dependent. They must be reported as observed, including non-significant comparisons and metrics that do not improve. They do not establish universal predictive superiority.

## Explicit boundary

The corrected v7 primary and v7c sensitivity matrices (14 variants × 10 seeds each) were not found in the Colab repository and were not launched as full-scale confirmatory runs. Therefore:

- Do not label the v7/v7c confirmatory evaluation complete.
- Do not present the reduced-scale results as a substitute for the full-scale confirmatory protocol.
- Do not claim validation on Nigerian operator telemetry; the current target domain is simulated/benchmark data.
- If the thesis or supervisor requires full-scale confirmatory evidence, the v7/v7c matrices remain a separate future task.

## Source artifacts

- `experiments/20261205_reduced_cpu_ablation_v1/manifest.json`
- `experiments/20261205_reduced_cpu_ablation_v1/seed_completion.json`
- `experiments/20261205_reduced_cpu_ablation_v1/aggregate.json`

**Completion wording:** “Objective 2's reduced-scale, ten-seed empirical ablation and reproducibility evaluation was completed across 14 registered variants (140 successful runs). Full-scale v7/v7c confirmatory matrices and Nigerian field validation were not performed and are not claimed.”

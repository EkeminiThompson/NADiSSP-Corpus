# Objective 2 reduced-scale empirical evaluation — close-out

**Evidence cut-off: 8 December 2026**  
**Status: COMPLETE at the reduced-scale scope actually executed.**  
**Full-dissertation-scale corrected-v7/v7c confirmation: NOT COMPLETED.**

## 1. What was completed

The existing experiment directory `experiments/20261205_reduced_cpu_ablation_v1/` was audited in Colab without launching or repeating training.

The audit reported:

| Audit item | Result |
|---|---:|
| Planned variants represented | 14/14 |
| Run records discovered | 140 |
| Seeds shared by every variant | 42–51 (10 seeds) |
| Matched run records | 140/140 |
| Distinct corpus fingerprints in matched set | 1 |
| Distinct experiment fingerprints in matched set | 1 |
| Duplicate variant/seed records detected | 0 |
| Reduced-scale audit validation | PASS |

**Corpus fingerprint:** `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`  
**Experiment fingerprint:** `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`

The audit generated the following files in the Colab experiment directory:

- `objective2_run_manifest.csv`
- `objective2_metrics_by_run.csv`
- `objective2_metrics_summary.csv`
- `objective2_evidence_summary.json`
- `OBJECTIVE2_REDUCED_SCALE_EVALUATION.md`

The audit checked run-record readability, variant/seed identity, terminal status, finite overall AUPRC/F1 values, metric bounds, common corpus/experiment fingerprints and duplicate records. Non-finite RUL metrics were treated as unavailable, not replaced with zero.

**Important archival note:** the Colab output confirms that these files were generated in that runtime. Their presence in the durable Git repository must be verified separately before describing the CSV/JSON files as committed artifacts. This close-out record preserves the audit outcome and provenance fingerprints; it does not pretend that a transient Colab file is already in Git.

## 2. Interpretation

This closes the **reduced-scale Objective 2 empirical evaluation deliverable**: the predeclared 14-variant ablation set has ten common seeds and passed the run-record/metric audit.

The findings remain specific to the reduced-scale configuration, its corpus and its experiment fingerprint. They are not results from the dissertation-scale configuration in `configs/dissertation_full.yaml`, and they do not establish that the corrected-v7 or corrected-v7c full-scale matrices were run.

The audit is not, by itself, a fresh checkpoint hash/reload audit or an independent validation of every prediction file. Historical checkpoint-reload evidence is reported separately in the Objective 3 evidence audit and must not be conflated with this audit.

## 3. Scope explicitly not completed

The planned dissertation-scale programme comprised:

- 14 variants × 10 seeds = 140 runs on corrected v7;
- a separate 14 variants × 10 seeds = 140 runs on corrected v7c;
- 280 full-configuration runs in total.

That programme was not completed. The new 8 December output directory returned `not_run` for all 140 v7 variant/seed combinations. The corresponding full-scale v7c matrix was also not evidenced as completed.

No unexecuted run has been assigned a fabricated metric. No projection is presented as an observed result.

## 4. Resource limitation and thesis-ready wording

The full-scale matrix is being recorded as a resource-constrained limitation because the required compute and persistent storage were not financially available. This is a transparent scope limitation, not a claim that the full-scale protocol passed.

> Due to financial constraints and limited access to high-performance computing resources, the planned full-scale confirmatory evaluation across all model variants, random seeds and corrected corpus configurations could not be completed. The empirical evaluation therefore relies on the completed reduced-scale 14-variant, ten-seed experiment set. These results are reported at their actual experimental scale and are not represented as full-dissertation-scale corrected-v7/v7c findings. The absence of the full confirmatory matrices limits the strength of claims concerning performance at the dissertation configuration and the independent contribution of each framework component. Further evaluation with additional computational resources is recommended.

## 5. Objective 2 close-out status

| Component | Status |
|---|---|
| Framework implementation and experiment runner | Complete |
| Automated source/configuration readiness work | Complete as a software-readiness deliverable |
| Reduced-scale 14-variant × 10-seed empirical evaluation | **Complete** |
| Run-record and metric audit for 140/140 records | **Pass** |
| Full-dissertation-scale corrected-v7 matrix | Not completed; resource-limited |
| Full-dissertation-scale corrected-v7c matrix | Not completed; resource-limited |
| Nigerian operator-data validation | Not performed; external dependency |
| Intended edge-device/production validation | Not performed; separate Objective 4 dependency |

**Close-out decision:** mark the reduced-scale Objective 2 evaluation complete. Keep the full-scale corrected-v7/v7c confirmation and Nigerian field validation visibly outstanding. Do not claim that every broader dissertation research question has been fully validated.

## 6. Remaining work

1. Complete the thesis-wide evidence reconciliation and update result-dependent claims, tables, abstract and conclusion.
2. Resolve the asset-adaptation design-review question against the approved thesis proposal; do not add an unsupported mechanism after the fact.
3. Obtain ethics/data-use approval and representative de-identified Nigerian operator telemetry for independent external validation.
4. Complete intended edge-device and end-to-end deployment validation if required by the final Objective 4 protocol.
5. Treat the 280-run full-scale programme as a future extension contingent on funding, rather than an active training task under the current resource constraint.

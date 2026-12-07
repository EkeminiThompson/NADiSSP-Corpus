# NADiP — Nigerian-Adapted Domain-Invariant Prognostics

**NADiP — Nigerian-Adapted Domain-Invariant Prognostics**

Research code, dataset preparation and reproducible experiments for the dissertation:

> **Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets**

This repository implements a multi-stage industrial time-series learning framework and keeps non-temporal datasets in separate modality-specific experiments.

**Research status: 7 December 2026.** The corrected v7 and v7c corpora are built and fingerprint-verified. Objective A's full-group v7 primary and v7c sensitivity analyses have now both completed successfully: 1,999 paired group-label permutations were run for all 873 matched CMAPSS groups and all 151 matched 3W groups in each corpus. Both datasets returned permutation p=0.0005 in both representations. The v7/v7c outputs are available locally under `results/objective_a_domain_shift_v7/` and `results/objective_a_domain_shift_v7c/`; these generated result directories have not yet been independently validated or archived in Git. Objective A helper tests passed. The latest broader test run reported 188 passed, 1 failed and 5 errors; the failure/errors were attributable to the missing `onnx` dependency in the environment, not Objective A. A reduced GPU smoke test passed, and one full-configuration NADiP run completed on a Colab NVIDIA T4 without out-of-memory failure. The primary v7 matrix (14 variants × 10 seeds = 140 runs) and separate v7c sensitivity matrix (140 runs) are not evidenced as complete. No Nigerian operator field validation has been performed.

## 1. Current verified status

| Workstream | Verified status | Interpretation |
|---|---|---|
| Corrected v7 corpus | Built; fingerprint `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | Primary preprocessing |
| Corrected v7c corpus | Built; fingerprint `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | Window-centred sensitivity preprocessing |
| Cross-corpus audit | Non-feature arrays identical; no unintended differences in audited arrays | v7/v7c differ only in intended feature representation |
| Split integrity | Group-disjoint checks passed; source-training-only scaling | No parent group leakage detected in audited splits |
| Software tests | 187 passed | Software behaviour under the test suite; not empirical validation |
| Reduced GPU smoke | Passed on Colab T4 | CUDA execution and output plumbing |
| Full-config feasibility | One `full_nadip`, seed 42 completed; ~55m53s; no OOM | Feasibility only, not a 140-run matrix |
| Objective A implementation and reruns | All matched groups; 1,999 paired permutations; v7 and v7c both returned `status: ok` | CMAPSS: 873 groups; 3W: 151 groups; p=0.0005 for each dataset/representation. Outputs still require validation and archival |
| v7/v7c Objective A reruns | Executed successfully; validation pending | Both representations completed for CMAPSS and 3W with all matched groups; inspect manifests, consistency and output files before final interpretation |
| v7 confirmatory matrix | Not yet evidenced complete | 140 planned runs |
| v7c sensitivity matrix | Not yet evidenced complete | Separate 140 planned runs |
| Nigerian field validation | Not performed | Requires operator data and appropriate approvals |

See [the 6 December execution status](docs/evidence/EXECUTION_STATUS_20261206.md), [preprocessing correction](docs/PREPROCESSING_CORRECTION_20261206.md), [objective completion matrix](docs/OBJECTIVE_COMPLETION_MATRIX.md), [Objective A analysis protocol](docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md), and [Colab execution guide](docs/evidence/COLAB_EXECUTION_GUIDE.md).

## 2. Research design and model

The main temporal NADiP pipeline comprises:

1. Self-supervised source-domain industrial time-series pretraining.
2. Target-domain contrastive learning (SimCLR / NT-Xent).
3. Joint source/target training with gradient-reversal domain alignment.
4. A Weibull-modulated survival / remaining-useful-life head.
5. An XGBoost ensemble using learned embeddings and engineered features.

The full dissertation configuration is defined in `configs/dissertation_full.yaml`: 12 Transformer layers, `d_model=192`, and stage schedules of 50 / 100 / 50 / 20 epochs. The reduced configurations are for smoke tests or exploratory work and must not be reported as dissertation-scale results.

**Transfer-learning clarification:** Kinetics-400 is not used. It is a human-action video dataset and is not a compatible pretrained checkpoint for this sensor model. The implemented transfer-learning path is self-supervised industrial time-series pretraining on source-domain training windows. See [industrial pretraining protocol](docs/INDUSTRIAL_PRETRAINING_PROTOCOL.md).

## 3. Dataset boundaries

These datasets represent different modalities and tasks. Their results must not be pooled or described as interchangeable.

| Dataset | Role | Boundary |
|---|---|---|
| NASA CMAPSS FD001–FD004 | Main temporal source and RUL benchmark | Run-to-failure histories with RUL targets |
| Petrobras 3W 2.0.0 | Temporal event classification and domain heterogeneity | No RUL ground truth; source includes real and dataset-simulated instances |
| AI4I 2020 | Separate static/tabular classification experiment | Not a temporal history; no RUL |
| ESPset | Separate frequency-domain fault-diagnosis experiment | Spectra/features are not time series; no RUL |

The current temporal corpus uses CMAPSS and 3W. AI4I and ESPset remain separate modality-specific experiments. ESPset spectra must not be treated as ordered time-series observations.

The Nigerian-relevant target domain is simulated by applying configured stressors to held-out benchmark windows. It is not telemetry collected from Nigerian facilities and does not constitute independent field validation.

## 4. Corrected corpus and Objective A protocol

The corrected corpora were built from the same raw source data:

- **v7 — primary:** missing-aware 3W handling; fingerprint `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- **v7c — sensitivity:** missing-aware plus window-centred 3W representation; fingerprint `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.

The audit found the non-feature arrays identical across v7 and v7c, with no unintended differing arrays. Group isolation was checked for CMAPSS and 3W; no group crossed splits and no target-parent group/split mismatch was detected. Scaling is fitted on source-training data only.

Objective A compares source-training and target-training observations separately within CMAPSS and 3W. Its paired RBF-MMD permutation test now uses every matched equipment group by default (no implicit 300-group cap), with 1,999 permutations by default. An explicit `--mmd-max-groups N` cap is available for separately labelled resource-constrained sensitivity runs. The expected audited group counts are 873 matched CMAPSS groups and 151 matched 3W groups for the analysis population described in the current corpus audit; the rerun must confirm the actual counts from the restored corpus. With 1,999 permutations, the plus-one p-value resolution is 0.0005.

The corrected v7 analysis is primary; v7c is a sensitivity analysis. Their W3 representations differ, so raw MMD² values must not be compared as if they were computed in an identical feature space. See [Objective A protocol and commands](docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md). Both full-group runs have now completed successfully. Their reported results are: CMAPSS v7 MMD²=0.2494066276, p=0.0005, AUC=1.0000; CMAPSS v7c MMD²=0.2494066276, p=0.0005, AUC=1.0000; 3W v7 MMD²=0.0119303753, p=0.0005, AUC=0.996537; 3W v7c MMD²=0.7633234892, p=0.0005, AUC=0.994252. Each run used all 873 matched CMAPSS groups or all 151 matched 3W groups and 1,999 paired group swaps. The p-value of 0.0005 is the plus-one permutation resolution for 1,999 permutations. These are execution outputs, not yet independently validated results; the v7/v7c feature representations differ, so raw MMD² values across representations must not be treated as directly comparable. Output validation and archival remain outstanding.

## 5. Running the project

### Dataset acquisition (Codespaces)

Reproduce the raw-data setup with `python scripts/download_datasets.py --all`. For individual downloads, checksum rules, the pinned Petrobras 3W commit, ESPset handling and recovery instructions, see [Reproducible dataset acquisition](docs/DATASET_ACQUISITION.md). Run `python scripts/download_datasets.py --verify` to audit an existing `data/raw/` directory. Raw datasets remain excluded from Git.

Use Python 3.11 where possible and a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Build a corpus only after placing the required raw datasets under `data/raw/`. Keep raw data, processed arrays, checkpoints and experiment outputs outside Git unless a dataset licence and repository policy explicitly permit otherwise.

### Reduced smoke test

A smoke test checks execution plumbing only; it is not confirmatory evidence:

```bash
python scripts/run_experiment.py \
  --config configs/corpus_v7_missing_aware.yaml \
  --processed-dir data/processed_v7 \
  --output-dir experiments/smoke_v7 \
  --checkpoint-dir checkpoints/smoke_v7 \
  --seeds 42 --variants full_nadip source_only_transformer
```

### Objective A domain-shift analysis

After restoring the processed v7 and v7c corpora, run the two analyses separately. Use separate output directories and preserve prior exploratory results. The documented commands are in [Objective A analysis protocol](docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md). Do not proceed to final comparison or archive claims until both runs have completed and their manifests, group counts and permutation settings have been inspected.

### Full dissertation-scale protocol

Use a CUDA-enabled GPU and persistent storage. Follow [the Colab execution guide](docs/evidence/COLAB_EXECUTION_GUIDE.md). The v7 primary and v7c sensitivity matrices are separate 140-run programmes. They require separate output directories, checkpoint directories and manifests. Do not reuse the one-run feasibility-pilot directory as the full matrix directory.

The runner supports status inspection, resumption and aggregation. Resume with the exact same configuration, seeds and paths. A matrix is complete only when all 140 expected variant/seed records have reviewed terminal statuses, checkpoint integrity and reload checks are verified, and matched-seed plus group-bootstrap analyses have been generated.

## 6. Scientific reporting safeguards

- Do not describe benchmark-derived simulated target windows as Nigerian operator telemetry.
- Do not claim Nigerian field validation; none has been performed.
- Do not assign RUL targets to 3W, AI4I or ESPset where valid RUL labels are absent.
- Do not claim GRL or SimCLR benefit from the earlier reduced-scale results; no benefit was demonstrated there.
- The corrected full-configuration T4 pilot establishes that one full NADiP run can execute without OOM. It does not establish the full matrix results or model superiority.
- Report v7 as the primary corrected preprocessing and v7c as sensitivity analysis. Do not pool their results.
- Keep negative/null findings, uncertainty intervals, data provenance, configuration, seed lists and checkpoint hashes.
- Economics remain scenario analysis unless supported by operator cost data. Edge-device performance remains unverified until tested on the intended hardware.

The thesis document itself is not stored in this repository. Thesis text replacements are maintained separately in `dissertation_updates/`; revisit result-dependent passages after the corrected analyses and full confirmatory matrices. Do not insert unverified results.

## 7. Repository map

| Path | Purpose |
|---|---|
| `configs/` | Experiment configurations |
| `src/` | Data, model, training, evaluation and serving code |
| `scripts/` | Reproducible experiment entry points |
| `tests/` | Automated regression and integrity tests |
| `docs/` | Methodology, audits, execution and evidence records |
| `dissertation_updates/` | Thesis text replacements aligned to current evidence |
| `data/`, `results/`, `checkpoints/` | Local / persistent research data and outputs; not committed |

Start with [the thesis evidence index](docs/evidence/THESIS_EVIDENCE_INDEX.md) and [objective completion matrix](docs/OBJECTIVE_COMPLETION_MATRIX.md).

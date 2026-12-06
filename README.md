# NADiSSP-Corpus

**NADIP — Nigerian-Adapted Domain-Invariant Prognostics**

Research code and reproducible experiments for the dissertation:

> **Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets**

This repository implements a transfer-learning and domain-adaptation pipeline for heterogeneous industrial time-series data, alongside separate experiments for datasets with different modalities.

**Research status: 5 December 2026.** A matched 10-seed component ablation (140 runs) and Objective 1 diagnostics are
complete at **reduced scale**. The dissertation-scale experiment has **not** been run (no GPU), there is no Nigerian
field validation, and edge hardware is unmeasured. A passing test suite is not evidence that a research objective is met.

---

## 1. Current evidence (reduced scale)

Full record: [docs/EVIDENCE_20261205.md](docs/EVIDENCE_20261205.md). Tables and figures:
[experiments/20261205_reduced_report_v1](experiments/20261205_reduced_report_v1/tables.md).

| Held-out simulated target | Full NADIP | Source-only Transformer | Paired benefit [95% CI across seeds] |
|---|---:|---:|---:|
| AUPRC | 0.462 | 0.397 | +0.065 [+0.015, +0.115] |
| F1 | 0.445 | 0.395 | +0.050 [-0.013, +0.113] |
| RUL RMSE | 40.40 | 45.96 | +5.56 [-0.61, +11.73] |

- The pooled AUPRC gain depends on 3W. On CMAPSS alone it is +0.027 [-0.025, +0.079].
- The Weibull head improves target AUPRC; pretraining improves RUL; XGBoost improves RUL (its AUPRC gain is not
  robust to test-group resampling).
- **GRL and SimCLR show no demonstrated benefit at this scale.**
- Source and target stay linearly separable in the learned representation.
- Several variants detect 3W failures no better than chance.

The target domain is benchmark-derived and stressor-simulated. It is not Nigerian operator telemetry.

Earlier three-seed paired group-bootstrap run (historical, different corpus fingerprint `93a3b0c4ba5d6413`): the
analysis script `scripts/paired_group_bootstrap.py` is tracked and covered by `tests/test_paired_group_bootstrap.py`,
but that run's JSON output is not committed, so it cannot be reproduced from a clean checkout alone. Preserve the
original report.

## 2. Reproducing the evidence

    python scripts/run_experiment.py --config configs/reduced_cpu_ablation.yaml \
      --processed-dir data/processed_candidate_v5 --output-dir experiments/<new-dir> --checkpoint-dir checkpoints/<new-dir>

The command resumes if rerun; add `--shard 0/2` and `--shard 1/2` for two workers, then `--aggregate-only`.
Diagnostics: `scripts/run_objective1_diagnostics.py`; test-group intervals: `scripts/analyse_group_bootstrap.py`;
tables and figures: `scripts/make_experiment_report.py`. Full scale: [docs/FULL_SCALE_RUNBOOK.md](docs/FULL_SCALE_RUNBOOK.md).

Earlier pilots (kept for history, superseded where they differ):
[ten-seed Mac pilot](docs/TEN_SEED_CPU_PILOT_20261205.md); deployment measurements in [docs/objective4](docs/objective4/deployment_evaluation_report.md).

---

## 3. Method and pipeline

The main temporal pipeline comprises:

1. Source-domain self-supervised pretraining using masked reconstruction and contrastive learning.
2. Target-domain self-supervised contrastive adaptation (SimCLR/NT-Xent).
3. Joint source/target learning with gradient-reversal domain alignment.
4. A Weibull-modulated proportional-hazards survival/RUL head.
5. An XGBoost ensemble using learned embeddings and interpretable features.

The pipeline includes group-aware splitting, source-training-only normalisation, target-label retention controls, sensor-role-specific stressors, domain-shift diagnostics, explainability, economic scenario analysis, and deployment simulation.

| Area | Main implementation |
|---|---|
| Data loaders and temporal corpus | src/data/loaders.py, src/data/schema.py, src/data/sampling.py, corpus.py |
| Stressor generation | src/data/augmentation.py |
| Training stages and variants | src/training/runner.py, src/training/variants.py |
| NADIP model | src/models/nadip.py |
| Evaluation and statistical diagnostics | src/evaluation/ |
| Serving | src/serving/app.py, Dockerfile |
| Experiment configuration | configs/nadip.yaml |

Protocol safeguards:

- Splits are by unit/well/series group, not individual window.
- The normaliser is fitted on clean source-training windows only.
- Target-label retention is controlled by configuration; the default experiment retains 30% and masks the remainder.
- Stressors are applied only to sensor channels whose roles match the relevant perturbation.
- When target quotas exceed available source rows, augmented target views are sampled with replacement and retain source-parent mappings.
- The primary F1 threshold is selected using source-validation data. Target-validation threshold calibration is a secondary sensitivity analysis, not the primary label-free target result.

### Transfer-learning clarification

**Kinetics-400 is not used.** It is a human-action video dataset and is not a compatible pretrained checkpoint for this temporal sensor model. The implemented transfer-learning path is self-supervised industrial time-series pretraining on source-domain TRAIN windows. The no_pretrain variant removes that source-pretraining stage while retaining downstream target adaptation. See [docs/INDUSTRIAL_PRETRAINING_PROTOCOL.md](docs/INDUSTRIAL_PRETRAINING_PROTOCOL.md).

---

## 4. Dataset boundaries

The datasets do not all represent the same modality or prediction task. Do not combine their results as if they were interchangeable.

| Dataset | Role | Important boundary |
|---|---|---|
| NASA CMAPSS FD001–FD004 | Main temporal source/RUL benchmark | Current validated source of run-to-failure histories and RUL targets |
| Petrobras 3W | Temporal event classification/domain heterogeneity | Used for event classification; no RUL ground truth |
| AI4I 2020 | Separate static/tabular classification experiment | Product-instance rows, not temporal histories; no RUL |
| ESPset | Separate frequency-domain fault diagnosis; optional frequency-band input experiment | Spectra are not a time series; no RUL and no ordinary temporal target-domain adaptation |

ESPset contains vibration spectra and summary features. Row order within a pump is not a timeline. Its separate spectral experiment and optional frequency-band pathway must be reported as frequency-domain classification, not temporal prognostics. See docs/ALIGNMENT.md and the ESPset protocol/configuration.

The default Nigerian target domain is generated by applying configured stressors to held-out benchmark windows. It represents a reproducible simulation of selected Nigerian-relevant operating conditions; it is **not** telemetry collected from Nigerian facilities and is not independent field validation.

Raw datasets are not redistributed in this repository.

---

## 5. Reproducing experiments

Use Python 3.11 and a virtual environment. From the repository root:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    python -m pytest -q tests

Place required raw datasets under data/raw/ (or pass the supported raw-directory option). See the data layout below and configs/nadip.yaml.

### Build and audit a corpus

Use a new processed directory to preserve existing experiment data:

    python scripts/prepare_corpus.py --set paths.processed_dir=data/processed_candidate_v2
    python scripts/audit_corpus.py --processed-dir data/processed_candidate_v2

### Run experiments

These commands can train models and may be resource-intensive. Review the selected configuration, available compute, output paths, and checkpoint state before running:

    python scripts/run_ablation.py --seeds 10 --set paths.processed_dir=data/processed_candidate_v2
    python scripts/evaluate.py --set paths.processed_dir=data/processed_candidate_v2
    python scripts/run_economics.py
    python scripts/deployment_sim.py --set paths.processed_dir=data/processed_candidate_v2
    python scripts/make_figures.py

For a full orchestrated run:

    python scripts/run_all.py --set paths.processed_dir=data/processed_candidate_v2 --seeds 10

A smoke run checks plumbing only; it is not research evidence:

    python scripts/run_all.py --config configs/smoke.yaml --raw-dir <fixtures>

Configuration is in configs/nadip.yaml; override nested values with --set a.b=c. Each experiment should use a distinct output directory and archive its configuration, seed list, logs, metrics, and checkpoint provenance. Do not overwrite prior results to make a new run appear successful.

### Corrected deployment simulation using existing checkpoints — 5 December 2026

The corrected three-seed deployment simulation completed using the existing checkpoints for seeds 42, 43, and 44. No model retraining was performed. Report: `results/objective4_deployment_corrected_20261205/deployment.json`.

Protocol safeguards recorded in the artifact:

- Packet-loss inference is evaluated separately from outage adaptation.
- Outage adaptation uses a labelled target-validation buffer with supervised fine-tuning and EWC.
- Checkpoint selection uses group-disjoint target-validation groups and drifted-validation AUPRC.
- Held-out test labels were not used for model selection.
- The simulation uses 96 adaptation groups and 25 selection groups for the h24/h48/h72 scenarios; quarter-outage buffers are smaller and recorded per seed in the JSON artifact.

Three-seed mean ± sample SD for held-out test AUPRC:

| Outage scenario | Clean test | Validation-selected adapted test | Reconnection test |
|---|---:|---:|---:|
| 24 h | 0.4359 ± 0.0854 | 0.4958 ± 0.0360 | 0.4482 ± 0.0455 |
| 48 h | 0.4359 ± 0.0854 | 0.4444 ± 0.0660 | 0.4513 ± 0.0437 |
| 72 h | 0.4359 ± 0.0854 | 0.4438 ± 0.0651 | 0.4525 ± 0.0447 |
| Quarter | 0.4359 ± 0.0854 | 0.4234 ± 0.0427 | 0.4799 ± 0.0448 |

Recovery interpretation: h24, h48, and h72 met the configured recovery criterion at reconnection (epoch 0), before any adaptation epochs. For the quarter-outage scenario, two seeds did not meet the criterion; one met it after two adaptation epochs. Therefore, the results do **not** demonstrate consistent recovery from all outage scenarios.

All three transformer-Weibull neural components exported to ONNX. The XGBoost ensemble was not exported; this is not a full-stack ONNX deployment. The simulation is not field-observed Nigerian operational evidence and does not establish operational reliability, edge latency, economic benefit, or real-world outage recovery.

Reproduce with:

    python scripts/deployment_sim.py \
      --config configs/mac_cpu_experiment.yaml \
      --seeds 42 43 44 \
      --output-dir results/objective4_deployment_corrected_20261205 \
      --set paths.processed_dir=data/processed_candidate_v5 \
      --set paths.results_dir=results/nadip_mac_cpu_multiseed \
      --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

The full deployment test module passed 15/15 tests, and the full test suite passed 132/132 tests in 984.35 seconds. These tests establish tested software behaviour, not field performance.
### Additional target-Mac ONNX validation and deployment evidence — 5 December 2026

After the corrected simulation, the target Mac completed numerical parity checks and ONNX Runtime CPU latency measurements for seeds 42, 43, and 44. Machine-readable measurements are archived in [ONNX parity results](docs/objective4/onnx_parity_20261205.json) and [ONNX latency results](docs/objective4/onnx_latency_20261205.json). The packet-loss and outage interpretation is in [deployment simulation summary](docs/objective4/deployment_simulation_summary_20261205.md).

**Numerical parity (Transformer/Weibull neural component only):** maximum absolute RUL output differences were 3.81e-5–4.58e-5; maximum failure-probability differences were 1.79e-7–3.28e-7. Full held-out test AUPRC differences between PyTorch neural and ONNX neural outputs were 7.35e-9–1.12e-7 across the three seeds. The comparison uses the neural component on both sides; XGBoost is not included in the ONNX graph.

| Seed | ONNX mean latency | ONNX p95 latency | Throughput |
|---|---:|---:|---:|
| 42 | 1.379 ms | 2.379 ms | 725.06 sequences/s |
| 43 | 0.917 ms | 1.323 ms | 1,090.57 sequences/s |
| 44 | 1.010 ms | 1.650 ms | 990.03 sequences/s |

Latency used 200 repeats with 50-step, 41-channel inputs on macOS 10.15.8 x86_64. These are host measurements of the neural component only; they exclude XGBoost, FastAPI/network overhead, and edge hardware. They must not be compared directly with the separate 11.735 ms full PyTorch-plus-XGBoost benchmark as if they were the same inference path. INT8 quantization accuracy/latency was not measured on the target Mac.

**Packet loss:** at 50% simulated packet loss, AUPRC drops were 5.52%, 3.61%, and 4.76% for seeds 42, 43, and 44. **Outage:** quarter-outage adaptation results were mixed; two seeds did not meet the validation recovery criterion and one met it after two adaptation epochs. Recovery epoch zero in shorter scenarios means the reconnection validation score was already within 0.02 absolute AUPRC of clean validation, not instant operational adaptation. The outage procedure is supervised labelled-buffer fine-tuning with group-disjoint validation selection, not unsupervised self-learning.

These additions improve the software-level deployment evidence but do not establish production readiness, Nigerian field validity, edge-device performance, or full neural-plus-XGBoost ONNX serving.

---

## 6. Data layout

Datasets are not committed. Expected locations include:

    data/raw/
    ├── CMAPSS/
    │   ├── train_FD001.txt ... train_FD004.txt
    │   ├── test_FD001.txt  ... test_FD004.txt
    │   └── RUL_FD001.txt   ... RUL_FD004.txt
    ├── AI4I/
    │   └── ai4i2020.csv
    ├── 3W/
    │   └── dataset/<class>/...
    └── ESPset/
        ├── spectrum.csv
        └── features.csv

Use scripts/download_datasets.py for datasets supported by the download script. Use --verify where available to record SHA-256 checksums. Check each dataset's licence and terms before use or redistribution.

AI4I and ESPset are run separately from the main temporal pipeline:

    python scripts/ai4i_experiment.py
    python scripts/espset_experiment.py

---

## 7. Reporting and dissertation integrity

Do not describe the following as established findings:

- uniform superiority over the source-only Transformer (only the target AUPRC benefit excludes zero);
- completion of the full dissertation-scale protocol (not run);
- a benefit from GRL or SimCLR (none demonstrated);
- Nigerian operational validation from benchmark-derived simulated target data;
- measured savings from the illustrative economic scenario;
- measured edge-device latency when only host-device measurements or projections are available;
- Kinetics-400 pretraining or ESPset temporal/RUL evidence.

The economics discrepancy between dissertation Tables 4.9a and 4.9b is documented in docs/ALIGNMENT.md; the current implementation does not reproduce the larger figures quoted in the draft. Text in dissertation_updates/ was rewritten to match docs/EVIDENCE_20261205.md and must be updated again after any new run.

Before declaring the research complete, use docs/OBJECTIVE_COMPLETION_MATRIX.md as the release gate. A passing test suite establishes software behaviour under its tests; it does not, by itself, establish empirical completion of the PhD objectives.

---

## 8. Project structure

    configs/       Experiment configurations
    data/          Raw and processed data (not all tracked)
    src/           Data, model, training, evaluation and serving code
    scripts/       Reproducible experiment entry points
    tests/         Automated regression and integrity tests
    docs/          Methodology, alignment and completion criteria
    results/       Generated experiment outputs (may be local/untracked)
    checkpoints/   Model checkpoints (may be local/untracked)

For detailed implementation-to-dissertation mapping, consult docs/ALIGNMENT.md. For objective-level evidence and outstanding release requirements, consult docs/OBJECTIVE_COMPLETION_MATRIX.md.

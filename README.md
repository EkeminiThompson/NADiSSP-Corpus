# NADiSSP-Corpus

**NADIP — Nigerian-Adapted Domain-Invariant Prognostics**

Research code and reproducible experiments for the dissertation:

> **Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets**

This repository implements a transfer-learning and domain-adaptation pipeline for heterogeneous industrial time-series data, alongside separate experiments for datasets with different modalities.

**Research status: 5 December 2026.** Corpus integrity work, Objective 1 input-shift diagnostics, and an exploratory three-seed evaluation are recorded. The ten-seed evaluation and several confirmatory statistical and deployment checks are not complete. Software implementation is not, by itself, evidence that every research objective is empirically complete.

---

## 1. Evidence recorded to date

### Corpus and integrity

- Candidate corpus: **24,000 windows** — 10,000 source and 14,000 target.
- Window length: **50 steps**; unified input schema: **41 slots**.
- Reconstructed corpus/config fingerprint matched the expected fingerprint: **93a3b0c4ba5d6413**.
- Target-parent audit covered all 14,000 target rows and identified 7,351 unique source-parent rows. Parent-index range and dataset/group/split consistency checks passed.
- Augmented target windows are repeated views of source-parent observations, not additional independent assets. Parent reuse must be accounted for in analysis.

### Objective 1: input-space shift

- Recorded composite MMD: **0.4101081572**. This is a descriptive measurement on the fixed corpus, not a multi-seed uncertainty estimate.
- Seven seed-dependent stressor summaries are recorded.
- The reported MMD change from 0.3123 to 0.2538 is an **18.7% reduction**.

### Objectives 2–3: framework and exploratory evaluation

The current recorded evaluation covers three seeds, not the ten-seed protocol:

| Held-out target metric | Full NADIP (mean ± SD) | Source-only (mean) |
|---|---:|---:|
| AUPRC | 0.464 ± 0.078 | 0.430 |
| F1 | 0.483 ± 0.031 | 0.406 |
| RUL RMSE | 38.53 ± 5.73 | 43.57 |

RUL RMSE is evaluated on the valid CMAPSS RUL subset only. 3W does not provide RUL labels.

The paired three-seed confidence intervals include zero for all three full-NADIP versus source-only comparisons. These results are exploratory and **do not establish a statistically reliable improvement**. The comparison also changes multiple framework components; it is not a component-isolating causal ablation.

---

## 2. What is not yet established

The following items remain open and must not be described as completed:

1. **Ten-seed evaluation:** ten seeds are configured, but only three completed seeds are currently recorded.
2. **Paired group-bootstrap inference:** paired group-bootstrap confidence intervals for model differences remain outstanding. Marginal or unpaired summaries are not a substitute.
3. **Component ablations:** the current three-seed comparison does not isolate the causal contribution of each component. The planned multi-variant evaluation must be completed and interpreted.
4. **Objective 4 deployment evidence:** deployment simulation, host CPU latency/throughput/memory measurements, and ONNX export/parity need successful execution and archived outputs. ONNX export/parity concerns the neural component, not the complete neural-plus-XGBoost pipeline.
5. **Checkpoint provenance:** not every historical checkpoint has a provenance sidecar. A matching corpus/config fingerprint does not prove the exact Git commit that produced every historical weight file.
6. **Nigerian field validity:** the target domain is benchmark-derived and stressor-simulated. No ethics-approved, operator-supplied Nigerian facility telemetry has yet established external field validity.
7. **Economics:** the economic analysis is a scenario model. Zero default deployment CAPEX/OPEX and assumed incident-reduction efficacy are not measured commercial savings.

The objective-by-objective evidence gate is in [docs/OBJECTIVE_COMPLETION_MATRIX.md](docs/OBJECTIVE_COMPLETION_MATRIX.md). Implementation choices and dissertation inconsistencies are documented in [docs/ALIGNMENT.md](docs/ALIGNMENT.md).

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

### Next deployment check using existing checkpoints

The next recorded deployment-validation step is to run the deployment simulation against the existing three-seed checkpoints. First pull current main and verify that the configured checkpoint files exist. This is an evaluation/simulation step; it does **not** train a model:

    python scripts/deployment_sim.py \
      --config configs/mac_cpu_experiment.yaml \
      --seeds 42 43 44 \
      --output-dir results/objective4_deployment_final_20261205 \
      --set paths.processed_dir=data/processed_candidate_v5 \
      --set paths.results_dir=results/nadip_mac_cpu_multiseed \
      --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

Expected report: results/objective4_deployment_final_20261205/deployment.json. If a required checkpoint is missing, stop and record the missing artifact; do not silently retrain or substitute another checkpoint. If the output directory already exists, choose a new unique directory rather than overwriting it.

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

- statistically significant superiority based on the current three-seed comparison;
- completion of the ten-seed protocol or paired group-bootstrap analysis;
- causal attribution to individual NADIP components without component-isolating experiments;
- Nigerian operational validation from benchmark-derived simulated target data;
- measured savings from the illustrative economic scenario;
- measured edge-device latency when only host-device measurements or projections are available;
- Kinetics-400 pretraining or ESPset temporal/RUL evidence.

The economics discrepancy between dissertation Tables 4.9a and 4.9b is documented in docs/ALIGNMENT.md; the current implementation does not reproduce the larger figures quoted in the draft. Earlier text in dissertation_updates/ is draft material and must be reconciled with archived experiment outputs before being used in the dissertation.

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

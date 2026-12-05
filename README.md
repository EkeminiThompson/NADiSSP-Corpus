# NADiSSP-Corpus

**NADIP — Nigerian-Adapted Domain-Invariant Prognostics**

Research code and reproducible experiments for the dissertation:

> **Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets**

This repository implements a transfer-learning and domain-adaptation pipeline for heterogeneous industrial time-series data, alongside separate experiments for datasets with different modalities.

**Research status: 5 December 2026.** Corpus integrity work, Objective 1 diagnostics, a three-seed exploratory comparison, and a completed ten-seed paired evaluation under the reduced Mac CPU profile are recorded. The ten-seed result is promising pilot evidence, not the full dissertation-scale experiment. Component ablations, complete deployment evidence, external Nigerian field validation, and final provenance archival remain outstanding. Software implementation is not, by itself, evidence that every research objective is empirically complete.

---

## 1. Evidence recorded to date

### Corpus and integrity

- Candidate corpus: **24,000 windows** — 10,000 source and 14,000 target.
- Window length: **50 steps**; unified input schema: **41 slots**.
- Verified processed-corpus content fingerprint for the 24,000-window ten-seed pilot: **b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d**. Configuration/run fingerprints are separate identifiers and must not be substituted for the corpus fingerprint.
- Target-parent audit covered all 14,000 target rows and identified 7,351 unique source-parent rows. Parent-index range and dataset/group/split consistency checks passed.
- Augmented target windows are repeated views of source-parent observations, not additional independent assets. Parent reuse must be accounted for in analysis.

### Objective 1: input-space shift

- Recorded composite MMD: **0.4101081572**. This is a descriptive measurement on the fixed corpus, not a multi-seed uncertainty estimate.
- Seven seed-dependent stressor summaries are recorded.
- The reported MMD change from 0.3123 to 0.2538 is an **18.7% reduction**.

### Objectives 2–3: framework and exploratory evaluation

The earlier exploratory evaluation below covers three seeds; it is distinct from the completed ten-seed reduced-CPU paired pilot documented in the next section:

| Held-out target metric | Full NADIP (mean ± SD) | Source-only (mean) |
|---|---:|---:|
| AUPRC | 0.464 ± 0.078 | 0.430 |
| F1 | 0.483 ± 0.031 | 0.406 |
| RUL RMSE | 38.53 ± 5.73 | 43.57 |

RUL RMSE is evaluated on the valid CMAPSS RUL subset only. 3W does not provide RUL labels.

The earlier across-seed paired confidence intervals include zero for all three full-NADIP versus source-only comparisons. These across-seed intervals and the conditional within-seed group-bootstrap intervals answer different uncertainty questions. Taken together, the evidence is exploratory and **does not establish uniform superiority**. The comparison also changes multiple framework components; it is not a component-isolating causal ablation.


### Ten-seed paired confirmatory evaluation

`scripts/run_ten_seed_evaluation.py` evaluates full NADIP against the source-only Transformer on identical explicit seed IDs. It uses the existing configured checkpoint root and the same configuration/corpus fingerprint as training, so completed stages can be resumed. Per-seed outputs are written to a separate directory; the existing exploratory and paired-bootstrap artifacts are not overwritten.

The primary fault-classification threshold is selected on source-validation labels and frozen before held-out test evaluation. Target-test labels are not used for threshold selection. The aggregate reports matched-seed paired comparisons for overall and target-domain AUPRC, F1, and RUL RMSE. Positive effects in `paired_effects_favouring_full_nadip` favour full NADIP; for RUL RMSE this is source-only RMSE minus full NADIP RMSE.

Check progress without training:

    python scripts/run_ten_seed_evaluation.py \
      --config configs/mac_cpu_experiment.yaml \
      --seeds 42 43 44 45 46 47 48 49 50 51 \
      --status-only \
      --set paths.processed_dir=data/processed_candidate_v5 \
      --set paths.results_dir=results/nadip_mac_cpu_multiseed \
      --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed \
      --output-dir results/nadip_mac_cpu_multiseed/ten_seed_confirmatory_20261205

Run or resume the evaluation:

    python scripts/run_ten_seed_evaluation.py \
      --config configs/mac_cpu_experiment.yaml \
      --seeds 42 43 44 45 46 47 48 49 50 51 \
      --set paths.processed_dir=data/processed_candidate_v5 \
      --set paths.results_dir=results/nadip_mac_cpu_multiseed \
      --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed \
      --output-dir results/nadip_mac_cpu_multiseed/ten_seed_confirmatory_20261205

Outputs include one JSON file per variant/seed, `aggregate.partial.json` during execution, and `aggregate.json` at completion. `ten_seed_confirmatory_complete` is true only when all ten requested seeds have valid paired results for both variants. A run using `mac_cpu_experiment.yaml` is a resource-constrained CPU-profile experiment and must be labelled accordingly; it is not equivalent to the full dissertation-scale configuration.

### Ten-seed paired evaluation: reduced CPU-profile pilot

A ten-seed paired evaluation (seeds 42–51) is complete for full NADIP versus the source-only Transformer using `configs/mac_cpu_experiment.yaml`. All 20 per-variant/per-seed records completed with matching corpus and configuration fingerprints. The run reports 4,898 overall test observations, including 2,859 target observations across 307 groups. Threshold selection used source-validation labels and was frozen before test evaluation.

| Held-out target metric | Full NADIP mean | Source-only mean | Paired benefit (95% CI) | Holm-adjusted p |
|---|---:|---:|---:|---:|
| AUPRC | **0.4657** | 0.4028 | +0.0629 [0.0308, 0.0949] | 0.0065 |
| F1 | **0.4732** | 0.4003 | +0.0730 [0.0276, 0.1183] | 0.0163 |
| RUL RMSE | **40.90** | 46.99 | +6.09 [1.07, 11.11] | 0.0254 |

The six overall/target paired comparisons also remain below 0.05 after Holm correction. Full results, confidence intervals, effect sizes, protocol details, and limitations are documented in [docs/TEN_SEED_CPU_PILOT_20261205.md](docs/TEN_SEED_CPU_PILOT_20261205.md).

**Interpretation:** this supports a repeatable mean benefit under the tested reduced CPU profile. That profile uses a 2-layer, 64-dimensional Transformer and short training schedules; it is explicitly exploratory and is not the dissertation-scale protocol. The comparison is full framework versus source-only Transformer, not a component-isolating ablation. The target domain is simulated from benchmark data, not Nigerian operator telemetry.

The raw per-seed JSON records and aggregate remain in the local experiment output directory and have not yet been archived in Git. Preserve them and archive exact code/checkpoint provenance before final publication.

### Paired group-bootstrap comparison: NADIP vs source-only — 5 December 2026

A paired group-bootstrap evaluation compared full NADIP with the source-only transformer using existing checkpoints for seeds 42, 43, and 44. No model retraining was performed.

**Evaluation protocol**

- Target held-out test set: **2,859 rows across 307 groups**.
- Corpus fingerprint: `93a3b0c4ba5d6413`.
- **2,000 paired group-bootstrap replicates per seed**; all replicates were valid for every metric and seed.
- Both models were evaluated on identical test rows and shared group resamples.
- Each model used its own frozen threshold selected on source-validation data.
- Target-test labels were not used for threshold selection.
- Existing full NADIP stages 1–5 and source-only stage 3 checkpoints were resumed.

Difference conventions: AUPRC and F1 are full NADIP minus source-only; RUL RMSE benefit is source-only minus full NADIP. Positive values favour NADIP.

| Seed | AUPRC difference (95% CI) | F1 difference (95% CI) | RUL RMSE benefit (95% CI) |
|---|---:|---:|---:|
| 42 | +0.0602 [0.0118, 0.1089] | +0.0474 [-0.0101, 0.1094] | -2.2617 [-2.8888, -1.6663] |
| 43 | +0.0168 [-0.0853, 0.1171] | +0.0518 [0.0158, 0.0925] | +4.7472 [4.0830, 5.3873] |
| 44 | +0.0364 [-0.0190, 0.1009] | +0.1340 [0.0646, 0.2128] | +12.5981 [10.1640, 14.7852] |

**Interpretation and limits**

- AUPRC intervals exclude zero for seed 42 only.
- F1 intervals exclude zero for seeds 43 and 44.
- RUL RMSE favours source-only for seed 42 and NADIP for seeds 43 and 44.
- Performance direction and magnitude vary across seeds and metrics.
- These intervals quantify group-resampling uncertainty conditional on each trained seed. They are not uncertainty intervals over random initialisations and do not replace across-seed uncertainty analysis.
- The results do not establish uniform superiority across seeds or metrics.
- The target data are benchmark-derived and stressor-simulated; this is not validation on Nigerian operator field telemetry.

Machine-readable report: `results/paired_group_bootstrap_20261205/paired_group_bootstrap.json`. The analysis script (`scripts/paired_group_bootstrap.py`) is tracked in this repository. The run's JSON output is not committed, and no dedicated regression-test module for this script is currently present under `tests/`; preserve the original report and add focused tests before treating this historical run as independently reproducible from a clean checkout.

---

## 2. What is not yet established

The following items remain open and must not be described as completed:

1. **Full dissertation-scale evaluation:** the reduced CPU-profile ten-seed pilot is complete, but the full dissertation-scale architecture, training schedule, and compute protocol remain unrun.
2. **Complementary uncertainty analysis:** the ten-seed paired across-seed comparison is complete for full NADIP versus source-only Transformer. Component-isolating ablations and paired group-bootstrap intervals remain separate requirements; across-seed intervals and within-seed group-resampling intervals answer different questions.
3. **Component ablations:** the current three-seed comparison does not isolate the causal contribution of each component. The planned multi-variant evaluation must be completed and interpreted.
4. **Objective 4 deployment evidence:** the corrected three-seed deployment simulation, neural-component ONNX software checks, and host-only CPU inference measurement are recorded in `docs/objective4/deployment_evaluation_report.md`. On the Mac, batch-one end-to-end PyTorch-plus-XGBoost inference measured 11.735 ms mean, 12.779 ms p95, 85.22 sequences/s, and 433.29 MB peak process RSS. Intended edge hardware, target-Mac ONNX/INT8 parity, full FastAPI/network latency, and full neural-plus-XGBoost ONNX serving remain outstanding. ONNX export covers the Transformer-Weibull neural component only; the XGBoost ensemble is not exported.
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

- uniform or statistically conclusive superiority based on the current three-seed comparison;
- completion of the full dissertation-scale ten-seed protocol: the reduced CPU-profile ten-seed pilot is complete, but the intended full-scale architecture/schedule and its confirmatory results remain outstanding;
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

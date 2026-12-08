# NADiSSP-Corpus: Transfer Learning and Domain Adaptation for Predictive Maintenance in Nigerian Oil and Gas

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972020.svg)](https://doi.org/10.5281/zenodo.24972020)
[![NADiP tests](https://github.com/EkeminiThompson/NADiSSP-Corpus/actions/workflows/tests.yml/badge.svg)](https://github.com/EkeminiThompson/NADiSSP-Corpus/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![Project page](https://img.shields.io/badge/project-page-informational)](https://ekeminithompson.github.io/NADiSSP-Corpus/)

**NADiP (Nigerian-Adapted Domain-Invariant Prognostics)** is an open, reproducible research codebase for **remaining useful life (RUL) prediction and predictive maintenance** on industrial time series. It combines self-supervised pretraining, SimCLR contrastive learning, gradient-reversal **domain adaptation**, a Weibull survival head and an XGBoost ensemble, evaluated on NASA C-MAPSS, Petrobras 3W, AI4I 2020 and ESPset benchmarks, with a Nigerian oil and gas deployment scenario. Nigerian conditions are simulated from benchmark data; no operator field validation is claimed.

**Keywords:** predictive maintenance, remaining useful life, transfer learning, domain adaptation, prognostics and health management (PHM), industrial time series, oil and gas, Nigeria, reproducible research.

**Cite:** use the version-specific Zenodo DOI for this release: [10.5281/zenodo.24972020](https://doi.org/10.5281/zenodo.24972020) (NADiSSP-Corpus v0.1.0). See [`CITATION.cff`](CITATION.cff) and GitHub's "Cite this repository" button for citation metadata. Author: Ekemini Thompson, Nnamdi Azikiwe University.

## NADiP: Nigerian-Adapted Domain-Invariant Prognostics

Research code, dataset preparation and reproducible experiments for the dissertation:

> **Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets**

This repository implements a multi-stage industrial time-series learning framework and keeps non-temporal datasets in separate modality-specific experiments.

### What “heterogeneous oil and gas assets” means in this thesis

Here, **heterogeneous** refers to meaningful differences among industrial assets and their data: equipment classes (such as pumps, compressors, turbines and wells), operating regimes, instrumentation and sensor channels, telemetry quality/sampling, and the statistical distributions associated with different sites or asset populations. These differences can make a model trained on one asset or operating domain unreliable when transferred to another.

The term defines the research problem and intended Nigerian application context; it is not a claim that a representative Nigerian operator dataset has already been collected or validated. The current evidence uses public benchmarks (NASA CMAPSS, Petrobras 3W, AI4I 2020 and ESPset) with distinct task and modality boundaries. The main temporal NADiP pipeline uses CMAPSS and 3W; AI4I is a separate tabular experiment and ESPset a separate spectral experiment. Nigerian-relevant temporal target conditions are benchmark-derived simulations, not Nigerian operator telemetry. Independent Nigerian field validation remains outstanding. See [the operational definition and title-scope note](docs/HETEROGENEITY_TITLE_SCOPE_20261208.md).




## Researcher, authorship and original contribution

**Researcher and author:** Ekemini Thompson · [ORCID: 0009-0006-0072-3905](https://orcid.org/0009-0006-0072-3905) · Nnamdi Azikiwe University, Awka, Nigeria.

NADiSSP-Corpus is the research software and evidence archive developed by Ekemini Thompson in support of the doctoral study **“Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets.”** The work is an original, integrated research programme—not merely a collection of benchmark scripts. Its scholarly contribution lies in the design and implementation of the NADiP framework; the operationalisation of physically motivated disturbances and sensor-vulnerability mappings; modality-aware treatment of heterogeneous industrial datasets; group-aware domain-shift, ablation and uncertainty-analysis methods; a reproducible Nigerian-context economic scenario model; and a serving prototype with measured host-computing and simulated-resilience evaluation.

The contribution is substantial and should be assessed across the complete research artefact: conceptual framework, methods, software implementation, experimental protocols, empirical analyses, evidence audits, computational evaluation and thesis-facing synthesis. The results are reported at their demonstrated scale. In particular, the reduced-scale Objective 2 evaluation is not presented as the uncompleted corrected-v7/v7c full-scale campaign, benchmark-derived Nigerian conditions are not described as operator telemetry, and host/simulation results are not represented as production or field validation. These boundaries strengthen the defensibility of the contribution; they do not erase the work already completed.

See [Contributions to Knowledge](docs/CONTRIBUTIONS_TO_KNOWLEDGE_20261208.md), the [final research close-out](docs/FINAL_RESEARCH_CLOSEOUT_20261208.md), and the [paper-ready research positioning statement](papers/RESEARCH_CONTRIBUTION_POSITIONING_20261208.md).

**Research status: 8 December 2026 — final evidence reconciliation.** Objective A is complete; Objective 2's framework implementation and 140-run reduced-scale empirical evaluation are complete at that scale; Objective 3's independent evidence audit and extraction deliverable are complete; Objective 4's computational robustness and deployment-feasibility evaluation is complete within the benchmark/simulation scope. The corrected-v7/v7c full-scale 280-run programme was not completed because of funding and compute/storage constraints. Independent Nigerian operator-data validation, intended edge-device testing and production/operational validation remain future external-validation work, not completed claims. The original Google Drive workspace contains partial seed-42 v7 runs and the corrected-corpus archive; these are not a completed full-scale matrix. See `docs/FINAL_RESEARCH_CLOSEOUT_20261208.md` and `docs/evidence/EXECUTION_STATUS_20261208.md`.

## 1. Current verified status

| Workstream | Verified status | Interpretation |
|---|---|---|
| Corrected v7 corpus | Built; fingerprint `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | Primary preprocessing |
| Corrected v7c corpus | Built; fingerprint `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | Window-centred sensitivity preprocessing |
| Cross-corpus audit | Passed | Non-feature arrays identical; no unintended differences in audited arrays |
| Group/split integrity | Passed for audited corpora | Group-disjoint checks and target-parent integrity checks completed |
| Objective A analysis | Complete | v7 primary and v7c sensitivity; all matched groups; 1,999 paired permutations |
| Objective A reproducibility audit | Passed, 7 Dec 2026 | Both analyses rerun with seed 42; JSON metrics, feature CSVs and missingness CSVs reproduced exactly |
| Objective A archival | Complete | Checksummed archive, original/replay outputs, validation report and provenance committed under `results/objective_a_archive_20261207/` |
| Software tests | Objective A focused tests passed; latest broader run: 188 passed, 1 failed, 5 errors | The single failure and five errors were caused by missing `onnx` in that environment, outside Objective A |
| Full-config feasibility | One `full_nadip`, seed 42 completed on Colab T4 | Feasibility only; not a 140-run matrix |
| Objective 4 checkpoint archive audit | PASS, 7 Dec 2026 | 91 SHA-256 manifest entries verified; ten-seed metadata audit passed for config `8feca1f4694f1847`; archive merged to `main`. This is an integrity audit, not full Objective 4 validation |
| v7 confirmatory matrix | Not evidenced complete | 14 variants × 10 seeds = 140 runs |
| v7c sensitivity matrix | Not evidenced complete | Separate 140-run programme |
| Nigerian field validation | Not performed | Requires operator data and appropriate approvals |

## 2. Objective A: verified results

Objective A compares source-training and target-training observations separately within CMAPSS and 3W. The paired RBF-MMD permutation test uses every matched equipment group, with no implicit group cap, and 1,999 paired group-label permutations. The complementary domain classifier uses five group-disjoint splits.

| Corpus | Dataset | Matched groups | MMD² | Permutation p | Domain-classifier AUC |
|---|---:|---:|---:|---:|---:|
| v7 (primary) | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7 (primary) | 3W | 151 | 0.0119303753 | 0.0005 | 0.996537 |
| v7c (sensitivity) | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7c (sensitivity) | 3W | 151 | 0.7633234892 | 0.0005 | 0.994252 |

All four analyses used 1,999 permutations and all available matched groups. The plus-one permutation estimate has minimum resolution (1/(1999+1)=0.0005); therefore p=0.0005 is the resolution floor, not a zero probability. AUC values near 1 indicate strong source/target domain separability; they do not establish predictive-maintenance accuracy or adaptation benefit.

The v7 and v7c 3W feature representations differ. Their raw MMD² values must not be compared directly as though they were calculated in the same feature space. CMAPSS v7/v7c MMD² and p-values, and CMAPSS feature-level outputs, reproduced consistently.

### Reproducibility evidence

The audit recorded:
- Colab repository commit: `f822a16fa1fb377ca757a72079132b85eeb2350e`
- Analysis script SHA-256: `79b6f29caf3c2c835010f2457d16726034b01f7ee9b2855286cdaf9163fe4f41`
- v7 corpus fingerprint: `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`
- v7c corpus fingerprint: `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`
- Validation report: `results/objective_a_validation_report_20261207_082935.txt`
- Replay directories: `results/objective_a_validation_replay_v7_20261207_082935/` and `results/objective_a_validation_replay_v7c_20261207_082935/`

The replay reproduced the original JSON metrics exactly for all four dataset/representation combinations. Both `feature_shift.csv` and `raw_missingness.csv` reproduced for v7 and v7c. The audit completed successfully. The generated outputs and provenance are now preserved in the committed repository archive at `results/objective_a_archive_20261207/`.

The checksummed evidence package has already been created and pushed. Do not rerun `python scripts/archive_objective_a.py` against the existing archive directory; it is intentionally non-overwriting. The archive deliberately excludes the full processed corpus arrays.

## 3. Research design and model

The main temporal NADiP pipeline comprises:
1. Self-supervised source-domain industrial time-series pretraining.
2. Target-domain contrastive learning (SimCLR / NT-Xent).
3. Joint source/target training with gradient-reversal domain alignment.
4. A Weibull-modulated survival / remaining-useful-life head.
5. An XGBoost ensemble using learned embeddings and engineered features.

The full dissertation configuration is defined in `configs/dissertation_full.yaml`: 12 Transformer layers, `d_model=192`, and stage schedules of 50 / 100 / 50 / 20 epochs. Reduced configurations are for smoke tests or exploratory work and must not be reported as dissertation-scale results.

**Transfer-learning clarification:** Kinetics-400 is not used. It is a human-action video dataset and is not a compatible pretrained checkpoint for this sensor model. The implemented transfer-learning path is self-supervised industrial time-series pretraining on source-domain training windows.

## 4. Dataset boundaries

| Dataset | Role | Boundary |
|---|---|---|
| NASA CMAPSS FD001–FD004 | Main temporal source and RUL benchmark | Run-to-failure histories with RUL targets |
| Petrobras 3W 2.0.0 | Temporal event classification and domain heterogeneity | No RUL ground truth; source includes real and dataset-simulated instances |
| AI4I 2020 | Separate static/tabular classification experiment | Not a temporal history; no RUL |
| ESPset | Separate frequency-domain fault-diagnosis experiment | Spectra/features are not time series; no RUL |

The current temporal corpus uses CMAPSS and 3W. AI4I and ESPset remain separate modality-specific experiments. ESPset spectra must not be treated as ordered time-series observations. The Nigerian-relevant target domain is simulated by applying configured stressors to held-out benchmark windows; it is not telemetry collected from Nigerian facilities and is not independent field validation.

## 5. Running the project

Use Python 3.11 where possible and a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Build a corpus only after placing the required raw datasets under `data/raw/`. Raw data, processed arrays, checkpoints and generated experiment outputs should remain outside Git unless the dataset licence and repository policy explicitly permit otherwise.

### Objective A commands

```bash
python scripts/analyse_domain_shift.py \
  --processed-dir data/processed_v7 \
  --output-dir results/objective_a_domain_shift_v7 \
  --datasets cmapss w3 --permutations 1999 \
  --mmd-max-groups 0 --seed 42

python scripts/analyse_domain_shift.py \
  --processed-dir data/processed_v7c \
  --output-dir results/objective_a_domain_shift_v7c \
  --datasets cmapss w3 --permutations 1999 \
  --mmd-max-groups 0 --seed 42
```

See [Objective A protocol](docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md) for the method, interpretation safeguards and validation evidence.

### Objective 2 framework readiness audit

Run the automated source/configuration audit and full test suite (when required dependencies are available):

```bash
python scripts/objective2_readiness.py
```

Use `--skip-tests` for a source/configuration-only pass. Reports are written to `results/objective2_readiness/`. The script does not train models, alter architecture, or launch either 140-run matrix. See [Objective 2 automation notes](docs/OBJECTIVE2_AUTOMATION.md) for scope and the explicit asset-adaptation design-review item.

### Objective 3 held-out evidence audit

The independent audit of held-out experimental evidence and thesis performance claims is complete. The extraction package read 13/13 expected source files and passed all 11 validation checks. The archived reduced-scale ablation covers 14 variants × ten seeds; checkpoint reload reproduced 140/140 runs with zero differences across 560 compared metrics. A 1,000-replicate held-out group bootstrap covers 307 groups and 2,859 rows.

The evidence supports carefully qualified reporting of the historical reduced-scale results. It does not establish corrected-v7 full-scale superiority, a general benefit from GRL or SimCLR alone, domain invariance, or Nigerian field validity. The AI4I experiment is static/tabular and its third-party mirror bytes were not verified against UCI. See [Objective 3 evidence audit](docs/OBJECTIVE3_EVIDENCE_AUDIT.md), the [extraction report](experiments/objective3_evidence_extraction_v1/OBJECTIVE3_EVIDENCE_EXTRACTION.md), and the [objective completion matrix](docs/OBJECTIVE_COMPLETION_MATRIX.md).

**Objective 3 evidence audit and archival: complete.** The complete package—including `objective3_evidence_summary.json`, `objective3_file_manifest.csv`, `objective3_metrics.csv`, the extraction report and `SHA256SUMS.txt`—is committed on `main` following PR #44 (merge commit `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`). The Colab validation run passed 204 tests (36 warnings). This closes evidence extraction, validation and repository archival; it does not close corrected-v7/v7c full-scale confirmatory evaluation or Nigerian operator-data validation.

### Objective 4: final evidence position

Objective 4's **computational evaluation is complete within the declared simulation/benchmark scope**. Preserved evidence includes the three-seed benchmark-derived packet-loss/outage/EWC simulation, host CPU inference benchmark, neural-component ONNX parity, and a separate checkpoint archive audit (91/91 SHA-256 entries; ten-seed metadata audit). The three-seed recovery result was mixed: seeds 42 and 43 did not meet the defined recovery tolerance; seed 44 did at epoch 2. The ONNX export excludes XGBoost. This does not establish reliable recovery across seeds, full-ensemble parity, INT8 performance, edge-device readiness or independent Nigerian field generalisability. See the [deployment evaluation report](docs/objective4/deployment_evaluation_report.md), [checkpoint archive integrity audit](docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md), and [final research close-out](docs/FINAL_RESEARCH_CLOSEOUT_20261208.md).

### Confirmatory v7/v7c matrix audit

After launching or resuming the two full-scale schedules, verify their per-seed records, saved predictions and checkpoint hashes without launching or modifying training:

```bash
python scripts/audit_confirmatory_matrices.py \
  --v7-dir /persistent/nadip_v7_confirmatory_20261206 \
  --v7c-dir /persistent/nadip_v7c_sensitivity_20261206 \
  --v7-checkpoints /persistent/nadip_v7_confirmatory_checkpoints_20261206 \
  --v7c-checkpoints /persistent/nadip_v7c_sensitivity_checkpoints_20261206
```

See [confirmatory matrix audit](docs/objective2/CONFIRMATORY_MATRIX_AUDIT.md). The asset-adaptation design interpretation and required supervisor-proposal cross-check are documented in [the Objective 2 design review](docs/objective2/ASSET_ADAPTATION_DESIGN_REVIEW.md).

### Full dissertation-scale protocol

Use a CUDA-enabled GPU and persistent storage. The corrected v7 primary and v7c sensitivity matrices are separate 140-run programmes. A matrix is complete only when all 140 expected variant/seed records have reviewed terminal statuses, checkpoint integrity and reload checks are verified, and matched-seed plus group-bootstrap analyses have been generated.

## 6. Scientific reporting safeguards

- Do not describe benchmark-derived simulated target windows as Nigerian operator telemetry.
- Do not claim Nigerian field validation; none has been performed.
- Do not assign RUL targets to 3W, AI4I or ESPset where valid RUL labels are absent.
- Do not claim GRL or SimCLR benefit from earlier reduced-scale results; no benefit was demonstrated there.
- One full-configuration feasibility run does not establish full-matrix results or model superiority.
- Report v7 as the primary corrected preprocessing and v7c as sensitivity analysis. Do not pool their results.
- Report p=0.0005 as the permutation-resolution floor for 1,999 permutations.
- Keep negative/null findings, uncertainty intervals, data provenance, configuration, seed lists and checkpoint hashes.
- Economics remain scenario analysis unless supported by operator cost data. Edge-device performance remains unverified until tested on intended hardware.

The thesis document itself is not stored in this repository. Thesis text replacements are maintained separately in `dissertation_updates/`; update result-dependent passages only from verified evidence.

## 7. Repository map

| Path | Purpose |
|---|---|
| `configs/` | Experiment configurations |
| `src/` | Data, model, training, evaluation and serving code |
| `scripts/` | Reproducible experiment entry points |
| `tests/` | Automated regression and integrity tests |
| `docs/` | Methodology, audits, execution and evidence records |
| `dissertation_updates/` | Thesis text replacements aligned to current evidence |
| `data/`, `results/`, `checkpoints/` | Local research data and generated outputs; not committed by default |

Start with [the thesis evidence index](docs/evidence/THESIS_EVIDENCE_INDEX.md), [objective completion matrix](docs/OBJECTIVE_COMPLETION_MATRIX.md), and [Objective A protocol](docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md).

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.



## Research accomplishments update — 7 December 2026

This update consolidates verified work completed across the repository. It supersedes older status statements in this README where they describe an earlier snapshot. The evidence remains deliberately separated by dataset modality and experimental scale.

### Completed and archived

- **Corrected temporal corpora and Objective A:** the v7 primary and v7c window-centred sensitivity corpora have recorded fingerprints and passed the documented cross-corpus/group-integrity audits. The domain-shift analysis used all 873 matched CMAPSS groups and 151 matched 3W groups, with 1,999 paired permutations for each dataset/representation. All four analyses returned p=0.0005 (the permutation-resolution floor); domain-classifier AUC ranged from 0.994252 to 1.000000. Deterministic replay reproduced all four JSON summaries and the feature-shift and raw-missingness CSVs exactly. The checksummed archive is in `results/objective_a_archive_20261207/`.
- **Objective 3 evidence audit:** 13/13 expected evidence sources were read and 11/11 extraction checks passed. The historical reduced-scale experiment's 140 checkpoint reloads were reproduced; all 560 metric comparisons had zero differences within the stated tolerance. The held-out group-bootstrap audit covered 1,000 replicates, 307 groups and 2,859 rows. The extraction summary, manifest, metrics CSV, report and checksums are committed in `experiments/objective3_evidence_extraction_v1/` (PR #44).
- **Objective 4 evidence preservation:** the raw deployment simulation, CPU benchmark, configuration, provenance and checksums are archived in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint-integrity audit verified 91/91 SHA-256 entries and the ten-seed metadata for configuration fingerprint `8feca1f4694f1847`.
- **CPU and deployment measurements:** a host-only batch-one full NADiP CPU benchmark recorded mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s and peak RSS 433.29 MB. Neural-only ONNX parity was confirmed for seeds 42–44, with AUPRC differences around 10^-7. These are Mac host measurements; the ONNX graph excludes XGBoost and no INT8 or intended edge-device validation is claimed.
- **ESPset pump-held-out spectral classification:** the archived leave-one-pump-out analysis covers 5,737 spectra from 11 pumps, 12,103 frequency bins and four retained labels. The engineered-feature XGBoost model achieved AUPRC 0.862 (95% pump-cluster bootstrap CI 0.801–0.917), F1 0.821, accuracy 0.929 and macro-F1 0.709. The result is a separate frequency-domain classification task, not temporal prognostics or RUL prediction. Class imbalance and limited pump coverage—particularly only two pumps containing Misalignment—must be disclosed; official raw-data provenance/licensing verification remains a separate requirement.
- **Software and repository validation:** the synced Colab test run associated with the Objective 3 integration reported 204 passed and 36 warnings. A separate GitHub Actions completion-audit run 645 completed successfully on its recorded commit. These validate software/evidence workflows, not model superiority or research-objective completion.
- **Repository integration:** PR #42 archived Objective 4 raw artifacts; PR #43 clarified its partial status; PR #44 committed the Objective 3 manifest and metrics tables; PR #45 synchronized thesis-facing completion documentation.

### Current objective status

| Workstream | Status |
|---|---|
| Objective A corrected-v7/v7c domain-shift analysis and reproducibility archive | Complete |
| Objective 2 framework and reduced-scale empirical evaluation | Complete at reduced scale (140 records; 14 variants; ten common seeds); full-scale corrected-v7/v7c matrices deferred |
| Objective 3 independent evidence audit, extraction and archival | Complete as an audit deliverable; broader empirical-performance objective remains partial |
| Objective 4 computational robustness and deployment-feasibility evaluation | Complete within benchmark/simulation scope; independent field and intended edge validation remain future work |
| ESPset pump-held-out spectral classification experiment | Completed as a separate exploratory modality analysis; provenance and independent validation caveats remain |
| Corrected-v7 primary confirmatory matrix | Outstanding: 14 variants × 10 seeds = 140 runs |
| Corrected-v7c sensitivity matrix | Outstanding: separate 14 × 10 = 140 runs |
| Nigerian operator-data validation | Not performed |
| Intended edge-device / production validation | Not performed |

### Interpretation and claim boundaries

The legacy reduced-scale 140-run ablation, ten-seed CPU checkpoint archive, ESPset spectral analysis, domain-shift analyses and deployment measurements are distinct evidence streams. None substitutes for the corrected-v7/v7c full-scale 280-run confirmatory programme. The target domain used in the temporal experiments is benchmark-derived and simulated, not Nigerian operator telemetry. Do not claim validated Nigerian facility performance, full-scale model superiority, reliable outage recovery across seeds, full-ensemble ONNX parity, INT8 performance or production/edge readiness.

For the detailed evidence map and next steps, see `docs/RESEARCH_ACCOMPLISHMENTS_20261207.md`, `docs/OBJECTIVE_COMPLETION_MATRIX.md`, `docs/evidence/THESIS_EVIDENCE_INDEX.md` and `docs/FULL_SCALE_RUNBOOK.md`.


## 8 December 2026 execution-preparation update

The corrected v7 and v7c corpora were restored in Colab and independently verified against the established 24,000-row corpus fingerprints and NPZ SHA-256 hashes. The preflight runtime was Python 3.13.16, PyTorch 2.14.1+cu130 and an NVIDIA Tesla T4. The full schedule is prepared as 14 variants × seeds 42–51 for each corpus (140 per corpus; 280 planned runs). The new launch cell has been supplied, but no execution log for the new paths has yet been reported.

| Programme | Existing evidence | Current status |
|---|---|---|
| v7 full-config feasibility | One full_nadip seed-42 run and its prediction/aggregate metadata | Feasibility only; not a matrix |
| v7 prior confirmatory partial | Seed-42 records/predictions for full_nadip, no_grl and no_simclr; no complete aggregate/completion ledger; checkpoint folder also contains partial no_weibull material | Partial; preserve and audit compatibility before reuse |
| v7c prior full/confirmatory | No corresponding output/checkpoint directories found in prior Drive inventory | Not evidenced |
| New v7 matrix | experiments/nadip_v7_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |
| New v7c matrix | experiments/nadip_v7c_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |

This does not mean no earlier runs exist; it means neither corpus has a complete 140-run matrix. The new output/checkpoint paths intentionally preserve the earlier partial folders. Do not combine older records with the new paths unless config, experiment fingerprint, corpus fingerprint, prediction artifacts and checkpoint hashes are explicitly verified. Google Drive had approximately 5.84 GB free at preflight and Colab local storage approximately 112.27 GB free; the 280-run checkpoint footprint is not yet measured, so storage is a material risk. No deletion or pruning is assumed.

The authoritative runtime, corpus hashes, prior partial-run inventory, paths and completion gate are recorded in docs/evidence/EXECUTION_STATUS_20261208.md. Objective 2 implementation/readiness is complete, but corrected-v7/v7c full-scale empirical confirmation remains pending. Nigerian operator-data validation and intended edge-device validation remain outstanding.


## Authoritative Objective 2 close-out — 8 December 2026

**Objective 2 reduced-scale empirical evaluation: COMPLETE.** The existing `experiments/20261205_reduced_cpu_ablation_v1/` records were audited in Colab: 140 run JSON files, all 14 predeclared variants, ten common seeds (42–51), 140 matched records, one shared corpus fingerprint (`b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`) and one shared experiment fingerprint (`3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`). The run-record/metric audit passed. No training was repeated.

This is a reduced-scale result, not a dissertation-scale result. The planned corrected-v7 and corrected-v7c full-configuration matrices (140 runs each; 280 total) were not completed because funding and compute/storage resources were insufficient. The 8 December v7 status check returned `not_run` for all 140 entries in its new output directory. Do not report those matrices as executed, and do not impute results for unrun configurations.

The Colab audit generated run manifest, per-run metrics, summary metrics, JSON summary and Markdown report files. Their durable Git archival must be verified separately; a Colab-generated file is not automatically a committed repository artifact. The canonical close-out and thesis limitation are in [Objective 2 reduced-scale close-out](docs/OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md).

**What remains:** thesis-wide reconciliation and final writing; supervisor/proposal cross-check of the asset-adaptation design; authorized Nigerian operator-data validation; and intended edge/production validation. The 280-run full-scale programme is a future extension contingent on funding, not a currently completed task. Earlier status notes in this README that describe Objective 2 only as implementation-complete or the reduced-scale 140-run evaluation as unverified are superseded by this close-out; the full-scale and external-validation caveats remain in force.


## Final research close-out — 8 December 2026

The evidence-based completion position is consolidated in [`docs/FINAL_RESEARCH_CLOSEOUT_20261208.md`](docs/FINAL_RESEARCH_CLOSEOUT_20261208.md). Objective A is complete; Objective 2 is complete at reduced scale only; Objective 3's audit deliverable is complete; Objective 4 is complete within its computational/simulation scope. The corrected-v7/v7c full-scale matrix, Nigerian operator-data validation, intended edge-device testing and production/operational validation remain limitations or future work. Do not describe any of these as completed.


## Objective 4 completion boundary — 8 December 2026

Objective 4 is closed as a computational robustness and deployment-feasibility evaluation using benchmark-derived operational stress simulations and host-machine measurements. Its mixed and negative findings are retained. This is not a claim of production readiness, edge-device validation or independent Nigerian operator-field generalisability. See `docs/objective4/OBJECTIVE4_CLOSEOUT_20261208.md`.

## Economic scenario analysis update — 8 December 2026

A reproducible five-year TCO/NPV Monte Carlo scenario model has been implemented in `scripts/economic_scenario_analysis.py`. The deterministic self-test and corrected 20,000-draw run (seed 42) passed in GitHub Actions. Median scenario NPV was ₦946.31m (P5 ₦67.54m; P95 ₦3.583bn); median undiscounted TCO saving was ₦1.819bn (P5 ₦173.51m; P95 ₦6.735bn). Positive NPV occurred in 97.46% of draws; these are conditional results under provisional analyst-selected assumptions, not measured savings or commercial-success probabilities. The 4.7 failures/asset/year input is unverified; operator cost/failure data, vendor quotations and an approved hurdle rate remain necessary for investment-grade economics. See [economic scenario protocol and results](docs/economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md). The scenario-modelling deliverable is complete; operator-calibrated economics and full Objective (c) economic validation are not.


## Nigerian PdM economic evidence update — 8 December 2026 (supersedes prior economic figures)

The TCO/NPV model is now version 1.1.0 and uses Nigerian pipeline study estimates as scenario anchors: 30 baseline downtime days/year, a 60% downtime-reduction mode (30 to 12 days), a ₦1.5bn annual maintenance-spend mode and a 36.7% maintenance-reduction mode (₦1.5bn to ₦950m). The separate multi-site AI-PdM study's 68.2% downtime and 47.3% maintenance reductions are upper sensitivity anchors only. These are author-reported study estimates, not measured NADiP effects or independently audited operator outcomes.

The 20,000-draw run (seed 42) passed in GitHub Actions run 48029382248; artifact ID 16153358968. Five-year NPV: P5 ₦5.770bn, median ₦13.888bn, P95 ₦31.495bn. Undiscounted TCO saving: P5 ₦12.414bn, median ₦27.612bn, P95 ₦60.448bn. All draws were positive and payback occurred within five years in all draws. **This 100% result is structurally induced by lower-bound assumptions of at least 30% downtime and maintenance reduction; it is not a probability of commercial success or guaranteed return.** The NPV magnitude is highly sensitive to the analyst-selected net contribution-at-risk of ₦1m–₦20m per downtime hour.

The compressor-specific 0.008749 failures/hour result is recorded separately and is not applied to the pipeline scenario. The ₦800m/₦950m discrepancy in the pipeline paper, the multi-site scope of the dollar figures, and the absence of a numeric approved PdM hurdle rate are documented in [the Nigerian PdM evidence register](docs/economic/NIGERIAN_PDM_EVIDENCE_REGISTER_20261208.md). Current assumptions and outputs are in [the economic protocol](docs/economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md). This is Nigeria-informed scenario modelling, not operator-calibrated economics; full Objective (c) economic validation remains outstanding.


## Contributions to knowledge

The seven contributions developed in this research are consolidated in [Section 5.5 — Contributions to Knowledge](docs/CONTRIBUTIONS_TO_KNOWLEDGE_20261208.md). They cover the integrated NADiP multi-objective architecture; physics-informed disturbance augmentation; component-ablation and uncertainty-analysis methodology; Nigerian-context TCO/NPV scenario modelling; the FastAPI serving prototype and measured host computational performance; sensor-vulnerability-informed perturbation allocation; and a modular, modality-aware framework for heterogeneous industrial maintenance.

The repository preserves the implementation and evidence associated with these contributions across the Objective A domain-shift archive, the reduced-scale Objective 2 evaluation, the Objective 3 evidence extraction and reproducibility audit, the Objective 4 robustness/deployment-feasibility evaluation, the ESPset pump-held-out spectral experiment, and the Nigerian-context economic scenario model. See the linked protocols and close-out reports for the detailed methods, numerical results and scope of each contribution.


## Interactive NADiP inference application

A React + TypeScript + Ant Design frontend and FastAPI inference service are available in `web/` and `src/serving/`. The application accepts multivariate sensor CSV windows, uses the checkpoint-matched preprocessing metadata and returns model-estimated fault probability, alert tier, data-quality status and RUL where labels support it.

- [Interactive application setup and deployment guide](docs/INTERACTIVE_NADIP_APP.md)
- [Frontend source](web/)
- [FastAPI service](src/serving/app.py)
- [Checkpoint-to-ONNX exporter](scripts/export_serving_model.py)

The committed seed-42 `full_nadip` checkpoint can be exported locally with `python scripts/export_serving_model.py`. The exporter packages the full stage-four neural checkpoint and stage-five XGBoost model, alongside an optional ONNX neural-only graph. Runtime artefacts are written to the ignored `models/` directory and are not committed to Git. Docker Compose and the documented local default use full ensemble inference; the optional ONNX path is explicitly labelled as neural-only. This is a research prototype, not a field-validated or certified industrial safety system.



## Serving validation addendum — 8 December 2026

The seed-42 full NADiP checkpoint was exported successfully and exercised through both the automated API smoke test and the browser application using genuine benchmark sensor windows: NASA CMAPSS FD004 (50 × 21) and Petrobras 3W WELL-00001 (50 × 7). Both uploads passed schema/data-quality validation and returned fresh live predictions from the native Transformer–Weibull–XGBoost runtime. The ensemble fault probabilities were 60.9% and 17.7%, respectively; neural-only probabilities were 72.7% and 1.9%. CMAPSS returned an estimated RUL of 26.06 cycles; 3W correctly returned no RUL. These are model outputs, not verified failure outcomes. This establishes serving/export/frontend integration only, not predictive accuracy, model superiority, Nigerian operator-field validity, edge readiness or production safety. Full details and reproduction commands are in `docs/serving/REAL_BENCHMARK_CSV_INFERENCE_VALIDATION_20261208.md`.

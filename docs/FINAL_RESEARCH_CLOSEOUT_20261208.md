# Final research close-out and thesis reporting position

**Researcher and author:** Ekemini Thompson · [ORCID 0009-0006-0072-3905](https://orcid.org/0009-0006-0072-3905) · Nnamdi Azikiwe University, Awka, Nigeria.

This close-out records a substantial, integrated doctoral research contribution: the conception and implementation of the NADiP transfer-learning/domain-adaptation framework; the supporting data, training and evaluation pipeline; corrected-corpus and domain-shift analyses; reduced-scale empirical evaluation and independent evidence audit; robustness and host-computing evaluation; a serving prototype; and Nigerian-context economic scenario modelling. The work is presented confidently as a completed body of research and software engineering while retaining precise boundaries around scale, provenance and external validation.

**Evidence cut-off: 8 December 2026**


## Interpretation of the doctoral title

The term “heterogeneous” in the title denotes differences in equipment class, operating regime, instrumentation/telemetry and source–target data distributions. These differences motivate the transfer-learning and domain-adaptation problem addressed by NADiP. The benchmark programme represents selected forms of heterogeneity through separate temporal, tabular and spectral tasks; it does not establish that all Nigerian asset classes or facilities have been represented. “Nigeria’s” identifies the intended application context, not a claim of completed Nigerian operator-data validation. Nigerian-relevant target conditions in the temporal experiments remain benchmark-derived simulations. See [the operational definition](HETEROGENEITY_TITLE_SCOPE_20261208.md).


This document is the consolidated final status for the current research work. It distinguishes completed objectives/deliverables from scale-limited results and external validation that cannot be claimed.

## 1. Final completion position

| Workstream | Status | What is established |
|---|---|---|
| Objective A — domain-shift analysis | **Complete** | Corrected-v7 primary and v7c sensitivity analyses, all matched groups, 1,999 paired permutations, deterministic replay and checksummed archive. |
| Objective 2 — framework and empirical evaluation | **Complete at reduced scale** | Framework implemented; reduced-scale experiment audit found 140 run records across 14 variants and ten common seeds (42–51), with a passing run-record/metric audit. |
| Objective 3 — evidence audit | **Complete as an audit deliverable** | 13/13 expected sources read, 11/11 checks passed, historical 140/140 checkpoint reload reproductions and 560 metric comparisons with zero differences within tolerance; held-out group-bootstrap audit completed. |
| Objective 4 — robustness and generalisability | **Complete within computational evaluation scope** | Three-seed simulated robustness evaluation, unseen-group evaluation, host CPU benchmark, neural-only ONNX parity and checkpoint-integrity archive audit completed and preserved. Mixed recovery and all deployment/field limitations remain explicit. |

## 2. Important scale and provenance limitations

### Objective 2

The reduced-scale evaluation is not the dissertation-scale corrected-v7/v7c confirmatory campaign. The planned full-scale programme comprised 14 variants × 10 seeds for v7 and a separate 14 × 10 for v7c (280 runs total). It was not completed because funding and compute/storage resources were insufficient. It is a future extension, not an unreported result. No metrics should be imputed for unexecuted runs.

The Colab audit reported 140 records, 14 variants and common seeds 42–51, with corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` and experiment fingerprint `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`. The run-record/metric audit passed. However, the audit directory and generated CSV/JSON outputs were not found in the original Google Drive workspace during the 8 December inspection; their durable archival must not be assumed. Historical checkpoint-reload evidence is a separate audit stream and should not be represented as a reload audit of this exact 140-record directory.

### Original Google Drive workspace

The original Drive folder `/content/drive/MyDrive/NADiSSP-Corpus` was inspected separately from the GitHub clone. It contained:
- Three seed-42 run records and compressed predictions in `experiments/nadip_v7_confirmatory_20261206/` (`full_nadip`, `no_grl`, `no_simclr`): partial evidence only.
- One `full_nadip`, seed-42 run and prediction in `experiments/nadip_v7_full_20261206/`: one full-config feasibility run, not a matrix.
- No seed JSON records in `experiments/nadip_v7_reduced_20261208/`.
- The corrected-v7/v7c corpus archive `archives/nadip_corrected_corpora_v7_v7c_20261206.tar.gz`, containing both corpus metadata and NPZ arrays.
- Partial checkpoint material in the corresponding checkpoint directories.

The original Drive inventory does not establish a complete corrected-v7/v7c matrix or the separate 140-run reduced-scale audit directory. Preserve these partial artifacts as provenance; do not merge them into other experiment directories without matching configuration, experiment/corpus fingerprints, prediction files and checkpoint hashes.

The `false` values observed in metadata are not generic failure flags. `target_label_in_task_loss: false` and `use_op_settings: false` are configuration choices; `w3.has_rul: false` correctly records that 3W has no RUL ground truth; `git.dirty: false` indicates a clean working tree.

## 3. Objective 4 — completed computational evaluation and boundaries

- **Outage/EWC simulation:** three benchmark-derived seeds (42–44). Seeds 42 and 43 did not meet the defined validation recovery tolerance; seed 44 met it at epoch 2. Recovery is mixed, not reliable across seeds. The scenario is simulated, not a Nigerian facility outage.
- **Host CPU inference:** mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s and peak process RSS 433.29 MB. This is a host Mac measurement, not intended edge hardware.
- **ONNX:** numerical parity for the Transformer/Weibull neural component for seeds 42–44, with AUPRC differences around 10^-7; host neural-only mean latency 1.379/0.917/1.010 ms. XGBoost is excluded, so this is not full-ensemble parity.
- **Checkpoint integrity:** 91/91 SHA-256 entries verified; ten-seed metadata audit passed for configuration fingerprint `8feca1f4694f1847`. This establishes archive integrity, not model performance or external validity.
- **Still outstanding:** full neural-plus-XGBoost deployment parity, intended edge-device latency/memory/throughput/power/thermal testing, production/security/load/monitoring assessment, independent Nigerian operator-data validation and operator-calibrated economics.

**Completion decision:** Objective 4 is **complete as a computational robustness and deployment-feasibility evaluation**. Its benchmark/simulation and host-measurement work has been executed, reported and archived. The mixed recovery result is retained as a negative/qualified finding. Completion does not imply production readiness or Nigerian field generalisability; those remain external-validation extensions.

## 4. Thesis-ready summary

> Ekemini Thompson developed and implemented the NADiP framework and its reproducible research pipeline for predictive maintenance across heterogeneous industrial data, producing an integrated contribution spanning framework design, modality-aware data handling, domain-shift analysis, reduced-scale empirical evaluation, independent evidence auditing, robustness and computational assessment, a serving prototype, and Nigerian-context economic scenario modelling. The research completed the corrected-v7/v7c domain-shift analyses and reproducibility archive, implemented the NADiP framework, audited a 140-run reduced-scale empirical evaluation across 14 variants and ten common seeds, and completed the independent evidence-extraction and claims-defensibility audit. The dissertation-scale corrected-v7/v7c confirmatory campaign was not completed because of funding and compute/storage constraints. Robustness and deployment evaluation was partially conducted through benchmark-derived outage/EWC simulation, host-machine inference benchmarking, neural-component ONNX parity and checkpoint-integrity verification. Recovery performance was mixed across seeds. Independent Nigerian operator-data validation, intended edge-device evaluation and production/operational validation remain future work.

## 5. Repository evidence map

- Objective A: `results/objective_a_archive_20261207/`
- Objective 2 reduced-scale close-out: `docs/OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md`
- Objective 2 full-scale execution status: `docs/evidence/EXECUTION_STATUS_20261208.md`
- Objective 3: `experiments/objective3_evidence_extraction_v1/` and `docs/OBJECTIVE3_EVIDENCE_AUDIT.md`
- Objective 4 deployment evaluation: `docs/objective4/deployment_evaluation_report.md`
- Objective 4 checkpoint integrity: `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`
- Thesis evidence index: `docs/evidence/THESIS_EVIDENCE_INDEX.md`
- Objective completion matrix: `docs/OBJECTIVE_COMPLETION_MATRIX.md`

**Final decision:** all four objectives are closed at their evidenced research scope. Objective 2 remains explicitly reduced-scale; Objective 4 is complete only within its computational/simulation scope. Do not launch further training. Production/edge deployment and independent Nigerian operator validation remain future work.

## Objective 4 closure record

The computational evaluation is closed on 8 December 2026. The close-out is based on completed benchmark-derived stress simulations, unseen-group evaluation, host CPU benchmarking, neural-component ONNX parity and archived checkpoint-integrity evidence. The observed mixed outage/EWC recovery is reported without qualification or selective omission. The absence of full-ensemble ONNX/INT8 testing, intended edge-device measurements and independent Nigerian operator validation is stated as a limitation and future validation requirement, not misrepresented as completed work.

## Economic scenario-analysis addendum — 8 December 2026

The economic-analysis method is now implemented and executed as a reproducible five-year TCO/NPV Monte Carlo scenario model. The deterministic self-test passed; 20,000 draws (seed 42) completed successfully. Results for one representative asset were:

- NPV: P5 ₦67.54m; median ₦946.31m; P95 ₦3.583bn.
- Undiscounted TCO saving: P5 ₦173.51m; median ₦1.819bn; P95 ₦6.735bn.
- Positive NPV: 97.46% of scenario draws.
- Positive TCO saving: 98.05% of scenario draws.
- Simple payback within five years: 98.845% of scenario draws; median one year among draws achieving payback.

These figures are conditional on broad provisional triangular input distributions. The 4.7 failures/asset/year mode comes from the thesis draft and is not verified against audited NUPRC/NNPC operator statistics. Cost, downtime, avoided-failure, maintenance-reduction and implementation-cost inputs are analyst-selected sensitivity envelopes, not operator records or vendor quotations. The 23% nominal discount-rate mode is an analyst scenario anchor, not the CBN policy rate treated as WACC. The avoided-failure fraction is not inferred from predictive metrics or the mixed outage/EWC experiment.

**Completion boundary:** the computational economic-scenario modelling deliverable is complete and archived as a GitHub Actions artifact (run 48024557849; artifact 16150637670). This adds a transparent economic scenario analysis to Objective (c), but does not establish operator-calibrated or investment-grade economics, actual savings, or full completion of the economic-performance objective. Primary operator failure/cost records, vendor quotations, an approved hurdle rate and prospective validation remain necessary for those claims. See `docs/economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md`.


## Nigerian PdM economic scenario recalibration — 8 December 2026

The previous v1.0.0 analyst-only economic scenario has been superseded for the current Nigerian pipeline operating-unit scenario by model v1.1.0. The recalibrated 20,000-draw run passed (seed 42; GitHub Actions run 48029382248; artifact 16153358968). NPV P5/median/P95: ₦5.770bn/₦13.888bn/₦31.495bn. Undiscounted TCO saving P5/median/P95: ₦12.414bn/₦27.612bn/₦60.448bn.

The central anchors are the pipeline paper's reported 30-to-12 downtime days (60%) and ₦1.5bn-to-₦950m maintenance costs (36.7%); the separate multi-site study's 68.2% downtime and 47.3% maintenance reductions inform upper sensitivity bounds. These are study-reported estimates, not independently audited operator ledgers or measured NADiP effects. The model's 100% positive-NPV and five-year-payback proportions are structurally induced by lower-bound assumptions of at least 30% downtime and maintenance reductions; they are not probabilities of commercial success. Contribution margin, implementation costs, training, platform OPEX, inflation and discount rate remain analyst assumptions. The compressor-specific failure rate is kept separate and no numeric Nigerian PdM hurdle rate is inferred.

This strengthens the Nigerian context and scenario anchors but does not establish operator-calibrated or investment-grade economics. Full Objective (c) economic validation remains outstanding. See the [Nigerian evidence register](economic/NIGERIAN_PDM_EVIDENCE_REGISTER_20261208.md) and [economic protocol](economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md).


## Contributions to knowledge — consolidated statement

The research contributions are consolidated as seven outputs: (1) the integrated NADiP multi-objective architecture combining task prediction, GRL-based domain alignment, SimCLR/NT-Xent contrastive learning and Weibull survival modelling; (2) a physics-informed multi-disturbance augmentation methodology with modality-aware use across industrial benchmark families; (3) an implemented component-ablation and uncertainty-analysis protocol; (4) a Nigerian-context five-year TCO/NPV Monte Carlo framework with explicit scenario assumptions and uncertainty outputs; (5) a FastAPI serving prototype and measured host CPU computational evaluation, accompanied by benchmark/simulation resilience experiments; (6) a sensor-vulnerability-informed perturbation-allocation mapping; and (7) a modular framework for heterogeneous industrial maintenance spanning temporal, tabular and spectral benchmark modalities. The complete thesis-ready wording and quantitative details are maintained in [Contributions to Knowledge](CONTRIBUTIONS_TO_KNOWLEDGE_20261208.md).


## Research contribution and authorship

The work documented in this repository should be represented in the thesis, papers, presentations and academic profiles as an original doctoral research programme led and authored by Ekemini Thompson. Its contribution is cumulative and multi-part: a named and implemented framework; physically motivated disturbance and sensor-vulnerability methods; a modality-aware experimental design; group-aware analysis and uncertainty procedures; a reproducible economic scenario model; and a serving/computational evaluation prototype. The archive provides traceability from methods and code to reported evidence and limitations.

Do not undersell this work by describing the repository as only a preliminary codebase or the research as only a set of benchmark experiments. Equally, do not convert planned or external validation into completed findings. The correct position is confident and exact: the framework and substantial supporting research programme have been developed, implemented and evaluated within the documented benchmark, reduced-scale, computational and scenario-analysis scopes; the corrected-v7/v7c full-scale campaign and independent Nigerian operator/field validation remain future extensions.

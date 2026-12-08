# Research contribution and positioning statement

**Researcher and author:** Ekemini Thompson  
**ORCID:** https://orcid.org/0009-0006-0072-3905  
**Affiliation:** Nnamdi Azikiwe University, Awka, Nigeria  
**Doctoral study:** *Development of a Transfer Learning and Domain Adaptation Framework for Predictive Maintenance in Nigeria’s Heterogeneous Oil and Gas Assets*


## Operational meaning of “heterogeneous”

In the title, **heterogeneous** refers to differences across asset/equipment classes, operating regimes, sensor and telemetry configurations, and the data distributions associated with different assets, sites or operating periods. Such differences can create source–target domain shift and motivate transfer learning and domain adaptation. The benchmark programme represents several aspects of this diversity through NASA CMAPSS (temporal turbofan prognostics), Petrobras 3W (temporal well-event data), AI4I 2020 (separate tabular classification) and ESPset (separate pump-vibration spectral diagnosis). These modalities are analysed according to their actual data structures; they are not treated as interchangeable inputs to one temporal model.

The reference to Nigeria identifies the intended application context and motivating industrial problem. It does not imply that the present benchmark experiments constitute a representative survey of Nigerian assets or independent validation on Nigerian operator telemetry. The Nigerian-relevant temporal target conditions are benchmark-derived simulations. Nigerian operator-data and field validation remain future work. The full operational definition and recommended thesis wording are in [the title-scope note](../docs/HETEROGENEITY_TITLE_SCOPE_20261208.md).


## Contribution statement

This doctoral research develops and implements NADiP (Nigerian-Adapted Domain-Invariant Prognostics), a transfer-learning and domain-adaptation framework for predictive maintenance in heterogeneous industrial environments, with a research focus on Nigeria’s oil and gas sector. The contribution is broader than a model architecture or an isolated predictive score. It brings together a multi-objective learning design, physically motivated disturbance augmentation, sensor-vulnerability-informed perturbation allocation, modality-aware handling of heterogeneous industrial datasets, group-aware domain-shift and ablation analyses, uncertainty estimation, a reproducible Nigerian-context economic scenario model, and a FastAPI serving prototype evaluated under documented computational and simulated disruption conditions.

The research also contributes an auditable software and evidence infrastructure. The repository preserves implementation code, configurations, tests, analysis scripts, experiment records, evidence manifests, reproducibility checks, research protocols and thesis-facing interpretation. This makes the work inspectable and reusable while allowing each result to be traced to its dataset, modality, scale, configuration and provenance.

## Main original contributions

1. **Integrated NADiP framework.** Design and implementation of a framework combining task-specific prediction, self-supervised industrial time-series representation learning, contrastive learning, gradient-reversal domain adaptation and Weibull-based survival modelling.
2. **Physically motivated disturbance methodology.** A configurable set of operational and sensor-related perturbations, mapped to plausible channels and vulnerability mechanisms rather than applied as undifferentiated noise.
3. **Modality-aware heterogeneous-data design.** A disciplined experimental treatment of temporal prognostics/event data, static tabular classification and frequency-domain spectral diagnosis without treating them as interchangeable time series or assigning unsupported RUL labels.
4. **Domain-shift, ablation and uncertainty methods.** Group-aware domain-shift analysis, matched-seed component ablations and held-out equipment-group uncertainty estimation, with interpretation bounded by the actual experimental scale.
5. **Nigerian-context economic evaluation.** A reproducible five-year TCO/NPV Monte Carlo scenario framework using published Nigerian-context study estimates as scenario anchors, while clearly distinguishing assumptions and projections from audited operator data or measured savings.
6. **Serving and computational evaluation.** An implemented FastAPI serving prototype, host CPU performance measurements, neural-component ONNX parity checks and benchmark-derived disruption simulations, with full-ensemble, intended edge-device and production validation kept as future work.
7. **Reproducible research artefact.** A public, versioned, Apache-2.0 software release with a Zenodo DOI, citation metadata, documented protocols, test infrastructure and checksummed evidence archives.

## Evidence-based status and boundaries

The corrected-v7 primary and v7c sensitivity domain-shift analyses and their deterministic reproducibility archive are complete. The NADiP framework is implemented, and the historical reduced-scale empirical evaluation contains 140 audited run records across 14 variants and ten common seeds. The independent Objective 3 evidence-extraction and claims-defensibility audit is complete as an audit deliverable. Objective 4 computational robustness and deployment-feasibility evaluation is complete within the benchmark/simulation and host-computing scope. The economic scenario-modelling deliverable is implemented and executed.

The dissertation-scale corrected-v7 and corrected-v7c confirmatory campaigns (140 runs each) were not completed because of funding and compute/storage constraints. Nigerian target conditions in the temporal experiments are simulated from benchmark data, not collected operator telemetry. Independent Nigerian operator-data/field validation, intended edge-device testing, full-ensemble deployment parity and production/operational validation remain future work. Economic outputs are conditional scenario projections, not measured savings or guarantees.

These boundaries define what the evidence can support. They do not diminish the substantial original work already completed: framework conception and implementation, experimental methods, analysis, software, reproducibility infrastructure, computational evaluation and economic modelling. The appropriate scholarly presentation is therefore confident about the contribution and exact about the scope of validation.

## Suggested manuscript wording

> This study presents NADiP, an implemented transfer-learning and domain-adaptation framework for predictive maintenance in heterogeneous industrial environments, developed in the context of Nigeria’s oil and gas sector. Its contribution combines an integrated learning architecture with physically motivated disturbance modelling, modality-aware data handling, group-aware domain-shift and component analyses, uncertainty estimation, a Nigerian-context economic scenario model and a computationally evaluated serving prototype. The accompanying open research artefact preserves the implementation, protocols and evidence trail. Results are interpreted according to their demonstrated scale: the reduced-scale evaluation is distinguished from the uncompleted full-scale corrected-v7/v7c campaigns, benchmark-derived Nigerian conditions are not treated as operator telemetry, and host/simulation measurements are not presented as field or production validation.

## Citation and identity

Thompson, E. (2026). *NADiSSP-Corpus (NADiP): Transfer Learning and Domain Adaptation for Predictive Maintenance in Nigerian Oil and Gas Assets* (v0.1.0). Zenodo. https://doi.org/10.5281/zenodo.24972020

ORCID: https://orcid.org/0009-0006-0072-3905


## Serving prototype integration validation — 8 December 2026

The seed-42 trained checkpoint was exported and tested through the full native serving runtime, including the stage-five XGBoost ensemble. Genuine sensor windows from NASA CMAPSS FD004 (50 observations × 21 channels) and Petrobras 3W WELL-00001 (50 × 7) were exported with the repository's canonical loaders, then submitted through the browser application and live FastAPI endpoint. Both requests passed schema and data-quality checks and returned fresh ensemble predictions. The CMAPSS window produced a model-estimated fault probability of 0.6094, neural-only probability of 0.7279 and estimated RUL of 26.06 cycles. The 3W window produced ensemble fault probability 0.1774 and neural-only probability 0.0199; no RUL was returned. The API and interface identified the full Transformer–Weibull–XGBoost model scope. This is software integration and inference-path evidence, not independent predictive-performance validation: the displayed probabilities are not observed failure outcomes, the two dataset scores are not a controlled comparison, and neither dataset is Nigerian operator telemetry. The prototype remains uncertified and has not undergone intended edge-device or production qualification. The detailed validation record and reproduction procedure are in `docs/serving/REAL_BENCHMARK_CSV_INFERENCE_VALIDATION_20261208.md`.

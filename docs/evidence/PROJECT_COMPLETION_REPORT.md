# Project completion report — evidence-bounded status

**Repository snapshot:** `main`, Objective 3 archive merge `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`  
**Report date:** 7 December 2026  
**Purpose:** distinguish repository implementation, completed reduced-scale experiments, corrected-corpus work, deployment evidence and external dependencies. This is not a declaration that the dissertation is complete.

## Executive finding

The repository contains a substantial research implementation, a completed **legacy reduced-scale** matched-seed ablation, and a completed Objective 3 evidence audit/extraction archive. It does not yet contain a completed corrected-v7/v7c dissertation-scale experiment, Nigerian operator-data validation, or edge-device deployment measurements. A successful CI run validates software tests, not scientific objectives.

## Evidence ledger

| Workstream | State | Evidence / limitation |
|---|---|---|
| Core temporal modelling and experiment runner | Implemented | `src/`, `scripts/run_experiment.py`, versioned configs |
| Legacy reduced-scale ablation | Executed: 140/140 | 14 variants × 10 seeds (42–51), reduced 2-layer / d_model 64 profile; `docs/EVIDENCE_20261205.md` |
| Legacy checkpoint reload/reproduction | Executed: 140/140 | Exact recorded metric reproduction, max absolute difference 0.0; extraction package and tables are now committed under `experiments/objective3_evidence_extraction_v1/` (PR #44) |
| 3W missingness correction | Implemented and audited | v7 and v7c corpus fingerprints and isolation checks in `CORPUS_AUDIT_REPORT.md` |
| Objective 3 evidence extraction and archival | Complete — 7 Dec 2026 | 13/13 sources read, 11/11 checks passed, manifest and metrics CSVs committed by PR #44; Colab suite 204 passed (36 warnings). This is an audit/archive milestone, not full-scale model evaluation. |
| Corrected v7/v7c model runs | Not completed / not evidenced in repository | The execution ledger reports 0/140 v7 and 0/140 v7c; no corresponding committed run manifests or result aggregates |
| Corrected statistical analysis | Not completed | Legacy bootstrap is exploratory and cannot validate v7/v7c |
| GRL/SimCLR sensitivity on corrected corpus | Configured, not evidenced as executed | Runner exists; no completed result package |
| Serving and deployment code | Implemented; partial evaluation | Host-only legacy measurements exist; newer evaluation script requires execution against verified checkpoints |
| TreeSHAP | Not evidenced as executed | Code path exists; no completed SHAP artifact tied to final corrected model |
| ESPset | Modality assessment only | Spectral data are not temporal sensor histories; no ESPset raw dataset is verified in this snapshot |
| Nigerian operational validation | Protocol only | No ethics-approved operator telemetry, independent field cohort or facility-level validation |
| Edge-device validation | Not measured | No Jetson/Raspberry Pi/industrial edge hardware evidence |
| Tests / CI | **PASS on current `main`** | GitHub Actions run **645** (`47643430698`), commit `0871490e487140c364c2ec6312d4ac59ef23c843`; complete test job and completion-audit artifact uploaded. This is software validation only |

## What can be claimed

1. The software implements a multi-stage industrial time-series learning pipeline with group-aware splits, source-training normalisation, provenance/checkpoint handling and evaluation tooling.
2. A reduced-scale legacy-corpus experiment completed 140 runs and has a separate 140/140 checkpoint reload/reproduction audit.
3. A 3W preprocessing defect involving never-observed values was identified and corrected in a versioned corpus pathway; v7/v7c are fingerprinted and audited.
4. Legacy results are exploratory because the held-out test split was used in earlier work and because the 3W simulated target has a known within-window-variability shortcut.

## What must not be claimed

- Dissertation-scale training is complete.
- Corrected-v7/v7c results confirm the legacy ablation.
- GRL or SimCLR provides a demonstrated independent benefit.
- The 3W simulated target represents actual Nigerian operational conditions.
- ESPset provides time-series RUL supervision.
- The system has been validated on Nigerian oil-and-gas facilities or on edge hardware.
- CI success establishes research-objective completion.

## Immediate critical path

1. Execute the full corrected v7 confirmatory matrix on persistent GPU/cloud compute, preserving seed-level records and checkpoints.
2. Execute v7c as a predeclared representation sensitivity analysis, not a competing primary result.
3. Run corrected paired-seed and test-group statistical analyses; report per-dataset results and 3W stressor/shortcut diagnostics.
4. Complete deployment evaluation with the corrected model, then obtain target-device measurements separately.
5. Obtain ethics approval and operator data before making field-validity claims.
6. Archive the checkpoint bundle durably and preserve manifests, hashes, exact code revision and environment.

See `OBJECTIVE_COMPLETION_MATRIX.md`, `FINAL_METHODS_AND_RESULTS_SUMMARY.md` and `EXTERNAL_DEPENDENCIES_AND_LIMITATIONS.md`.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.


## Objective 3 evidence package archival update — 7 December 2026

PR #44 merged the two previously uncommitted evidence tables into `main`: `experiments/objective3_evidence_extraction_v1/objective3_file_manifest.csv` and `objective3_metrics.csv`. The package now contains both tables alongside the evidence summary JSON, extraction report and SHA-256 manifest. Merge commit: `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`. The Colab test suite passed 204 tests with 36 warnings. This completes the audit/extraction/archive deliverable only; corrected-v7/v7c full-scale model confirmation and Nigerian field validation remain outstanding.


## Consolidated accomplishments update — 7 December 2026

The following work is now completed and archived: (1) corrected v7/v7c corpus construction, cross-corpus integrity checks and full-group Objective A domain-shift analyses with deterministic replay; (2) Objective 3's independent evidence extraction and claims-defensibility audit (13/13 sources, 11/11 checks, 140/140 historical reduced-scale checkpoint reloads, 560 metric comparisons with zero differences, and a 1,000-replicate bootstrap over 307 groups / 2,859 rows); (3) Objective 4 raw-artifact preservation and checkpoint integrity verification (91/91 SHA-256 entries); and (4) a separate ESPset leave-one-pump-out spectral classification analysis over 5,737 spectra from 11 pumps.

The ESPset engineered-feature XGBoost result was AUPRC 0.8617 (95% pump-cluster bootstrap CI 0.8012–0.9165), F1 0.8212, accuracy 0.9292 and macro-F1 0.7089. This is frequency-domain classification only, not temporal RUL. Official-source provenance/licensing and independent Nigerian vibration-spectrum validation remain outstanding.

The CPU deployment benchmark (mean 11.735 ms; p95 12.779 ms; 85.22 sequences/s; peak RSS 433.29 MB) is a host-only full inference-path measurement. ONNX parity is neural-component-only for seeds 42–44; XGBoost is excluded. Three-seed outage/EWC recovery was mixed (seeds 42/43 did not meet the defined tolerance; seed 44 met it at epoch 2). These findings do not establish reliable recovery, edge deployment or production readiness.

The corrected-v7 primary and v7c sensitivity confirmatory programmes remain outstanding at 140 runs each. Nigerian operator telemetry and independent facility validation have not been obtained. See `docs/RESEARCH_ACCOMPLISHMENTS_20261207.md` for the complete evidence inventory and limitations.

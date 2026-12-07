# Final methods and results summary — current evidence only

## Research question

Can a transfer-learning and domain-adaptation framework improve predictive-maintenance performance across heterogeneous industrial asset datasets under benchmark-derived operating-condition shifts relevant to Nigeria?

## Implemented method

The NADiP pipeline contains source-domain self-supervised industrial time-series pretraining, target-domain contrastive learning, joint domain-adversarial training with gradient reversal, a Weibull-modulated proportional-hazards/RUL head and an XGBoost ensemble. The repository uses group-aware splitting and source-training-only normalisation. Kinetics-400 is not used; it is incompatible with the one-dimensional sensor model.

## Data and task boundaries

- NASA C-MAPSS FD001–FD004: temporal run-to-failure histories and RUL.
- Petrobras 3W: temporal event classification; no RUL ground truth.
- AI4I 2020: static/tabular product-instance classification; not a temporal sequence dataset.
- ESPset: frequency-domain vibration spectra; separate spectral fault diagnosis, not temporal prognostics.

The simulated target domain is generated from public benchmark data and configured stressors. It is not Nigerian operator telemetry.

## Results currently supported

The completed legacy reduced-scale experiment contains 140 runs (14 variants × 10 seeds) using a 2-layer, d_model 64 architecture and short schedules. On the simulated target, full NADiP achieves AUPRC 0.462 vs 0.397 for source-only Transformer; paired benefit +0.065, 95% CI [+0.015, +0.115]. F1 benefit is +0.050, CI [−0.013, +0.113]; RUL RMSE benefit is +5.56 cycles, CI [−0.61, +11.73]. Only the AUPRC across-seed interval excludes zero. The pooled AUPRC difference depends on 3W: CMAPSS-only difference +0.027, CI [−0.025, +0.079].

Legacy group-bootstrap analysis provides additional component contrasts, but GRL and SimCLR do not show robust independent AUPRC gains. Weibull has the strongest reduced-scale component evidence. These findings remain exploratory due to test-split reuse, reduced scale and the 3W simulated-target shortcut.

The checkpoint reproduction report records 140/140 exact reloads with maximum metric difference 0.0; the archive is not durably hosted.

## Corrected preprocessing

The v7 corpus fixes never-observed 3W samples being stored as raw zero and included in fitted normalisation statistics. v7c additionally applies within-window centring and is a sensitivity representation. The corpus audit found the near-constant 3W-window issue persists and that the simulated stressors make target windows trivially separable by within-window variability. This is a simulation-design limitation, not proof of a real operating-condition signature.

No corrected-v7/v7c model results are present in this repository snapshot. The execution ledger reports 0/140 for each. Legacy results must not be presented as corrected-corpus results.

## Current conclusion

The codebase and legacy reduced-scale experiment demonstrate a reproducible research prototype and a candidate evaluation framework. They do **not** yet establish that the corrected framework improves performance at dissertation scale, that domain adaptation is the source of the observed gain, or that the system is valid for Nigerian oil-and-gas operations. The strongest defensible conclusion is conditional and exploratory: full NADiP outperformed a source-only Transformer on target AUPRC in the legacy reduced-scale benchmark simulation, while several component and dataset-specific results were inconclusive or vulnerable to simulation artefacts.

## Work required for final dissertation claims

Complete corrected v7 confirmatory runs and v7c sensitivity runs; perform fresh group-aware statistics and diagnostics; archive TreeSHAP and deployment outputs; obtain independent, ethics-approved Nigerian operational data if field claims are intended; and revise thesis dataset, pretraining and economic assumptions to match the implemented system.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.


## Objective 3 evidence audit and archival update — 7 December 2026

The independent held-out evidence audit and extraction package is complete and committed on `main` in `experiments/objective3_evidence_extraction_v1/`. The package includes `objective3_evidence_summary.json`, `objective3_file_manifest.csv`, `objective3_metrics.csv`, `OBJECTIVE3_EVIDENCE_EXTRACTION.md` and `SHA256SUMS.txt`. Audit validation passed 11/11 checks after reading 13/13 expected sources; reduced-scale checkpoint reload reproduced 140/140 runs with 560 metric comparisons showing zero differences. The Colab software test suite passed 204 tests (36 warnings). The tables were merged through PR #44, merge commit `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`.

This closes Objective 3 evidence extraction, claims-defensibility review and repository archival. It does **not** establish corrected-v7/v7c full-scale performance, a general independent benefit from GRL or SimCLR, or Nigerian operator-data/field validity. Those remain separate empirical requirements.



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
| Objective 2 framework implementation and software readiness | Implemented; full-scale empirical confirmation outstanding |
| Objective 3 independent evidence audit, extraction and archival | Complete as an audit deliverable; broader empirical-performance objective remains partial |
| Objective 4 deployment evidence preservation and checkpoint integrity | Complete as preservation tasks; deployment/operational objective remains partial |
| ESPset pump-held-out spectral classification experiment | Completed as a separate exploratory modality analysis; provenance and independent validation caveats remain |
| Corrected-v7 primary confirmatory matrix | Outstanding: 14 variants × 10 seeds = 140 runs |
| Corrected-v7c sensitivity matrix | Outstanding: separate 14 × 10 = 140 runs |
| Nigerian operator-data validation | Not performed |
| Intended edge-device / production validation | Not performed |

### Interpretation and claim boundaries

The legacy reduced-scale 140-run ablation, ten-seed CPU checkpoint archive, ESPset spectral analysis, domain-shift analyses and deployment measurements are distinct evidence streams. None substitutes for the corrected-v7/v7c full-scale 280-run confirmatory programme. The target domain used in the temporal experiments is benchmark-derived and simulated, not Nigerian operator telemetry. Do not claim validated Nigerian facility performance, full-scale model superiority, reliable outage recovery across seeds, full-ensemble ONNX parity, INT8 performance or production/edge readiness.

For the detailed evidence map and next steps, see `docs/RESEARCH_ACCOMPLISHMENTS_20261207.md`, `docs/OBJECTIVE_COMPLETION_MATRIX.md`, `docs/evidence/THESIS_EVIDENCE_INDEX.md` and `docs/FULL_SCALE_RUNBOOK.md`.

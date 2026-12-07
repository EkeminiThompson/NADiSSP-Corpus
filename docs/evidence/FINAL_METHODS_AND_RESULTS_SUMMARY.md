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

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

The completed legacy reduced-scale experiment contains 140 runs (14 variants × 10 seeds) using a 2-layer, d_model 64 architecture and short schedules. On the simulated target, full NADIP achieves AUPRC 0.462 vs 0.397 for source-only Transformer; paired benefit +0.065, 95% CI [+0.015, +0.115]. F1 benefit is +0.050, CI [−0.013, +0.113]; RUL RMSE benefit is +5.56 cycles, CI [−0.61, +11.73]. Only the AUPRC across-seed interval excludes zero. The pooled AUPRC difference depends on 3W: CMAPSS-only difference +0.027, CI [−0.025, +0.079].

Legacy group-bootstrap analysis provides additional component contrasts, but GRL and SimCLR do not show robust independent AUPRC gains. Weibull has the strongest reduced-scale component evidence. These findings remain exploratory due to test-split reuse, reduced scale and the 3W simulated-target shortcut.

The checkpoint reproduction report records 140/140 exact reloads with maximum metric difference 0.0; the archive is not durably hosted.

## Corrected preprocessing

The v7 corpus fixes never-observed 3W samples being stored as raw zero and included in fitted normalisation statistics. v7c additionally applies within-window centring and is a sensitivity representation. The corpus audit found the near-constant 3W-window issue persists and that the simulated stressors make target windows trivially separable by within-window variability. This is a simulation-design limitation, not proof of a real operating-condition signature.

No corrected-v7/v7c model results are present in this repository snapshot. The execution ledger reports 0/140 for each. Legacy results must not be presented as corrected-corpus results.

## Current conclusion

The codebase and legacy reduced-scale experiment demonstrate a reproducible research prototype and a candidate evaluation framework. They do **not** yet establish that the corrected framework improves performance at dissertation scale, that domain adaptation is the source of the observed gain, or that the system is valid for Nigerian oil-and-gas operations. The strongest defensible conclusion is conditional and exploratory: full NADiP outperformed a source-only Transformer on target AUPRC in the legacy reduced-scale benchmark simulation, while several component and dataset-specific results were inconclusive or vulnerable to simulation artefacts.

## Work required for final dissertation claims

Complete corrected v7 confirmatory runs and v7c sensitivity runs; perform fresh group-aware statistics and diagnostics; archive TreeSHAP and deployment outputs; obtain independent, ethics-approved Nigerian operational data if field claims are intended; and revise thesis dataset, pretraining and economic assumptions to match the implemented system.

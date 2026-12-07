> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Objective 4 Robustness Audit (updated)

**Updated**: 2026-12-05 with completed Objective 3 held-out results (seeds 42, 43, 44).

## Held-out performance context (Objective 3)

Target-domain test (source-validation threshold):

- Full NADIP AUPRC 0.4636 ± 0.0776, F1 0.4827 ± 0.0308, RUL RMSE 38.53 ± 5.73
- Source-only Transformer AUPRC 0.4300 ± 0.0485, F1 0.4063 ± 0.0370, RUL RMSE 43.57 ± 5.92

Embedding shift (test):

- Pre-adaptation MMD 0.3123 → post-adaptation MMD 0.2538
- Relative MMD reduction 18.7 % (interval crosses zero)
- Sinkhorn Wasserstein reduction 20.7 % (interval crosses zero)

**Do not reuse earlier claims of 60–68 % reduction.**

Threshold protocol: primary = source-validation-only; secondary = target-validation-only on the retained 30 % of target labels. Test labels were never used for threshold selection.

## Packet-loss and telemetry dropout

Implementation in `src/evaluation/deployment.py` (`drop_and_impute`, `packet_loss_curve`) is correct:

- i.i.d. Bernoulli loss
- forward-fill ≤ 30 %, zero-fill / edge-cache path > 30 %
- scored on held-out target test rows

Unit tests pass. No multi-seed `deployment.json` with the final held-out model has been archived yet. The smoke/synthetic fixture run performed during the previous audit is **not** a scientific result and must not be cited as such.

## Prolonged outages and EWC recovery

`simulate_outage` applies parametric sensor drift and a buffered transformer fine-tune with diagonal EWC.  
The XGBoost stage is left frozen. Recovery epochs are simulation epochs on synthetic drifted windows, not field observations.

## Distinction of evidence types

| Evidence | Type |
|---|---|
| Objective 3 AUPRC / RMSE / F1 / embedding shift | Held-out benchmark (CMAPSS + 3W with simulated Nigerian stressors) |
| Packet-loss curve, outage drift, EWC recovery | Synthetic stress tests on the same benchmark windows |
| Economic NPV | Scenario analysis driven by efficacy × measured AUPRC (capex/opex = 0) |
| Mac CPU latency | Host-only measurement (when the benchmark script is run) |
| Nigerian facility telemetry | Not present |

## Recommendations

1. Run `scripts/deployment_sim.py` on the three existing seeds and archive `deployment.json` (does not retrain if checkpoints exist).
2. Run `scripts/benchmark_cpu_deployment.py` on the Intel Mac and record the JSON.
3. Do not claim field validation or production-edge latency until those measurements exist.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The raw deployment simulation and CPU benchmark outputs, configuration, provenance and SHA-256 manifest are now archived in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit passed 91/91 SHA-256 checks and the ten-seed metadata audit. These are completed archival/integrity tasks, not proof that Objective 4 is complete.

The deployment evidence uses benchmark-derived windows with simulated packet loss, drift and outage conditions, not Nigerian operator telemetry. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested schedule; seed 44 met it at epoch 2. This is mixed recovery evidence, not reliable recovery across seeds. CPU measurements are host-only; ONNX parity covers the Transformer/Weibull neural component only, not XGBoost. INT8 and intended edge-device performance have not been measured.

Objective 4 remains open pending corrected-model end-to-end ensemble/serving evaluation, measurements on intended edge hardware, operational/security/load assessment, and approved independent Nigerian operator-data/field validation. Do not claim production readiness, edge-device validation or Nigerian field validation. This note supersedes earlier statements that the raw outputs remain unarchived.

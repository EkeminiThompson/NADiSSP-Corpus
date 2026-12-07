# Objective 4 deployment simulation summary — 5 December 2026

**Configuration:** `configs/mac_cpu_experiment.yaml`  
**Seeds:** 42, 43, 44  
**Checkpoint policy:** existing checkpoints loaded; base models were not retrained.  
**Data:** held-out benchmark-derived target windows with simulated packet loss and simulated sensor drift. This is not Nigerian operator field telemetry.

## Packet-loss inference

Packet loss was evaluated using the full loaded prediction path (Transformer/Weibull plus XGBoost when enabled), with source-validation-only classification thresholds.

| Seed | Baseline AUPRC | 50% packet-loss AUPRC | Relative AUPRC drop |
|---|---:|---:|---:|
| 42 | 0.62799 | 0.59332 | 5.52% |
| 43 | 0.46653 | 0.44968 | 3.61% |
| 44 | 0.56548 | 0.53858 | 4.76% |

These results show a modest degradation under the tested simulated packet-loss/imputation conditions. They do not establish performance under real telemetry outages.

The higher-loss condition uses `window_backfill_ffill`: missing leading positions are filled from the first observed sample in the completed window, then later gaps are forward-filled. This is not a persistent cache from a prior window and is not the same as the serving API's cached-prediction fallback.

## Outage and reconnection

Outage recovery is **supervised buffered adaptation**, not unsupervised or inference-only recovery. It fine-tunes an in-memory Transformer/Weibull model using labelled target-validation adaptation groups and EWC; disjoint target-validation groups select the checkpoint. Held-out test labels are not used for epoch selection. The XGBoost stage is not updated online.

The quarter-outage scenario illustrates the variability:

| Seed | Clean validation AUPRC | Reconnection validation AUPRC | Best selected validation AUPRC | Selected epoch | Selected test AUPRC | Clean test AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.81852 | 0.77449 | 0.77667 | 4 | 0.47155 | 0.53328 |
| 43 | 0.57549 | 0.49485 | 0.54524 | 2 | 0.40849 | 0.37359 |
| 44 | 0.63065 | 0.59561 | 0.72495 | 10 | 0.39022 | 0.40082 |

Seed 42 and seed 43 did not meet the defined validation recovery tolerance within the adaptation schedule; seed 44 met it at epoch 2. The selected checkpoint is chosen on the disjoint validation groups, not on test AUPRC. The mixed test results do not support a claim of reliable recovery across all seeds.

**Recovery epoch zero semantics:** an epoch-zero result means the reconnection validation AUPRC was already within 0.02 absolute AUPRC of clean validation. It does not mean adaptation completed instantly or that operational recovery was observed.

## ONNX and CPU evidence

- Three neural-component ONNX exports completed.
- Numerical PyTorch-versus-ONNX neural parity completed for seeds 42–44; see `onnx_parity_20261205.json`.
- ONNX Runtime CPU latency completed for seeds 42–44; see `onnx_latency_20261205.json`.
- Export scope is Transformer/Weibull only; XGBoost is not exported.
- The separate end-to-end PyTorch-plus-XGBoost host benchmark is documented in `deployment_evaluation_report.md`.

## Limitations and remaining deployment work

1. No Nigerian operator telemetry or field outage was used.
2. No Jetson/Raspberry Pi/production-edge hardware was measured.
3. ONNX does not contain XGBoost; full-ensemble ONNX parity/serving remains unvalidated.
4. The ONNX timing is neural-only and excludes API/network overhead.
5. No INT8 accuracy/latency result is claimed here.
6. The outage procedure uses labelled target-validation data and only updates the neural component; its feasibility depends on availability and governance of labelled feedback.
7. The corrected raw artifact is `results/objective4_deployment_corrected_20261205/deployment.json`. It remains a local experiment output and is not reproduced by this summary. Preserve that original artifact and its checksum alongside the local configuration/checkpoint provenance before final archival.

The results support a bounded software/deployment robustness demonstration, not production readiness or external ecological validity.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.

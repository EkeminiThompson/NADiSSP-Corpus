# Objective 2 — NADIP implementation and methodology audit

**Audit scope:** source review of the industrial self-supervised pretraining branch, together with the experiment configuration and the user's reported three-seed evaluation. This is an implementation audit, not a claim that the dissertation-scale experiment has been completed.

## Executive finding

The repository contains an implementable multi-stage NADIP pipeline. The industrial pretraining implementation is a custom source-domain self-supervised procedure combining masked reconstruction and NT-Xent contrastive learning; it is **not Kinetics-400 initialisation**.

The user's Mac CPU experiment uses a deliberately reduced configuration. Its results are exploratory evidence of pipeline operation and model behaviour, not final dissertation-scale performance evidence. The main remaining Objective 2 task is to reconcile the final thesis method, canonical configuration, exact run configuration and code revision, then execute/validate the intended final protocol on adequate compute.

## Implementation-to-methodology map

| Method component | Implementation observed | Audit conclusion |
|---|---|---|
| Backbone | 1-D time-series Transformer, positional encoding, pooled embedding, fault and RUL heads | Implemented |
| Industrial self-supervised pretraining | Source-domain TRAIN rows only; independent augmented views; NT-Xent plus masked-window reconstruction | Implemented on `feat/industrial-self-supervised-pretraining`; no Kinetics-400 weights |
| Target contrastive adaptation | Target TRAIN windows and fresh parent-derived physics augmentation views | Implemented |
| Domain adaptation | Gradient reversal with Ganin sigmoid schedule; source/target domain discriminator | Implemented |
| Heterogeneity adaptation | Dataset-domain classification loss appears in the newer runner implementation | Verify exact active run revision/config before describing as part of the evaluated checkpoint |
| Supervised task learning | Source labels drive fault and RUL task losses by default; target labels excluded unless explicitly enabled | Consistent with the stated unsupervised/semi-supervised adaptation protocol |
| Survival/RUL head | Weibull proportional-hazards head; survival event indicator is derived from RUL censoring, not 3W event class | Implemented in the methodology-audit branch; verify it is the code used by the evaluated checkpoints |
| Ensemble | XGBoost classifier/regressor trained on source training embeddings/features, with source validation for early stopping | Implemented |
| Validation | Source-validation loss selects the stage-3 model; primary F1 threshold is source-validation-only | Appropriate primary protocol; target-validation threshold is a secondary sensitivity analysis |
| Data split | Group-level splits; target rows inherit parent source group and split | Integrity audit reported all five parent checks passing |

Relevant implementation references:
- [Industrial pretraining and staged runner](https://github.com/EkeminiThompson/NADiSSP-Corpus/blob/feat/industrial-self-supervised-pretraining/src/training/runner.py)
- [NADIP architecture and losses](https://github.com/EkeminiThompson/NADiSSP-Corpus/blob/feat/industrial-self-supervised-pretraining/src/models/nadip.py)
- [Contrastive view construction](https://github.com/EkeminiThompson/NADiSSP-Corpus/blob/feat/industrial-self-supervised-pretraining/src/training/views.py)
- [Variant definitions](https://github.com/EkeminiThompson/NADiSSP-Corpus/blob/feat/industrial-self-supervised-pretraining/src/training/variants.py)
- [Methodology alignment notes](https://github.com/EkeminiThompson/NADiSSP-Corpus/blob/feat/industrial-self-supervised-pretraining/docs/ALIGNMENT.md)

## Critical qualification: the Mac experiment is reduced-scale

The checked-in `configs/mac_cpu_experiment.yaml` explicitly says that it is a practical local CPU profile, is not the dissertation-scale protocol, and that results from it must be labelled exploratory.

| Setting | Mac CPU profile | Main NADIP configuration |
|---|---:|---:|
| Transformer dimension | 64 | 192 |
| Transformer layers | 2 | 12 |
| Batch size | 16 | 64 |
| Industrial pretraining | 2 epochs | Profile-specific override; final protocol must be fixed explicitly |
| Target SimCLR | 1 epoch | 100 epochs |
| Joint adaptation | 2 epochs | 50 epochs |
| Weibull fine-tuning | 2 epochs | 20 epochs |
| XGBoost estimators | 50 | 300 |

Consequences:
1. The three-seed held-out results from this profile must be labelled **exploratory reduced-scale CPU-profile results**.
2. They do not establish the performance of the full 12-layer, 192-dimensional dissertation-scale model.
3. Do not silently combine these metrics with results from a different architecture, configuration, corpus fingerprint or checkpoint.
4. Do not rerun expensive training on the user's memory-constrained Mac. A final-scale run requires a suitable compute environment or an explicitly revised thesis scope.

## Important attribution issue

The full NADIP and `source_only_transformer` variants differ in more than the presence or absence of domain adaptation. In the reviewed variant definitions, the source-only Transformer disables target SimCLR, GRL, Weibull and XGBoost, and also does not use the optional pretraining stage. Therefore:

- Full NADIP versus source-only Transformer is a **whole-system comparison**.
- It cannot by itself identify the causal contribution of GRL, contrastive adaptation, pretraining, Weibull modelling or XGBoost.
- Component attribution must rely on matched ablations (for example, `no_grl`, `no_simclr`, `no_pretrain`, `no_weibull`, `no_xgb`) trained under the same architecture, corpus, seeds and compute budget.

The previously reported three-seed validation ablations are useful component evidence, but validation results must remain separate from held-out test results.

## Data and modality qualifications

- CMAPSS and Petrobras 3W are the temporal datasets represented in the current held-out comparison.
- 3W has no RUL labels in the evaluated corpus; RUL RMSE is therefore a CMAPSS-only result, not an all-dataset result.
- AI4I is a static/tabular dataset and should be reported as a separate modality-specific experiment if it is not represented in the temporal NADIP evaluation.
- ESPset files inspected in this project are vibration spectra/features, not eight-channel temporal sensor sequences. Do not describe them as temporal vibration/current/pressure/temperature/frequency series. Keep the spectral fault-diagnosis pathway distinct unless a separately validated frequency-domain model is being reported.
- Target windows are simulated source-derived augmented views. The parent audit supports their internal linkage and split inheritance; it does not turn them into Nigerian field telemetry.

## Required thesis corrections

1. Describe the actual pretraining method as industrial source-domain self-supervised masked reconstruction plus NT-Xent, when that stage is enabled and present in the checkpoint provenance.
2. State explicitly that Kinetics-400 weights were not used.
3. Distinguish the reduced Mac CPU profile from the dissertation-scale architecture and training schedule.
4. Describe full-versus-source-only results as a whole-system comparison; use matched ablations for component claims.
5. Explain that the primary operating threshold is calibrated on source validation only. Report target-validation calibration separately as sensitivity analysis.
6. State that RUL RMSE is evaluated on RUL-bearing CMAPSS windows; it is unavailable for 3W in this corpus.
7. Describe AI4I and ESPset according to their actual modalities and separate pipelines.
8. Do not claim Nigerian field validation from source-derived simulated target data.

## Status and remaining acceptance checks

**Implementation:** substantially present in the reviewed feature branch.

**Checkpoint provenance improvement on the current feature branch:** new runs now write an atomic, immutable `run_metadata.json` in the config-fingerprinted checkpoint directory. It records the protocol version, full configuration and SHA-256 fingerprint, corpus metadata, variant, seed, source Git revision (when available), and Python/PyTorch/NumPy versions. If old checkpoint files are detected without metadata, the sidecar is explicitly marked `added_after_existing_artifacts_detected` and does not attribute them to the current Git revision. Existing historical checkpoints are not rewritten or retroactively certified.

**Objective 2 is not yet fully closed** until:
- The exact commit/config/corpus identity for the already-reported three-seed checkpoints is independently established; the new sidecar improves future runs but cannot reconstruct missing historical provenance.
- The active config and checkpoint metadata prove which pretraining, architecture, stage schedule and data protocol were actually used.
- The canonical dissertation configuration is made consistent with the intended final methodology.
- The relevant tests pass on the exact final feature-branch commit.
- The thesis methodology and results distinguish exploratory CPU-profile evidence from any final-scale experiment.

No training or final-scale experiment was executed as part of this source review.
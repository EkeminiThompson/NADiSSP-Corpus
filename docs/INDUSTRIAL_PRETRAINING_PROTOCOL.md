# NADiP industrial time-series pretraining protocol

**Status:** implemented on `feat/industrial-self-supervised-pretraining`; requires CI and real-data smoke validation before scientific use.

## Rationale

Kinetics-400 is a human-action video dataset. Its video architectures and weights are not directly compatible with NADiP's multivariate sensor time-series Transformer. Loading a few coincidentally shape-matched tensors from an unrelated checkpoint would not establish meaningful transfer learning. Kinetics-400 is therefore not the pretraining source.

NADiP instead uses self-supervised representation learning over the industrial time-series benchmarks already in the study:

- NASA CMAPSS: run-to-failure engine telemetry (the current RUL source).
- Petrobras 3W: oil-and-gas operational time series (event classification; no RUL).

This is cross-dataset industrial representation pretraining, not Nigerian field-data pretraining. The Nigerian-relevant target conditions in the current corpus are simulated stressor views of benchmark windows, not observations collected from Nigerian facilities.

## Stage 1: hybrid source-only pretraining

For each seed and model variant with `use_pretrained=true`:

1. Select only rows where `split=train` and `domain=source`, optionally restricted by the variant's dataset selection.
2. Do not use fault labels, RUL targets, survival events, validation rows, target-domain rows or held-out test rows.
3. Draw two independently augmented views of each selected source window for contrastive learning.
4. Independently mask complete time steps and sensor channels in the original source window.
5. Encode the masked window into per-time-step representations and reconstruct the original sensor values with a reconstruction head.
6. Minimise the weighted sum of NT-Xent/SimCLR and masked reconstruction MSE (default temperature 0.5 and reconstruction weight 1.0) using Adam.
7. Compute reconstruction loss only over deliberately masked, finite sensor values; no task labels or target information are used.
8. Save the encoder, projection head and reconstruction head state as `stage1_industrial_pretrain.pt`.

The stage is configured by `training.stage1_industrial_pretrain`. Sampling is weighted inversely by the number of windows in each dataset-namespaced physical group, so long recordings and large wells do not dominate simply by contributing more windows; a further 2x dataset weight is applied to Petrobras 3W to reduce domination by the larger CMAPSS source pool. The default reference profile uses 50 epochs and up to 4,096 source windows per epoch. These values are protocol settings, not evidence of convergence; inspect loss curves and perform a compute-budget pilot before the full multi-seed run.

## Stage 2: target-domain adaptation

The existing target-domain SimCLR stage remains separate. It uses target TRAIN windows and physics-informed views derived from their clean source parents. It is followed by the joint supervised + GRL adaptation stage. Keeping source pretraining and target adaptation distinct allows the contribution of each to be tested independently.

## Required comparisons

- `full_nadip`: source industrial pretraining + target SimCLR + GRL + supervised task heads + Weibull + XGBoost.
- `no_pretrain`: identical downstream configuration with Stage 1 disabled. The encoder starts from random weights, but the existing target-domain SimCLR stage remains active; this isolates the contribution of source industrial pretraining rather than removing all self-supervised learning.
- `no_simclr`: removes target SimCLR while retaining source pretraining.
- `no_grl`: removes adversarial alignment while retaining source pretraining.
- Source-only baselines: no industrial pretraining and no target adaptation.

Use matched seeds and identical source/target splits. The held-out test split remains untouched during model selection, early stopping, threshold selection and ablation aggregation. Only run the final test evaluation after the protocol, checkpoints and analysis plan are frozen.

## Reproducibility and interpretation

- Checkpoint and result fingerprints include protocol version `nadip-hybrid-masked-heterogeneous-v9`.
- Record seed, source datasets, source-training row count, epochs, rows per epoch, temperature, mask ratios, reconstruction weight, augmentations, optimiser and each loss history.
- Report source and target-domain performance separately, along with independent physical-group counts and the number of failure-positive groups.
- A seed-level confidence interval is not an asset-population confidence interval. The small number of independent real 3W failure-positive wells remains a material limitation.
- Do not describe the simulated target domain as Nigerian field validation. Field validation requires independently collected and appropriately approved Nigerian operational telemetry.
- The current Intel Mac / 8 GB CPU environment is suitable for code-path smoke tests, not the full reference schedule. A one-epoch smoke result must never be presented as a thesis result.

## Scientific acceptance checks

Before reporting transfer-learning claims:

1. Verify Stage 1 receives source TRAIN rows only.
2. Verify no target, validation or test rows enter Stage 1.
3. Verify Stage 1 actually updates the backbone and produces finite loss.
4. Verify the `no_pretrain` run bypasses Stage 1 and starts from random weights.
5. Compare full NADiP against `no_pretrain` on matched seeds, with target-domain metrics pre-specified as a key outcome.
6. Confirm improvements are consistent across seeds and not driven by one dataset, a handful of wells or one stressor.
7. Archive the exact config, protocol version, corpus audit, checkpoints, logs and result files.


## Hybrid masked reconstruction and heterogeneous alignment (protocol v9)

Stage 1 now optimises a joint objective:

`L_pre = L_NT-Xent + lambda_mask * L_masked-MSE`

The reconstruction branch encodes masked time-series windows into per-time-step representations and predicts the original sensor values. The reconstruction loss is computed only over deliberately masked, finite values. Both complete time steps and sensor channels are masked. The stage remains restricted to source-domain training windows; no labels, target rows, validation rows, or test rows are used.

Stage 3 now has two adversarial signals: (1) the existing binary source-versus-target discriminator and (2) a dataset-identity discriminator across the configured dataset domains. Both receive gradient-reversed representations; the dataset discriminator is trained with cross-entropy and weighted by `training.stage3_joint.lambda_heterogeneous`. This is dataset-level heterogeneous alignment, not yet asset-ID-conditioned adaptation. Asset-specific adapters remain a planned extension and must not be claimed as implemented.

The pretraining history records total loss, NT-Xent, and masked reconstruction MSE separately. Ablations and evaluation must compare matched seeds and identical splits. This implementation change invalidates earlier checkpoints and results through the protocol version.

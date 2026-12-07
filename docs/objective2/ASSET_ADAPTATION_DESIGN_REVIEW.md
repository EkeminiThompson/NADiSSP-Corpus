# Asset adaptation design review (Objective 2)

**Review status: design gap identified; final architecture decision must be checked against the supervisor-approved proposal before the confirmatory matrices are treated as final.**

## Decision

Do **not** add a dedicated asset-conditioned adapter to NADiP solely because the thesis title refers to heterogeneous oil-and-gas assets or because a source-code readiness audit does not find an `asset_adapter` symbol.

The active repository protocol currently defines adaptation through a shared temporal Transformer and two adversarial domain signals:

1. a binary source-versus-target discriminator with gradient reversal; and
2. a dataset-domain discriminator, configured for up to four dataset identities, with its own heterogeneous-domain loss.

The same framework also uses source-domain self-supervised pretraining, target-domain contrastive learning, and supervised source-task heads. The active configuration names the second loss `lambda_heterogeneous` and sets `n_dataset_domains: 4`. The model code and runner implement the discriminators and their losses. This is a shared-representation, dataset-conditioned adversarial adaptation design; it is **not** a bank of asset-specific adapters or a physical-asset-conditioned feature pathway.

## What the supervisor feedback does and does not establish

The user's previously recorded supervisor feedback requires a novel hybrid combining Time-Series Foundation Models or self-supervised masked modelling with heterogeneous domain adaptation. The current implementation includes masked self-supervised representation learning, target-domain contrastive learning, and adversarial domain alignment. The recorded feedback does **not** explicitly mandate a per-asset adapter, asset embedding, meta-learning, or mixture-of-experts module.

An earlier architecture discussion recommended asset-aware adapters/domain-specific representation modules as a way to make the heterogeneous adaptation contribution more explicit. That was a design recommendation, not a recorded supervisor instruction or a confirmed requirement in the approved proposal. It must not be silently upgraded into a supervisor requirement.

The current implementation therefore satisfies one defensible interpretation of heterogeneous domain adaptation, but the design question remains material: does the approved methodology expect the framework to condition its feature transformation on asset identity/type, or is dataset-domain adversarial regularisation the intended mechanism?

## Why no adapter is added in this change

- The repository's active methodology and alignment record specify dataset/domain discrimination, not per-asset parameter adapters.
- The title's phrase "heterogeneous assets" identifies the problem setting; by itself it does not prescribe a particular neural module.
- A dedicated adapter would change the architecture, parameter count, training dynamics, ablation design and experimental claims. It cannot be inserted after the 14-variant protocol has been fixed without a protocol version change and a new controlled evaluation.
- A source-code token check cannot establish whether an architecture is scientifically required.
- The appropriate decision is to freeze the approved architecture before the confirmatory 140-run schedules, not to add complexity merely to satisfy a static audit.

## Scope and claims

The defensible implementation claim, based on the current repository, is:

> NADiP uses a shared Transformer representation with adversarial source/target alignment and dataset-domain adversarial regularisation, alongside self-supervised and contrastive learning objectives.

Do not describe this as asset-specific adapter learning, per-asset parameterisation, or demonstrated adaptation to Nigerian facilities.

The current target domain is generated from benchmark windows using simulated stressors. CMAPSS and Petrobras 3W are public benchmark sources; neither is Nigerian operator telemetry. Therefore the current experiments can evaluate benchmark transfer and simulated-domain robustness, not Nigerian field validation.

## Required final cross-check against the approved proposal

Before treating this interpretation as the final thesis design decision, compare it with the supervisor-approved methodology/proposal, specifically any statement requiring:

- a distinct model or adapter for each physical asset, well, equipment family or operating regime;
- asset identity embeddings or asset-conditioned parameters;
- a meta-learning, mixture-of-experts, parameter-efficient fine-tuning or other per-asset adaptation mechanism; or
- an asset-held-out evaluation that isolates adaptation to unseen assets.

If the approved document explicitly requires one of these, record the discrepancy and obtain a supervisor-approved protocol amendment before implementation. Do not silently retrofit the architecture or reinterpret the objective.

## Evidence references

- `configs/nadip.yaml`: `model.n_dataset_domains`, `training.stage3_joint.lambda_d_max`, and `training.stage3_joint.lambda_heterogeneous`.
- `src/models/nadip.py`: shared Transformer, binary domain discriminator, dataset-domain discriminator and gradient reversal.
- `src/training/runner.py`: integration of the two domain losses in joint training.
- `docs/ALIGNMENT.md`: current dissertation-to-code decisions.
- `docs/METHODOLOGY_AUDIT.md`: dataset roles, target-domain simulation and external-validity limits.

**Status for the completion ledger:** no dedicated asset-conditioned adapter is implemented. Supervisor feedback confirms the hybrid self-supervised / heterogeneous-domain-adaptation direction, but the exact approved proposal wording must settle whether asset-conditioned feature adaptation is a required part of the novel framework. Keep this as an explicit architecture decision gate; do not mark it closed based only on the current source audit.

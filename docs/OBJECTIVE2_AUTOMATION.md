# Objective 2 readiness automation

**Purpose:** automate repeatable software-readiness checks for the NADiP framework without launching the dissertation's confirmatory experiment matrices or changing scientific design choices.

## Run

From the repository root, using the project's Python 3.11 environment:

```bash
python scripts/objective2_readiness.py
```

To inspect source/configuration without running tests:

```bash
python scripts/objective2_readiness.py --skip-tests
```

The script writes:
- `results/objective2_readiness/latest.json`
- `results/objective2_readiness/latest.md`

These are generated local results and should be reviewed before any archival or thesis use.

## What it checks

- Transformer encoder and backbone.
- Masked reconstruction head.
- NT-Xent contrastive objective and stage-2 integration.
- Gradient reversal and binary source/target discriminator.
- Dataset-domain discriminator.
- Weibull survival head.
- Checkpoint integrity/resume implementation.
- Full-scale configuration and the 14 declared variants.
- Availability of the project's core Python dependencies.
- Full pytest suite, unless `--skip-tests` is supplied.

The report is an automated source/configuration audit. A detected symbol is not a substitute for code review, mathematical verification, or experimental evidence.

## Explicit design-review item

The current inspected model implements binary source/target discrimination and dataset-domain discrimination. The source audit does not detect a dedicated asset-conditioned adapter. Dataset identity discrimination and asset-specific adaptation are different mechanisms.

Do not add an adapter merely to satisfy a checklist. First establish from the approved thesis methodology whether the intended framework requires:
1. asset identity to be represented explicitly;
2. asset-conditioned parameters/adapters or another defined mechanism;
3. a separate asset-level adaptation loss or constraint; and
4. an evaluation design that can isolate its contribution.

If the thesis does not specify an asset-specific adapter, document the actual dataset/domain-conditioned mechanism accurately rather than retrofitting an unsupported novelty claim.

## Work deliberately not performed

This script does not:
- launch either 140-run matrix (v7 primary or v7c sensitivity);
- train models or overwrite checkpoints;
- add or modify model architecture;
- infer that GRL or SimCLR improves performance;
- generate confirmatory statistics from incomplete runs;
- claim Nigerian operator-data or field validation.

The v7/v7c experiment schedules are shared evidence for Objectives 2 and 3 and must be run once under the controlled protocol in [the full-scale runbook](FULL_SCALE_RUNBOOK.md).

## Exit codes

- `0`: source/config checks complete and test suite passed, or tests intentionally skipped.
- `1`: tests failed or were blocked by missing dependencies.
- `2`: expected source/configuration evidence was not detected.

A non-zero exit is a diagnostic result, not permission to weaken tests or silently change the protocol.

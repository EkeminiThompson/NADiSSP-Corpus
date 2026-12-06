# Statistical analysis report

## Scope and evidence tiers

This report separates the **legacy reduced-scale** analyses from the corrected v7/v7c programme. No corrected-v7/v7c inferential result is reported here because the corresponding completed run aggregates are not present in the repository snapshot.

### Legacy reduced-scale headline

Source: `docs/EVIDENCE_20261205.md`, corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`; 14 variants × 10 matched seeds.

| Target metric | Full NADIP | Source-only Transformer | Paired benefit (95% across-seed CI) | Group-bootstrap 95% CI |
|---|---:|---:|---:|---:|
| AUPRC | 0.462 | 0.397 | +0.065 [+0.015, +0.115] | [+0.031, +0.102] |
| F1 | 0.445 | 0.395 | +0.050 [−0.013, +0.113] | [+0.016, +0.087] |
| RUL RMSE (cycles) | 40.40 | 45.96 | +5.56 [−0.61, +11.73] | [+4.43, +6.64] |

Positive benefits favour full NADIP; for RMSE the benefit is source-only error minus full-model error. The across-seed interval excludes zero only for AUPRC. The group-bootstrap intervals are a different inferential quantity and should not be treated as interchangeable with seed-level intervals.

The pooled AUPRC result is not uniform across datasets: CMAPSS target gain is +0.027 (95% CI −0.025 to +0.079), while the 3W target gain is +0.122 (95% CI +0.049 to +0.196). The 3W source-only comparator is below the reported 3W failure prevalence, and the corpus audit identifies a simulated within-window-variability shortcut. This weakens any broad interpretation of the pooled result.

## Legacy component contrasts

The committed CMAPSS group-bootstrap artifact uses 1,000 group-resampling replicates. It reports, among other contrasts:

- Full NADIP vs source-only Transformer: AUPRC difference +0.0273, 95% group-bootstrap CI [+0.0011, +0.0522].
- Removing GRL from the full model: AUPRC difference +0.0110, CI [−0.0028, +0.0232] (does not exclude zero).
- Removing SimCLR: AUPRC difference +0.0068, CI [−0.0050, +0.0196] (does not exclude zero).
- Removing Weibull: AUPRC difference +0.0610, CI [+0.0368, +0.0827].
- Adding Weibull to GRL-only: AUPRC difference +0.0425, CI [+0.0234, +0.0620].

These are legacy reduced-scale results. The full-vs-source-only contrast changes multiple components simultaneously and cannot attribute the total difference to GRL, SimCLR, pretraining, Weibull or XGBoost. The W3 bootstrap file contains undefined RUL intervals because W3 has no RUL ground truth; NaN is not a valid reportable confidence interval and must be rendered as “not applicable” in downstream tables.

## Corrected-corpus inferential analysis: not yet available

The corrected v7 corpus fixes never-observed 3W samples in the fitted normaliser; v7c additionally centres 3W windows. The corpus audit does not establish model performance. The execution ledger supplied for this project records v7 0/140 and v7c 0/140 completed runs. No corrected paired-seed or group-bootstrap claim should be made until complete result directories are committed and checksummed.

## Required confirmatory analysis plan

1. Freeze v7 as primary and v7c as sensitivity before inspecting model outcomes.
2. Run all predeclared variants on matched seeds and identical split/protocol.
3. Preserve per-seed metrics, test predictions, thresholds, run manifests, corpus and experiment fingerprints.
4. Report AUPRC and F1 for event classification; report RUL metrics only on rows with valid RUL labels (CMAPSS), never on 3W/AI4I/ESPset.
5. Calculate paired seed-level intervals and tests; apply Holm correction within each predeclared family of component contrasts.
6. Resample independent groups (engines/wells), not overlapping windows, for group-cluster intervals.
7. Report dataset-specific effects, class prevalence and baseline performance; do not hide a weak dataset behind pooled metrics.
8. Add calibration, threshold sensitivity, missingness/stressor subgroup and fresh-probe diagnostics.
9. Use explicit null / “not applicable” for metrics unsupported by a dataset. Never serialise NaN as if it were a valid estimate.
10. Treat test-split reuse as a limitation: the current test set has already been used in earlier work, so results remain exploratory absent a genuinely untouched external cohort.


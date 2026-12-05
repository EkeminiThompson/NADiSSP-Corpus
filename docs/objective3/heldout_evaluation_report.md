> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Objective 3 — Three-seed held-out evaluation audit

**Evidence source:** the user's supplied per-seed output from `results/nadip_mac_cpu_multiseed/evaluation.json`, seeds 42, 43 and 44. The output reports the same held-out test population for each seed.

**Important protocol qualification:** the run used `configs/mac_cpu_experiment.yaml`, which explicitly describes itself as a reduced local CPU profile and says its results are exploratory, not dissertation-scale. These findings must not be presented as final full-scale NADIP performance.

## 1. Test population

| Population | Windows | Groups | Notes |
|---|---:|---:|---|
| All test rows | 4,898 | 313 | Overall test population |
| Source domain | 2,039 | 313 | |
| Target domain | 2,859 | 307 | Simulated source-derived target views |
| CMAPSS | 3,680 | 258 | Only dataset with RUL labels |
| Petrobras 3W | 1,218 | 55 | No RUL labels |
| 3W real provenance | 866 | 12 | Small number of independent wells/groups |
| 3W simulated provenance | 352 | 43 | Simulated records; not field validation |

The provenance breakdown sums to the 3W population and must not be interpreted as a breakdown of all 4,898 test rows.

## 2. Three-seed descriptive results

Mean ± sample standard deviation across seeds.

| Metric | Full NADIP overall | Source-only overall | Full NADIP target | Source-only target |
|---|---:|---:|---:|---:|
| AUPRC | 0.5533 ± 0.0814 | 0.4672 ± 0.0408 | 0.4636 ± 0.0776 | 0.4301 ± 0.0485 |
| F1 | 0.5482 ± 0.0337 | 0.4596 ± 0.0322 | 0.4827 ± 0.0308 | 0.4063 ± 0.0370 |
| RUL RMSE | 33.45 ± 3.32 | 37.16 ± 3.62 | 38.53 ± 5.73 | 43.57 ± 5.92 |

Lower RUL RMSE is better. RUL scores are based on RUL-bearing rows only; in this experiment those are CMAPSS rows.

## 3. Paired seed-level comparison

Differences are calculated as Full NADIP minus source-only Transformer. For RUL RMSE, a negative difference favours NADIP.

| Comparison | Seed 42 | Seed 43 | Seed 44 | Mean paired difference |
|---|---:|---:|---:|---:|
| Target AUPRC | +0.0620 | +0.0038 | +0.0348 | +0.0335 |
| Target F1 | +0.0458 | +0.0491 | +0.1344 | +0.0764 |
| Target RUL RMSE | +2.29 | −4.75 | −12.65 | −5.04 |
| Overall AUPRC | +0.1195 | +0.0395 | +0.0993 | +0.0861 |
| Overall F1 | +0.0710 | +0.0530 | +0.1418 | +0.0886 |
| Overall RUL RMSE | +0.62 | −3.56 | −8.20 | −3.71 |

Target AUPRC and F1 favour NADIP in all three seeds. Target RUL RMSE favours NADIP in two of three seeds. Overall RUL RMSE also favours NADIP in two of three seeds.

### Exploratory paired inference

A paired t-test and paired 95% t interval were calculated from the three seed-level differences. The small sample makes these estimates highly uncertain.

| Target metric | Mean difference | Paired 95% CI | Two-sided p |
|---|---:|---:|---:|
| AUPRC | +0.0335 | [−0.0388, +0.1058] | 0.184 |
| F1 | +0.0764 | [−0.0484, +0.2012] | 0.119 |
| RUL RMSE | −5.0376 | [−23.6031, +13.5280] | 0.363 |

| Overall metric | Mean difference | Paired 95% CI | Two-sided p |
|---|---:|---:|---:|
| AUPRC | +0.0861 | [−0.0171, +0.1894] | 0.070 |
| F1 | +0.0886 | [−0.0279, +0.2052] | 0.082 |
| RUL RMSE | −3.7134 | [−14.6763, +7.2496] | 0.282 |

All six paired intervals include zero. None of the unadjusted paired tests reaches 0.05. With only three seeds, these tests are underpowered and should be treated as descriptive uncertainty checks, not definitive evidence of no effect or proof of superiority. No multiplicity adjustment was applied.

## 4. Dataset-level interpretation

### CMAPSS target

- AUPRC differences: −0.0086, +0.0995, −0.0050; NADIP wins one of three seeds.
- F1 differences: −0.0394, +0.0994, +0.0735; NADIP wins two of three seeds.
- RUL RMSE differences: +2.29, −4.75, −12.65; NADIP wins two of three seeds.

CMAPSS does not show a consistent AUPRC or F1 advantage in every seed.

### 3W target

- AUPRC differences: +0.1875, +0.0583, +0.0420; NADIP wins all three seeds.
- F1 differences: +0.3726, 0.0000, +0.3388; NADIP wins two seeds, with both models at zero F1 in seed 43.
- RUL RMSE is unavailable because 3W has no RUL labels in this corpus.

The relative improvement is encouraging, but absolute 3W target AUPRC remains low (approximately 0.21–0.36 for NADIP). Do not translate the relative gains into a claim of reliable 3W operational fault detection.

### Real versus simulated 3W provenance

| Metric | NADIP seed 42 | NADIP seed 43 | NADIP seed 44 |
|---|---:|---:|---:|
| Real provenance AUPRC | 0.2349 | 0.1320 | 0.1122 |
| Real provenance F1 | 0.0000 | 0.0000 | 0.0000 |
| Simulated provenance AUPRC | 0.9647 | 0.8045 | 0.9052 |
| Simulated provenance F1 | 0.8903 | 0.0000 | 0.8276 |

Real provenance contains only 12 independent groups. The 866 windows are not 866 independent field assets. F1 is zero in all three seeds at the primary source-validation threshold. This is a major generalisation limitation.

The very high simulated-provenance AUPRC must not be presented as evidence of Nigerian field performance. The simulated subset is source-derived and can be easier for the model to distinguish.

## 5. Threshold protocol

The primary evaluation uses thresholds calibrated on source-validation labels only and then frozen for test evaluation. This avoids tuning the primary operating threshold on target test labels.

A secondary target-validation-only calibration uses retained target labels (30% target-label fraction). It must be reported as a sensitivity analysis, not substituted for the primary result. The target-calibrated scores answer a different question and should not be mixed in the same headline column.

## 6. Domain-adaptation diagnostics

Three-seed embedding diagnostics supplied in the experiment summary:

| Diagnostic | Pre-adaptation mean ± SD | Post-adaptation mean ± SD |
|---|---:|---:|
| MMD | 0.3123 ± 0.0165 | 0.2538 ± 0.0467 |
| Sinkhorn Wasserstein | 0.6140 ± 0.0439 | 0.4869 ± 0.0674 |
| Mean 1-D Wasserstein | 0.4592 ± 0.0522 | 0.2924 ± 0.0659 |
| External discriminator accuracy | 0.8744 ± 0.0009 | 0.8785 ± 0.0037 |

Mean reductions were approximately 18.7% for MMD, 20.7% for Sinkhorn Wasserstein and 36.3% for mean 1-D Wasserstein. The reduction confidence intervals for MMD and Sinkhorn Wasserstein include zero; the 1-D reduction interval was positive but is based on only three seeds.

The model's internal discriminator accuracy after adaptation was approximately 0.476 ± 0.030, close to chance. This is distinct from the external discriminator accuracy, which remained high. Do not claim that source and target embeddings became indistinguishable: the external discriminator still separates them well.

## 7. Group-bootstrap uncertainty

The supplied prior seed-42 summary reported group-bootstrap intervals (500 requested replicates) for overall and provenance metrics. For real provenance, 449 replicates were valid. These intervals should be reported alongside seed variability only after confirming the exact bootstrap implementation in the code revision used for the run.

Acceptance criteria for the bootstrap implementation:
1. Resample independent asset/well groups, not individual windows.
2. Keep all rows belonging to a sampled group together.
3. Preserve source/target parent pairing where the same physical group contributes to both domains.
4. Recompute AUPRC, F1 and RMSE for each replicate, with invalid single-class replicates handled and counted transparently.
5. Report the number of valid replicates, not only the requested number.
6. Do not treat bootstrap replicates as additional independent training seeds.

The three-seed output alone does not provide enough information to independently verify those implementation details.

The current `cluster_bootstrap_ci` implementation resamples whole dataset/group clusters and produces **marginal metric intervals** for a single model and evaluation subset. It does not calculate a paired group-bootstrap confidence interval for the difference between NADIP and the comparator, nor a joint source/target paired bootstrap preserving the same sampled groups across both domains. The reported paired model comparisons in this audit are paired across the three training seeds using the paired t procedure; they are **not** paired group-bootstrap comparisons. Do not describe them otherwise.


## 8. Defensible thesis interpretation

A defensible statement is:

> Under the reduced-scale CPU experimental configuration, NADIP produced higher target-domain AUPRC and F1 than the source-only Transformer in each of the three evaluated seeds. Mean target RUL RMSE was also lower, although this advantage was not consistent across individual seeds. Performance varied materially by dataset and provenance: gains were more consistent on the 3W target subset than on CMAPSS, while real-provenance 3W fault detection remained weak. These findings provide exploratory evidence that the combined transfer and adaptation pipeline can improve target-domain classification under the simulated experimental conditions; they do not establish statistically conclusive superiority or generalisation to Nigerian field telemetry.

## 9. Outstanding work before Objective 3 can be declared complete

- Confirm the exact Git commit, config fingerprint, corpus fingerprint and checkpoint identity for seeds 42–44.
- Verify the group-bootstrap implementation against the six acceptance criteria above.
- Obtain final-scale evaluation on the intended dissertation architecture and training schedule, or explicitly revise the thesis scope to make the reduced-scale experiment the defined protocol.
- Report computational cost and model size using measured outputs from the same final checkpoints.
- Keep target-calibrated sensitivity results separate from the primary source-calibrated results.
- Keep simulated target evidence separate from real 3W provenance and any future Nigerian field validation.

**Status:** the reduced-scale three-seed evaluation is complete and has been analysed descriptively. Objective 3 is not yet complete as a dissertation-scale validation claim.
# Beyond Marginal Alignment: When Domain Adaptation Fails under Compound Industrial Shifts

**Manuscript status (8 December 2026):** evidence-led analytical draft. The December 5 results remain historical reduced-scale pilot evidence on a distinct corpus. Corrected v7/v7c corpus-integrity and Objective A domain-shift analyses are complete, and the separate 140-run reduced-scale Objective 2 evaluation has been audited. The corrected-v7/v7c full-scale predictive-model matrices were not completed; therefore, this manuscript has no full-scale v7/v7c model-superiority result. All claims must preserve that distinction.

## Abstract

Domain-adaptation methods are often motivated by the intuition that reducing source–target representation discrepancy should improve target prediction. This implication is not guaranteed: marginal alignment can remove predictive structure, hide subgroup failures or optimise a proxy that is weakly related to target risk. We study this issue in heterogeneous industrial predictive maintenance using a multi-stage Transformer pipeline and controlled benchmark-derived shifts. Our analysis separates predictive performance, representation distinguishability and component-level causal attribution. In a historical 10-seed reduced-scale pilot, full NADiP achieved simulated-target AUPRC 0.462 versus 0.397 for a source-only Transformer, but the pooled difference was driven by 3W: the CMAPSS-only difference was +0.027 with a confidence interval crossing zero. GRL and SimCLR showed no demonstrated benefit after planned multiplicity correction, and a fresh linear probe continued to distinguish domains. The pilot also exposed an unresolved 3W window-scaling issue, a fixed split, and an under-trained model. We therefore treat these findings as diagnostic rather than definitive. We propose a compound-shift evaluation that tests whether alignment metrics predict target risk across datasets, stressors and subgroups, and specify the v7 re-evaluation required to validate the analysis.

## 1. Introduction

A domain discriminator near chance is sometimes interpreted as evidence that a representation has become domain-invariant. A lower MMD or other discrepancy measure is similarly treated as evidence of successful adaptation. Neither is sufficient. A representation can become less distinguishable while losing task-relevant information; a discriminator can fail because it is underpowered; and aggregate target gains can be driven by one dataset or a small number of groups.

Industrial time series make these failure modes concrete. Different assets may have distinct sensor scales, sampling regimes, failure prevalence and missingness patterns. Compound perturbations can interact. A method that improves a pooled score may degrade a specific asset family or failure class.

This paper asks: **when does representation alignment predict improved target-domain risk, and when does it fail?**

### Contributions

1. An evaluation framework that jointly measures target predictive risk, representation discrepancy, fresh-probe distinguishability and subgroup performance.
2. A component-level analysis separating GRL, contrastive adaptation, pretraining, Weibull survival modelling and XGBoost.
3. A compound-shift protocol that distinguishes dataset shift from simulated corruption and reports physical-group uncertainty.
4. An evidence-based account of negative and heterogeneous transfer effects, with explicit limits on what reduced-scale experiments establish.

## 2. Hypotheses

- **H1 (proxy mismatch):** reductions in a selected representation discrepancy do not reliably predict improvements in held-out target risk.
- **H2 (negative transfer):** unconditional domain alignment can reduce task performance when domain-specific features are predictive.
- **H3 (aggregation masking):** pooled target metrics can conceal dataset-specific degradation or gains driven by one dataset.
- **H4 (component non-additivity):** the effect of GRL, contrastive learning and auxiliary heads depends on the other components and the dataset.
- **H5 (compound shift):** performance under simultaneous perturbations cannot be inferred from single-stressor results alone.

These are hypotheses to test, not conclusions assumed in advance.

## 3. Experimental system

The current NADiP temporal pipeline combines source-domain masked/contrastive pretraining, target-domain contrastive adaptation, joint supervised learning with binary and dataset-identity adversarial signals, a Weibull-modulated prognostics head, and an XGBoost ensemble. The repository's data protocol uses group-aware splits and source-training-only normalisation. CMAPSS supports RUL evaluation; 3W supports event classification but has no RUL ground truth. AI4I and ESPset are separate modalities/tasks.

The corrected v7 and v7c candidate corpora contain 24,000 windows each, with 50 time steps and 41 channels, and have distinct recorded fingerprints. Their corpus-integrity and Objective A domain-shift audits are complete. The Objective A analysis used 873 matched CMAPSS groups and 151 matched 3W groups, with 1,999 paired permutations per dataset/representation; all four tests reached p=0.0005 (the permutation-resolution floor), and domain-classifier AUC ranged from 0.994252 to 1.000000. These are representation/domain-separability results, not predictive-performance or adaptation-superiority results.

Objective 2's separate reduced-scale evaluation was audited at 140/140 records across 14 variants and ten common seeds. It used corpus fingerprint b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d and experiment fingerprint 3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764. This does not represent full-dissertation-scale corrected-v7/v7c model evaluation. The two 140-run full-scale matrices (280 runs total) were deferred because of funding and compute/storage constraints; no full-scale v7/v7c predictive-superiority claim is available.

## 4. Historical pilot evidence (5 December 2026)

**Scale:** 2-layer Transformer, d_model=64, training schedule 2/1/2/2; 14 variants × 10 seeds; one fixed group-disjoint split; corpus fingerprint `b1ee341a...`. The full dissertation-scale schedule has not been run.

### 4.1 Main target comparison

| Metric | Full NADiP | Source-only Transformer | Paired benefit [95% CI across seeds] |
|---|---:|---:|---:|
| AUPRC | 0.462 | 0.397 | +0.065 [+0.015, +0.115] |
| F1 | 0.445 | 0.395 | +0.050 [-0.013, +0.113] |
| RUL RMSE (CMAPSS only) | 40.40 | 45.96 | +5.56 [-0.61, +11.73] |

Only the across-seed AUPRC interval excludes zero. The group-resampling interval for AUPRC was [+0.031, +0.102]; F1 and RUL group-resampling intervals were positive, but their across-seed intervals crossed zero. These uncertainty sources answer different questions and must both be shown.

### 4.2 Dataset decomposition

| Dataset | Full NADiP AUPRC | Source-only AUPRC | Difference [95% CI] |
|---|---:|---:|---:|
| CMAPSS target | 0.601 | 0.573 | +0.027 [-0.025, +0.079] |
| 3W target | 0.294 | 0.171 | +0.122 [+0.049, +0.196] |

The pooled benefit depends on 3W. The source-only model's 3W score was below the failure prevalence of 0.204, and 3W preprocessing/window scaling was unresolved. This result cannot support a general claim of robust cross-domain superiority.

### 4.3 Component ablation

| Component contrast | Finding at reduced scale |
|---|---|
| Weibull head | AUPRC gain supported in planned single-factor comparisons |
| XGBoost | RUL gain supported; AUPRC gain did not survive test-group resampling |
| Source pretraining | Stronger RUL performance in source-only comparison; no AUPRC/F1 gain demonstrated |
| GRL | No demonstrated target benefit after correction |
| SimCLR | No demonstrated target benefit after correction |
| Full model | Not uniformly best on every target metric; source-pretrained Transformer had lower target RUL RMSE |

These comparisons are evidence about an under-trained configuration, not proof that GRL or SimCLR cannot help at full scale.

### 4.4 Representation diagnostics

A fresh group-disjoint linear probe continued to distinguish source and target representations (approximately 0.99 balanced accuracy on CMAPSS and 0.88 pooled across the compared models). The model's own domain discriminator was near chance, but this disagreement illustrates why the training discriminator alone is not a sufficient alignment diagnostic. Full NADiP reduced CMAPSS embedding MMD relative to source-only (0.507 to 0.416), while pooled MMD change included zero. Adding GRL alone increased pooled embedding MMD (0.218 to 0.419).

## 5. Proposed analysis: alignment–risk decoupling

For each method, seed, dataset, stressor and held-out group, compute:

1. predictive risk (AUPRC, calibration, F1 at source-validation threshold; RUL error where valid);
2. multiple representation discrepancies (MMD, CORAL, Wasserstein/Sinkhorn where justified);
3. fresh domain-probe performance using group-disjoint probe training;
4. task-information retention and subgroup metrics;
5. performance under clean, single-stressor and compound-stressor conditions.

Analyse the association between changes in discrepancy and changes in target risk across methods and stressor conditions. Do not interpret correlation as causation. Use pre-specified contrasts and hierarchical models or paired group bootstrap to account for repeated measurements by seed, dataset and asset group.

A useful diagnostic plot places change in target risk on the vertical axis and change in representation discrepancy on the horizontal axis, with points labelled by method and dataset. Quadrants distinguish alignment with improved prediction, alignment with worse prediction, increased discrepancy with improved prediction, and joint degradation.

## 6. Completed analyses and outstanding predictive evaluation

Completed and archived:
- corrected-v7/v7c corpus integrity and group/provenance audits;
- Objective A source/target domain-shift analysis with 1,999 paired group-label permutations and deterministic replay;
- Objective 2 reduced-scale 140-record audit across 14 variants and ten common seeds, with consistent corpus and experiment fingerprints;
- preservation of the December 5 pilot as historical evidence.

Not completed:
- the corrected-v7 full-dissertation-scale 140-run predictive-model matrix;
- the separate corrected-v7c full-dissertation-scale 140-run sensitivity matrix;
- full-scale v7/v7c paired predictive-performance estimates and superiority claims.

The full-scale matrices were deferred because of funding and compute/storage constraints. Any future predictive-model comparison must verify run-record, configuration, experiment and corpus fingerprints; inspect checkpoint integrity; report CMAPSS and 3W separately; include group-level uncertainty; and resolve or transparently quantify the 3W window-scale issue. The Objective A domain-separability results must not be substituted for these predictive comparisons.

## 7. Limitations

The historical pilot used one fixed split and a reduced model. It was under-trained and the target test split had been used in earlier pilots. The 3W scaling issue was unresolved. Public benchmark-derived target perturbations are not field data. The number of independent real 3W failure-positive groups is limited. The current CPU environment cannot establish dissertation-scale performance. These limitations materially constrain the strength of any conclusion.

## 8. Conclusion

Representation alignment is a proxy objective, not a guarantee of predictive transfer. The December 5 pilot illustrates why domain-specific performance, fresh-probe diagnostics, component ablations and group-level uncertainty should accompany aggregate scores. The corrected-v7/v7c domain-shift analyses are complete, but they answer a different question from predictive transfer. The full-scale model-comparison programme remains future work; until it is funded and executed, conclusions must remain limited to the audited reduced-scale pilot and the completed domain-separability analyses.

## References to complete

Verify primary literature on domain adaptation, invariant representation learning, negative transfer, discrepancy measures, industrial prognostics, group-robust evaluation and statistical testing. Cite original sources rather than secondary summaries.

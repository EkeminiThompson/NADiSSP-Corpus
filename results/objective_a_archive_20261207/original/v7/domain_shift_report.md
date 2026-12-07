# Objective A: Domain-shift analysis

- Corpus fingerprint: d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f
- Analysis population: source-training and target-training rows only (split=0)
- Permutations: 1999
- MMD group limit: all matched groups
- Random seed: 42

## Outputs

- feature_shift.csv: KS statistic, BH-adjusted q-value, Wasserstein-1 distance and PSI.
- multivariate_domain_shift.json: paired group-level MMD permutation test and group-disjoint domain-classifier AUC.
- raw_missingness.csv: raw loader missingness metadata before imputation.

## Interpretation safeguards

- Analyses are conducted separately within each dataset; unrelated channels are never pooled.
- Target observations are synthetic stressor-augmented views of benchmark source windows, not Nigerian operator telemetry.
- Multivariate inference uses group-level means; permutation swaps source/target labels within paired groups.
- KS p-values are descriptive because multiple windows may share an equipment group; BH adjustment does not remove within-group dependence.
- AI4I is static tabular data and ESPset is frequency-domain data; neither is misrepresented as a temporal series.
- No RUL target is assigned to 3W, AI4I or ESPset.
- Domain-classifier AUC measures distinguishability, not predictive performance or adaptation success.
- These results do not establish field generalisability.

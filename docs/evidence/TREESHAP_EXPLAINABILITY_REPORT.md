# TreeSHAP explainability report

## Status: not executed as a completed final-model analysis

The repository includes explainability-related implementation and a feature path, but this snapshot does not provide a verified TreeSHAP result package tied to the corrected v7 final model. No feature-importance ranking, SHAP value, local explanation or stability statistic is asserted in this report.

## Why the result is blocked

TreeSHAP requires a fitted tree estimator (the XGBoost component), the exact feature construction and column order used at training, a compatible background/reference population, and held-out observations with known labels. A feature-name list alone is insufficient: the feature vector must be aligned exactly with the model input and the saved checkpoint/config provenance.

## Required execution protocol

1. Select the final v7 model and seed(s) after corrected confirmatory evaluation.
2. Load the exact XGBoost estimator and feature builder from that run; assert feature count, order, dtype and finite-value policy.
3. Use training-only background rows; do not use test labels to select features or tune explanations.
4. Compute TreeSHAP values for a predeclared held-out sample and save per-row values, expected value, feature names, model hash, corpus fingerprint, experiment fingerprint and seed.
5. Aggregate global mean absolute SHAP by feature and by sensor family; retain signed distributions and interaction analysis where computationally justified.
6. Check stability across seeds and dataset/domain subgroups. Report confidence intervals or rank stability rather than a single unqualified bar chart.
7. Compare explanations with domain knowledge only as a qualitative review; do not imply causal feature effects.
8. Archive raw values and checksums, plus plots and a machine-readable summary.

## Publication boundary

Until the above artifacts exist, describe explainability as an implemented capability or planned evaluation—not as a completed empirical result. SHAP attribution is associational and does not establish causal mechanisms or engineering failure physics.

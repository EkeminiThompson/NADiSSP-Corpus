# NADiP methodology and implementation audit

**Status:** the methodology corrections described here are integrated into the current mainline implementation. This document records the active protocol and its limitations; dissertation-scale experiments and any Nigerian field validation remain separate evidence requirements.

## 1. Dataset roles and modality boundaries

| Dataset | Valid role in the project | Not to claim |
|---|---|---|
| NASA CMAPSS | Temporal multivariate telemetry; current and only validated RUL source | Nigerian oil-and-gas field telemetry |
| Petrobras 3W | Temporal oil-and-gas event classification; real wells and simulated instances | Nigerian field validation or RUL ground truth |
| AI4I 2020 | Separate static product-instance classification benchmark (scripts/ai4i_experiment.py) | A time series, a NADiP temporal adaptation domain, or an RUL source |
| ESPset | Separate pump/frequency-domain fault experiment (scripts/espset_experiment.py) | A run-to-failure trajectory or RUL source |

AI4I rows are no longer grouped into arbitrary pseudo-sequences for the temporal transformer. Its standalone benchmark excludes UDI, Product ID and failure-mode indicator columns from predictors. ESPset's published spectra remain outside the temporal corpus unless the explicitly configured frequency-band adapter is being studied as a separate experiment.

## 2. RUL and survival target semantics

- RUL regression ground truth is available from CMAPSS only.
- event_class is a health/event classification label. It is never a survival event indicator.
- The corpus persists a separate binary survival_event.
- A known residual-life target at or below the configured cap is an observed event (1); a target above the cap is right-censored at the cap (0). Rows without RUL are excluded from survival loss.
- The Weibull likelihood uses the proportional-hazards survival term, including the learned risk score.
- The optional Cox partial likelihood uses complete risk sets and Breslow handling for tied event times. It is trained full-batch because arbitrary mini-batch risk sets are invalid.
- RUL metrics and deployed RUL output are emitted only for datasets with RUL ground truth. The serving API reports fault probability for 3W but does not present an unvalidated 3W RUL estimate.

The Weibull model is a residual-life model on the available CMAPSS RUL labels; it must not be described as lifetime-from-commissioning without a justified age/time-origin variable.

## 3. Group integrity and 3W event coverage

- Real 3W files are grouped by physical well ID, not by event-file timestamp.
- Simulated files are grouped by stable simulation ID, with hyphen/underscore filename variants normalised.
- Real and simulated namespaces are distinct.
- All windows and segments from a group remain in one split. Target views inherit their source group's split.
- The configured target quota may exceed the number of selected source windows. In that case, target views are sampled with replacement from source parents and independently augmented; each target row retains its exact parent index and inherits that parent's group and split. Repeated target views are correlated augmented observations, not additional independent engines or wells. The audit reports parent reuse and maximum views per parent; inferential uncertainty must still be clustered by physical group.
- 3W split repair is multi-label at the group level. It attempts to preserve each event class and provenance category in train, validation and test when represented by at least three independent groups and when a coverage-preserving move is feasible.
- corpus_meta.json records group counts, event-by-split group counts and real/simulated group counts. Report these with the performance metrics.
- A class represented by only a handful of independent wells/simulations remains statistically fragile even if it appears in every split. Window counts do not substitute for independent groups. Predictive metrics are computed at the window level. The implemented `cluster_bootstrap_ci` resamples whole dataset/group clusters and produces marginal per-model metric intervals; it does not provide paired group-bootstrap intervals for NADIP-minus-comparator differences. Confidence intervals across training seeds quantify seed variability, not asset-population uncertainty. Report independent group counts and do not present seed intervals as asset-population confidence intervals.

## 4. Missing labels and sensor missingness

- A 3W row with a missing/non-finite/non-integral class label is unlabelled, not normal.
- Such rows divide a file into contiguous labelled segments; no window crosses an unlabelled interval.
- Non-finite or float32-out-of-range sensor readings are treated as missing.
- Sensor gaps are forward-filled from past observations. Leading gaps are zero-initialised rather than back-filled from future measurements. Entirely missing channels become zero.
- Per-channel raw missingness and all-missing segment counts are recorded in corpus metadata. The current temporal model receives imputed sensor values, not a separate raw-missingness mask channel; therefore the model is not explicitly mask-aware. Treat this as a limitation and a candidate sensitivity experiment, especially for the heavily missing 3W flow channels.
- Deployment packet-loss imputation and serving preprocessing follow the same causal leading-gap policy.

## 5. Preprocessing and validation boundaries

- Normalisation statistics are fitted only on source-domain training rows. If a present dataset has no source training rows, corpus construction fails rather than fitting on validation/test data.
- The configured 8–20% failure-prevalence release check is calculated on source-domain training rows only, because the primary classification task loss is source-only. Target-label availability is reported separately and must not alter this primary prevalence diagnostic.
- The target task loss remains source-only under the default configuration (target_label_in_task_loss: false).
- The primary F1 operating threshold is calibrated on source-validation labels only. This is the primary label-free target evaluation.
- A secondary threshold is calibrated using only the retained target-validation labels (30% by default). Its test metrics are reported separately as a target-calibrated sensitivity analysis.
- Test labels are used only for final evaluation, never for threshold selection or training.

## 6. Stressor scope

The temporal CMAPSS/3W matrix currently exercises five time-series stressors: humidity, dropout, corrosion, sampling and wave effects. The draft sabotage stressor was assigned only to AI4I. Since AI4I is now treated as static tabular data, sabotage is not counted as a completed temporal stressor and must not be claimed as evaluated until a separate static-row corruption protocol is defined and run.

The simulated stressors are controlled robustness scenarios. They do not constitute evidence of observed Nigerian field conditions.

## 7. Geographic and external-validity limits

The current public datasets do not constitute a Nigerian field telemetry cohort. CMAPSS is an aviation-engine benchmark; 3W is an oil-and-gas benchmark from Petrobras; AI4I is manufacturing data; ESPset is pump/frequency-domain data. Nigerian operational stressors are simulated in the current protocol. The thesis must distinguish benchmark transfer, simulated robustness and actual Nigerian field validation. The last requires ethically and operationally approved Nigerian asset data.

## 8. Rebuild and release gate

The protocol version is embedded in result/checkpoint fingerprints. Existing corpora, checkpoints and result JSONs from earlier semantics must not be reused as if they came from this protocol.

Before updating thesis tables:

1. Build a new candidate corpus from the user's local raw datasets; preserve the existing processed corpus.
2. Run scripts/audit_corpus.py against the candidate output. Inspect its JSON and confirm group/event/provenance coverage, missingness, RUL availability, parent mapping and source/target split integrity.
3. Run smoke tests and a small training run.
4. Run the full multi-seed ablation/evaluation protocol on suitable compute.
5. Regenerate economic, deployment, SHAP and figure outputs from the new result files.
6. Reconcile every thesis table/figure with the exact result artifact and protocol version.

Do not commit raw datasets, private credentials, .env files or access tokens.

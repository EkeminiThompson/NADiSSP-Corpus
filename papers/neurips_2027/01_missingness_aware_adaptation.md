# Missingness-Aware Domain Adaptation for Heterogeneous Industrial Time Series

**Manuscript status:** concept-stage research draft. The method below is a proposed contribution, not a description of a completed implementation. No performance claim is made. The novelty claim must be checked against the current literature before submission.

## Abstract

Industrial predictive-maintenance models are often transferred between assets whose sensors differ not only in operating distributions but also in availability, sampling quality and failure-dependent observation patterns. Conventional domain adaptation typically aligns representations while treating missingness as a preprocessing nuisance. This paper proposes **Missingness-Conditioned Invariant Adaptation (MCIA)**, a framework that represents each observation together with its sensor-availability process and learns domain-transferable predictive features without forcing missingness patterns themselves to become invariant. MCIA separates (i) value content, (ii) observation-process information and (iii) domain context; uses masked temporal reconstruction to preserve information in observed channels; and conditions adaptation on an explicit missingness representation. A selective alignment objective is designed to avoid erasing predictive information when missingness is domain- or outcome-informative. We outline a controlled evaluation on heterogeneous industrial time-series benchmarks, including source-parent-preserving synthetic corruption, group-disjoint splits and missingness-mechanism stress tests. The current NADiSSP repository provides a reproducible industrial corpus pipeline, missing-aware data preparation and masked reconstruction components, but does not yet implement or validate the complete MCIA method. Consequently, this draft specifies the scientific hypothesis and required experiments rather than reporting efficacy.

## 1. Introduction

Predictive maintenance is a transfer problem: a model trained on one fleet, asset family or operating regime is expected to remain useful on another. The target distribution may differ in operating conditions, sensor calibration, asset age, failure prevalence and instrumentation. Missingness adds a second shift. A sensor may be absent because of communication loss, maintenance policy, hardware failure, operating regime or an event that itself predicts degradation. These mechanisms are not interchangeable.

A common pipeline imputes missing values and then adapts a representation. This can conceal the observation process and can make two domains appear closer by construction. Conversely, blindly aligning missingness indicators can erase useful domain- or outcome-specific information. The central hypothesis is therefore not that all domain information should be removed, but that **value representations should be aligned conditionally on an explicit model of observation reliability, while predictive missingness information is retained**.

This is a methodological proposal. The contribution will only be established if controlled experiments show that explicit observation-process modelling improves target generalisation and calibration over strong imputation, mask concatenation and domain-adaptation baselines.

### Contributions (to be established)

1. A formal decomposition of multivariate time-series observations into values, masks and observation-process context.
2. MCIA, a proposed selective-alignment objective that distinguishes value shift from observation-process shift.
3. A benchmark protocol for MCAR-like, MAR-like and MNAR-like missingness, including sensor dropout, burst loss and asset-dependent missingness.
4. A group-aware evaluation that tests when missingness-aware adaptation helps, fails or causes negative transfer.

## 2. Problem formulation

Let source and target domains be indexed by (d\in\{s,t\}). For asset group (g), let (X\in\mathbb{R}^{T\times C}) be a multivariate sequence, (M\in\{0,1\}^{T\times C}) its observation mask, (D) a domain descriptor, and (Y) a predictive-maintenance target. The observed input is (X^{obs}=M\odot X). The observation process is described by (P(M\mid X,Y,D,g)), which may differ between domains.

The transfer objective is to learn (f_\theta(X^{obs},M,D)) whose predictive risk on the target domain is low, while avoiding leakage from target test labels. In particular, the desired representation should preserve prognostic information in both values and informative missingness, rather than imposing unconditional domain invariance.

## 3. Proposed method: MCIA

### 3.1 Three-path representation

The architecture contains three encoders:

- **Value encoder** (h_x(X^{obs},M)), which processes observed values and uses the mask to prevent imputed placeholders from being interpreted as measurements.
- **Observation encoder** (h_m(M,\Delta t)), which represents channel-wise availability, burst lengths and elapsed time since observation.
- **Context encoder** (h_d(D)), which encodes known acquisition metadata and domain descriptors available at inference.

A gated fusion module produces (z=\phi(h_x,h_m,h_d)). The task head predicts failure risk and, where valid labels exist, remaining useful life. The architecture must not infer unavailable metadata or use asset identifiers as shortcuts.

### 3.2 Selective conditional alignment

Instead of forcing (z) to be domain-invariant unconditionally, define a conditional alignment loss over value features:
\[
\mathcal{L}_{align}=\sum_{k} w_k(M,D)\,\operatorname{D}(P(z_x\mid D=k,M\in\mathcal{S}),Q(z_x\mid D=k,M\in\mathcal{S})),
\]
where \(\mathcal{S}\) denotes overlap-support strata and \(w_k\) downweights strata without adequate cross-domain support. Candidate discrepancies include CORAL, MMD and an adversarial discriminator. The observation encoder is not forced to discard all domain information; instead it is regularised to retain predictive signal while penalising spurious acquisition shortcuts.

### 3.3 Masked reconstruction and observation-process objective

A reconstruction term is evaluated only at artificially hidden, originally observed entries:
\[
\mathcal{L}_{rec}=\frac{\sum_{t,c} A_{tc}\,\ell(\hat X_{tc},X_{tc})}{\sum_{t,c} A_{tc}},
\]
where (A) marks deliberately masked values. Naturally missing entries are never treated as reconstruction targets. A separate observation-process objective predicts mask transitions or dropout bursts from past context, without accessing future values.

### 3.4 Full objective

\[
\mathcal{L}=\mathcal{L}_{task}+\lambda_r\mathcal{L}_{rec}
+\lambda_o\mathcal{L}_{obs}+\lambda_a\mathcal{L}_{align}
+\lambda_c\mathcal{L}_{cal}.
\]
All weights must be selected on source validation and/or a declared target adaptation validation protocol. Target test labels remain sealed.

## 4. Relationship to the current repository

The current NADiSSP implementation includes a 41-channel temporal representation, missing-aware corpus handling in the v7 pipeline, masked reconstruction during source pretraining, target-domain contrastive learning, binary domain adversarial training and a dataset-identity discriminator. These components motivate MCIA but are not equivalent to it. In particular, the repository does not yet establish the proposed observation-process encoder, support-aware conditional alignment or the full MCIA objective. The method must be implemented as a separately versioned variant and tested against the current model.

## 5. Experimental design

### 5.1 Data and task boundaries

Use CMAPSS for temporal prognostics and 3W for event classification. Do not assign RUL targets to 3W. AI4I is a separate static classification benchmark; ESPset is a frequency-domain fault-diagnosis dataset and must not be treated as a temporal sequence. The target domain in the present corpus is simulated from public benchmark windows, not collected Nigerian operator telemetry.

### 5.2 Missingness interventions

Create source-parent-preserving interventions with explicit random seeds:

| Mechanism | Construction | Scientific question |
|---|---|---|
| MCAR-like | independent channel/time masks | Does the method tolerate uninformative random loss? |
| MAR-like | mask probability depends on observed channels and operating context | Does context conditioning help? |
| MNAR-like | mask probability depends on latent value or event state | Can the model exploit informative missingness without leakage? |
| Burst dropout | contiguous time intervals absent | Does temporal availability modelling help? |
| Sensor outage | complete channel removed for a period | Does the model degrade gracefully? |
| Cross-domain mask shift | source and target have different mask rates/mechanisms | Does conditional alignment avoid negative transfer? |

MNAR interventions require careful interpretation because the mechanism depends on unobserved values; the simulator must record the mechanism and preserve parent identifiers.

### 5.3 Baselines and ablations

At minimum compare: source-only ERM; imputation-only; value-plus-mask concatenation; masked autoencoder without adaptation; CORAL; MMD; DANN/GRL; contrastive adaptation; current NADiP; MCIA without conditional alignment; MCIA without observation encoder; MCIA without reconstruction; and a simple missingness-only predictor as a shortcut diagnostic.

### 5.4 Statistical protocol

Use physical-group-disjoint splits. Repeat across independent split seeds, not only model initialisation seeds. Report asset-level and seed-level uncertainty separately. Pre-register primary outcomes (target AUPRC and calibration error for classification; RMSE/MAE and interval coverage for RUL). Report performance by dataset, missingness mechanism, severity, failure prevalence and number of independent positive groups. Use paired group bootstrap and multiplicity correction for planned ablations.

## 6. Results

**No MCIA results are available yet.** This section must remain unfilled until the proposed method is implemented and evaluated. December 5 reduced-scale NADiP results are not evidence for MCIA.

## 7. Limitations and threats to validity

Synthetic missingness cannot fully reproduce real sensor maintenance policies or communication failures. Public benchmark diversity does not establish transfer to Nigerian facilities. Conditional alignment may fail when source and target have little overlap support. MNAR simulation assumptions may be misspecified. Group counts, not window counts, determine the effective sample size for asset-level generalisation.

## 8. Conclusion

MCIA proposes to treat missingness as part of the domain-transfer problem rather than as a preprocessing defect. Its central claim is testable: explicit modelling of observation processes, combined with selective conditional alignment, should improve robustness under cross-domain missingness shift without erasing informative availability patterns. The claim remains a hypothesis until the planned implementation and experiments are complete.

## References to complete

Build a verified literature review covering domain adaptation, missing-data mechanisms, time-series representation learning, masked modelling, invariant prediction, conditional alignment and industrial prognostics. Every citation must be checked against the original publication; do not insert unverified bibliographic metadata.

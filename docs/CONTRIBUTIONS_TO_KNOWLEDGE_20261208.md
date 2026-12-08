# 5.5 Contributions to Knowledge

**Researcher and author:** Ekemini Thompson ([ORCID 0009-0006-0072-3905](https://orcid.org/0009-0006-0072-3905)), Nnamdi Azikiwe University, Awka, Nigeria.

This section states the original contribution of the doctoral research. The work is not reducible to an individual model score or a single experiment: it comprises the conception and implementation of the NADiP framework, the methods needed to study heterogeneous industrial data, the experimental and evidence-audit infrastructure, and the computational and economic evaluation. The claims below distinguish methodological/software contributions from empirical findings and from external validation that remains future work.

This study contributes an integrated, modality-aware and reliability-informed approach to predictive maintenance for heterogeneous industrial assets, with particular attention to operating constraints relevant to Nigeria and other data-scarce industrial settings. The contributions are expressed below in terms of the framework, methods, implementations and empirical evidence developed in the study.


### Operational definition of heterogeneity

In this thesis, heterogeneity means meaningful differences among assets and their data across equipment class, operating regime, sensor/instrumentation configuration, telemetry characteristics and source–target data distributions. Such variation can create domain shift and make direct transfer of a predictive-maintenance model unreliable. The benchmark design represents selected dimensions through temporal turbofan and offshore-well data (CMAPSS and 3W), a separate tabular manufacturing dataset (AI4I 2020), and a separate frequency-domain pump-vibration dataset (ESPset). These are modality-specific research streams, not a claim that one temporal checkpoint consumes all four datasets.

The phrase “Nigeria’s oil and gas assets” identifies the intended application context and motivating problem. The current experiments do not constitute a representative Nigerian operator dataset or independent validation across Nigerian facilities: Nigerian-relevant temporal target conditions are simulated from benchmark data. This boundary is explicit and is expanded in [the title-scope definition](HETEROGENEITY_TITLE_SCOPE_20261208.md).


## 1. Unified multi-objective predictive-maintenance architecture

The study develops the Nigerian-Adapted Domain-Invariant Prognostics (NADiP) framework, integrating task-specific prediction, adversarial domain alignment through a Gradient Reversal Layer (GRL), self-supervised contrastive representation learning using SimCLR/NT-Xent, and Weibull-based survival modelling. The resulting composite optimisation objective is expressed as:

\[
\mathcal{L}_{\mathrm{total}} =
\mathcal{L}_{\mathrm{task}}+
\lambda_d\mathcal{L}_{\mathrm{domain}}+
\lambda_c\mathcal{L}_{\mathrm{contrastive}}+
\mathcal{L}_{\mathrm{survival}}.
\]

The contribution is the formalisation and implementation of these complementary learning objectives within a common predictive-maintenance architecture, enabling task prediction, representation learning, domain adaptation and reliability-aware modelling to be studied in one framework.

## 2. Physics-informed, multi-disturbance augmentation methodology

The study develops a configurable augmentation methodology that represents operating disturbances relevant to industrial assets in emerging-economy environments. Its perturbation families include humidity-related drift, telemetry dropout, sabotage-like signal impulses, corrosion-related trends, sampling-rate mismatch and wave-induced cyclic loading. The perturbations are motivated by physical and operational mechanisms rather than arbitrary noise injection, and are allocated to relevant signal channels.

The methodology is used with a modality-aware benchmark design spanning NASA CMAPSS, AI4I 2020, Petrobras 3W and ESPset. The datasets are treated according to their data structures: CMAPSS and 3W provide temporal data for their respective prognostic/event tasks, AI4I is a tabular classification task, and ESPset is a frequency-domain spectral diagnosis task. This provides a reproducible way to study disturbance sensitivity across heterogeneous industrial benchmark modalities without treating unlike datasets as interchangeable time series.

## 3. Ablation-based examination of interactions among learning components

The study implements a component-isolating evaluation design to examine the respective and combined roles of adversarial domain alignment, contrastive representation learning and reliability-aware modelling. The design uses group-disjoint evaluation, matched seeds, single-factor ablations and uncertainty estimation at the training-seed and held-out equipment-group levels.

The archived reduced-scale evaluation contains 140 run records across 14 variants and ten common seeds. The held-out group-bootstrap analysis used 1,000 replicates, 307 groups and 2,859 rows. The evidence supports a structured examination of component interactions and makes clear which effects are supported by the available reduced-scale results. This contribution is the implemented ablation and uncertainty-analysis methodology, together with its evidence-bounded interpretation, rather than an unqualified claim that every component independently improves performance.

## 4. Nigerian-context Monte Carlo TCO/NPV evaluation framework

The study develops a reproducible five-year total-cost-of-ownership (TCO) and net-present-value (NPV) Monte Carlo framework for examining the economic implications of predictive maintenance in a Nigerian industrial operating context. The model incorporates Nigerian pipeline-study scenario anchors, including a reported baseline of 30 downtime days per year, a 60% downtime-reduction mode, annual maintenance expenditure of ₦1.5 billion and a reported 36.7% maintenance-spend reduction. Separate multi-site study estimates are retained as upper sensitivity anchors.

The 20,000-draw execution (seed 42) produced five-year NPV P5, median and P95 values of approximately ₦5.770 billion, ₦13.888 billion and ₦31.495 billion, respectively. Undiscounted five-year TCO savings were approximately ₦12.414 billion, ₦27.612 billion and ₦60.448 billion. These are conditional scenario projections under explicit assumptions, not measured NADiP savings or guaranteed commercial returns. The contribution lies in the reproducible economic-evaluation framework, the use of locally reported operating-cost evidence as scenario anchors, and transparent uncertainty reporting.

## 5. Implemented serving prototype and quantified computational/resilience evaluation

The study implements a containerised predictive-maintenance serving prototype using FastAPI, with preprocessing, alert-level logic, cached fallback behaviour and a feedback buffer. It also evaluates computational performance and selected disruption scenarios using reproducible benchmark-derived inputs.

The host CPU batch-one full-pipeline benchmark, with XGBoost enabled, recorded mean latency of approximately 11.735 ms, p50 latency of 11.678 ms, p95 latency of 12.779 ms, throughput of 85.22 sequences per second and peak process memory of approximately 433.29 MB. Neural-component ONNX parity was separately evaluated; the exported ONNX component does not include XGBoost. Packet-loss and outage experiments provide benchmark/simulation evidence about behaviour under disrupted telemetry. The contribution is an implemented prototype and a measured, reproducible computational evaluation—not a claim of production deployment or validation on intended field hardware.

## 6. Sensor-vulnerability-informed perturbation allocation

The study develops an explicit mapping from industrial sensor categories and signal channels to plausible physical or operational vulnerability mechanisms. The mapping considers pressure transducers, piezoelectric vibration sensors, RTDs/thermocouples and motor-current sensing, and relates them to mechanisms such as humidity ingress, mounting or corrosion effects, power-related interruption and communication-line disruption.

This mapping is operationalised in the augmentation design by linking perturbation types to relevant channels and signal characteristics. It provides a physically motivated rationale for disturbance generation and makes the augmentation procedure more interpretable and reproducible. The contribution is the structured sensor-to-mechanism mapping and its use in the experimental pipeline.

## 7. Modular framework for heterogeneous, data-constrained industrial maintenance

The study develops NADiP as a modular framework for predictive maintenance under limited labelled data, domain heterogeneity and imperfect telemetry. Its design combines transfer-learning mechanisms, domain adaptation, contrastive representation learning, reliability-aware prediction, modality-specific data handling and a serving prototype.

The framework is examined using four public industrial benchmark families with distinct asset and data characteristics: turbofan run-to-failure histories (CMAPSS), manufacturing-process observations (AI4I 2020), offshore well-event data (3W) and electric-submersible-pump spectra (ESPset). The work keeps temporal prognostics, event classification, tabular classification and spectral fault diagnosis analytically distinct. This provides a modular research and implementation template that can inform future predictive-maintenance studies in data-constrained industrial environments, including but not limited to Nigeria.

## Consolidated contribution

Taken together, these contributions comprise: (i) an integrated multi-objective architecture; (ii) a physics-informed disturbance-generation methodology; (iii) a component-ablation and uncertainty-analysis protocol; (iv) a Nigerian-context probabilistic economic-evaluation framework; (v) an implemented serving prototype with measured host performance and simulated resilience evaluation; (vi) a sensor-vulnerability-to-perturbation mapping; and (vii) a modular, modality-aware framework for heterogeneous industrial maintenance. Their originality resides in the combination, operationalisation and evidence-backed evaluation of these elements within the NADiP research programme.


## Authorship and contribution statement

Ekemini Thompson is the researcher and author responsible for the NADiSSP-Corpus/NADiP research programme documented here. The repository records the research implementation and evidence trail: framework design, data and modality handling, experiment configuration, analysis code, evaluation protocols, reproducibility checks, deployment prototype, economic scenario modelling and thesis-facing synthesis. The public software release is a citable research output associated with the doctoral study. Any future co-authorship on derivative manuscripts must reflect the actual intellectual and practical contributions of each contributor and be agreed before submission.

The contribution should be evaluated as an integrated body of doctoral work. Its limitations are stated explicitly because the full corrected-v7/v7c confirmatory campaign and independent Nigerian operator/field validation were not completed. Those limitations constrain the corresponding claims; they do not negate the implemented framework, completed analyses, archived evidence, methods or software contributions described above.

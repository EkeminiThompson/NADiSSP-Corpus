# Economic performance evaluation: TCO and NPV scenario protocol

**Evidence cut-off:** 8 December 2026  
**Implementation:** `scripts/economic_scenario_analysis.py`  
**Reproducible execution:** `python scripts/economic_scenario_analysis.py --simulations 20000 --seed 42 --assets 1 --horizon 5`

## Status and completion boundary

The TCO/NPV Monte Carlo scenario-analysis method is implemented as a single standard-library Python script. A deterministic self-test and a 20,000-draw execution are run by the dedicated GitHub Actions workflow. The workflow publishes the summary, draw-level CSV, assumption register, report and SHA-256 manifest as a 90-day artifact.

This closes the **reproducible economic scenario-modelling deliverable**. The dedicated workflow completed successfully: deterministic self-test passed and 20,000 Monte Carlo draws ran with seed 42. The generated artifact is retained for 90 days. It does not close operator-calibrated economic validation or establish realised savings, investment-grade returns, or Objective (c) in its entirety.

## Model

The analysis compares a five-year baseline maintenance scenario with a NADiP-enabled scenario for one representative asset, scalable with the `--assets` argument.

- Baseline TCO: maintenance expenditure plus downtime contribution-at-risk.
- NADiP TCO: initial implementation and training costs, residual maintenance expenditure, and recurring platform/support expenditure.
- Annual benefit: assumed avoided downtime contribution-at-risk plus assumed maintenance-spend reduction.
- NPV: negative initial implementation/training expenditure plus discounted annual incremental net cash flows.
- Annual nominal costs and benefits escalate using sampled inflation; cash flows are discounted using a sampled nominal hurdle rate.
- Downtime contribution-at-risk is specified net of direct maintenance expenditure to reduce double counting.

For each Monte Carlo draw, uncertain inputs are sampled from triangular distributions. The fixed random seed makes the run reproducible. Reported uncertainty includes P5, median and P95 NPV/TCO savings, the share of simulations with positive NPV, and the share achieving payback within the five-year horizon.

## Assumption register and provenance

All ranges are in the executable script and exported to `assumption_register.csv`.

| Input | Low | Mode | High | Provenance and interpretation |
|---|---:|---:|---:|---|
| Failures per asset-year | 2.0 | 4.7 | 7.0 | 4.7 is retained from the supplied thesis draft as an unverified scenario mode; it is not an audited NUPRC/NNPC rate. Bounds are analyst sensitivity values. |
| Downtime per failure | 12 h | 36 h | 96 h | Analyst scenario envelope; replace with operator outage/work-order logs. |
| Net contribution at risk per downtime hour | ₦1m | ₦5m | ₦20m | Analyst envelope, not gross revenue or an observed operator figure. |
| Avoidable failure fraction | 5% | 20% | 40% | Scenario assumption; not inferred from AUPRC/F1 or outage/EWC simulation. |
| Annual maintenance spend | ₦20m | ₦60m | ₦150m | Analyst envelope; replace with operator maintenance ledger. |
| Maintenance-spend reduction | 2% | 10% | 20% | Scenario assumption informed by general PdM cost-comparison literature; not a measured NADiP effect. |
| Initial implementation CAPEX | ₦30m | ₦80m | ₦200m | Analyst envelope; requires vendor quotations. |
| Initial training/change cost | ₦5m | ₦15m | ₦40m | Analyst envelope; requires operator estimates. |
| Annual platform/support OPEX | ₦10m | ₦25m | ₦60m | Analyst envelope; requires vendor/operator quotations. |
| Annual inflation | 10% | 14.06% | 20% | Scenario range; 14.06% is the CBN website headline inflation indicator at the evidence cut-off, not a five-year forecast. |
| Nominal discount rate | 15% | 23% | 30% | Analyst hurdle-rate sensitivity envelope. The 23% mode is a scenario anchor only, not the CBN MPR treated as WACC. Obtain the operator's nominal WACC/hurdle rate. |

The cost and effectiveness ranges are explicitly provisional. They are not literature-derived Nigerian operator facts. The literature justifies the TCO life-cycle framing and use of uncertainty simulation, not direct transfer of foreign cost rates into Nigeria.

## Literature and macroeconomic sources

1. Roda, I., Arena, S., Macchi, M. and Orrù, P.F. (2019). *Total Cost of Ownership Driven Methodology for Predictive Maintenance Implementation in Industrial Plants*. [Repository record](https://hdl.handle.net/11584/279696). Supports life-cycle TCO framing and Monte Carlo cost analysis; foreign case-study values are not imported.
2. Thomas, D. and Weiss, B. (2021). *Maintenance Costs and Advanced Maintenance Techniques in Manufacturing Machinery: Survey and Analysis*. NIST. [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC9890517/). Supports maintenance-strategy cost comparison and uncertainty; US estimates are not transferred as Nigerian rates.
3. Central Bank of Nigeria (24 November 2026). *Monetary Policy Communique No. 165*. [Official communique](https://www.cbn.gov.ng/Out/2026/CCD/MPC%20Communique%20No%20165%20of%20November%202026.pdf). Macro context only; the policy rate is not corporate WACC.
4. Central Bank of Nigeria. [Monetary Policy Decisions](https://www.cbn.gov.ng/MonetaryPolicy/decisions.html). Source for published macroeconomic indicators at the evidence cut-off.

## Required interpretation

The model demonstrates a reproducible method for scenario-based economic assessment. It does not demonstrate that the predictive model will prevent a given proportion of failures. Predictive metrics do not translate automatically into avoided failures or financial benefits. The avoided-failure fraction is an independent assumption that requires prospective operator validation.

The results must be described as conditional scenario projections. Do not describe them as measured savings, actual refinery failure rates, an investment-grade forecast, or evidence of Nigerian field effectiveness.

## Calibration needed for an operator-grade business case

Obtain, with appropriate permissions:

- Asset-level failure counts and operating exposure periods.
- Work-order duration and downtime start/stop records.
- Lost production or contribution-margin data, net of double-counted costs.
- Direct maintenance labour, spares, contractor and logistics costs.
- Sensor, integration, hosting, connectivity, training and support quotations.
- Operator-approved nominal WACC or investment hurdle rate.
- A validated intervention-effectiveness estimate from prospective field evaluation.

Until those inputs are available, the scenario model is complete as a computational economic-analysis deliverable, while operator-calibrated economics remain an external-validation limitation.


## Executed results — 8 December 2026

The corrected model run completed successfully in GitHub Actions run 48024557849 (workflow run #4), with artifact ID 16150637670. The deterministic self-test and 20,000-draw execution both passed.

| Metric | P5 | Median | P95 |
|---|---:|---:|---:|
| Five-year NPV | ₦67,541,509 | ₦946,308,621 | ₦3,583,069,726 |
| Undiscounted five-year TCO saving | ₦173,509,869 | ₦1,818,839,037 | ₦6,735,103,801 |

- Positive NPV in 97.46% of simulated draws.
- Positive undiscounted TCO saving in 98.05% of simulated draws.
- Payback within five years in 98.845% of simulated draws.
- Median simple payback among draws that achieved payback: one year.

These are conditional results under the explicitly provisional input distributions. The high positive-NPV proportion must not be interpreted as a 97.46% probability of commercial success. The economic scenario is a completed computational analysis deliverable, not a verified operator business case.

**Output integrity:** workflow artifact SHA-256: `99423dfc70bbfb8212ce6958e40fe9263f06f01561eca1f631cd6db7e2c4f33a`. Individual output checksums are recorded in the artifact's `SHA256SUMS.txt`.


## Nigerian evidence calibration update — 8 December 2026 (model v1.1.0)

This section supersedes the original analyst-only failure/downtime/maintenance assumptions and the 8 December v1.0.0 scenario results above. The original run is retained as a historical baseline; the current model and current Actions artifact are v1.1.0.

### Local evidence used in the pipeline operating-unit scenario

| Model input | Low | Mode | High | Evidence basis |
|---|---:|---:|---:|---|
| Annual baseline unplanned downtime | 360 h | 720 h | 1,440 h | The pipeline paper reports 30 days/year before PdM (=720 h); sensitivity bounds are analyst-selected. |
| Downtime reduction | 30% | 60% | 68.2% | 60% is calculated from 30 to 12 days in the pipeline paper. 68.2% is the separate multi-site study's reported 4,218 to 1,342 hours; it is an aggregate upper anchor, not a per-unit measurement. |
| Annual maintenance spend | ₦1.2bn | ₦1.5bn | ₦2.0bn | ₦1.5bn is the pipeline paper's indicative baseline; outer bounds are analyst-selected. |
| Maintenance-spend reduction | 30% | 36.7% | 47.3% | 36.7% is calculated from ₦1.5bn to ₦950m; 47.3% is the separate multi-site study's reported reduction. Both remain reported study estimates, not NADiP performance. |
| Net contribution at risk per downtime hour | ₦1m | ₦5m | ₦20m | Analyst-selected; none of the supplied sources provides a sufficiently auditable operator contribution margin. |
| Implementation CAPEX, training, platform OPEX | Existing ranges retained | Existing modes retained | Existing ranges retained | Analyst-selected; no project quotations were supplied. |
| Nominal discount rate | 15% | 23% | 30% | Analyst sensitivity only. No official Nigerian PdM hurdle rate was identified. |

The pipeline paper also reports repair/replacement costs falling from ₦600m to ₦300m (50%). This is recorded as contextual evidence but is not separately added to TCO because the maintenance-spend line may already include repair expenditure; adding both would risk double counting. The article contains an internal discrepancy: ₦800m appears in one table and ₦950m in another. The model uses ₦950m only to calculate the reported 36.7% reduction from ₦1.5bn, and the discrepancy is disclosed.

The AI-PdM installation study reports 4,218 to 1,342 downtime hours, US$521.4m to US$274.8m maintenance expenditure, and US$5.64bn recovered production revenue. These are retained as the authors' reported multi-site aggregates. The dollar totals are not converted to NGN or divided across installations because a reliable exposure denominator and cost-accounting basis are not established in the supplied paper.

The Bayesian rate of 0.008749 failures/hour is recorded for the specific HPC-2 high-pressure compressor study. A simple 8,760-hour annualisation is 76.6 events/year, conditional on continuous exposure. This rate is not transferred to the pipeline operating-unit scenario and must not be described as a universal Nigerian asset failure rate. The PTDF repository summary's three-operator framing requires reconciliation with the equipment-specific paper before making a broader population claim.

### Interpretation and source governance

The v1.1.0 model is a representative Nigerian pipeline operating-unit proxy. It is not a single pump/compressor, a kilometre of pipeline, or a national-sector average. The local study-reported reduction rates now anchor the sensitivity distributions, while analyst-selected ranges remain for contribution margin, implementation costs, training, support, inflation and discount rate. No NUPRC/NNPC approved PdM hurdle rate was found; sector-wide field-development CapEx and commercial-viability statements do not establish a corporate WACC.

These inputs are the best available local figures supplied for this analysis, but they are not independently audited operator ledgers. Consequently, v1.1.0 is more locally informed, not operator-validated. Results remain conditional scenario projections and cannot be described as realised NADiP savings, causal effects, investment-grade returns or proof of Nigerian field effectiveness.

The compressor failure-rate source, pipeline paper, multi-site AI-PdM study, Attrotech implementation commentary, NUPRC capital context and NNPC commercial-viability context are catalogued in [the Nigerian PdM evidence register](NIGERIAN_PDM_EVIDENCE_REGISTER_20261208.md). The evidence register preserves the source-specific limitations and reported table discrepancy.


### v1.1.0 executed results — 8 December 2026

GitHub Actions run **48028842627** (workflow run #11) passed the deterministic self-test and all 20,000 draws (seed 42). The artifact was uploaded as **nadip-economic-scenario-analysis**, artifact ID **16153672036**, with SHA-256 `086462c75517779e15778c24ca0b336c1900308d1d9cb94c25fa41cbdaf4e1c6` and 90-day retention.

| Metric | P5 | Median | P95 |
|---|---:|---:|---:|
| Five-year NPV | ₦5,770,147,014 | ₦13,887,562,444 | ₦31,495,186,030 |
| Undiscounted five-year TCO saving | ₦12,413,889,514 | ₦27,611,585,027 | ₦60,447,689,104 |

- Positive NPV: 100.0% of draws.
- Positive TCO saving: 100.0% of draws.
- Payback within five years: 100.0% of draws.
- Median payback among draws achieving payback: 1.0 year.

**Critical interpretation:** the 100% positive-NPV result is structurally induced by the selected lower-bound assumptions, which already assume at least 30% downtime reduction and 30% maintenance-spend reduction. It is not a probability of commercial success, and it must not be reported as a guaranteed return. The high NPV magnitude is also sensitive to the analyst-selected ₦1m–₦20m net contribution-at-risk per downtime hour. The scenario now uses local reported study reductions as anchors, but those studies do not establish that NADiP will achieve the same effects. The output is an evidence-informed scenario, not operator-calibrated economics.

The v1.1.0 result supersedes the v1.0.0 results earlier in this document for the current Nigerian-evidence scenario. The earlier v1.0.0 run is retained as a historical baseline only.

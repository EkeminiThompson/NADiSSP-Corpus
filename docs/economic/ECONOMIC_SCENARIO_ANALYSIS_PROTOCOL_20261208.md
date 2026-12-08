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

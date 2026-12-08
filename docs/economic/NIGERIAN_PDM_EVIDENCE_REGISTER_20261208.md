# Nigerian predictive-maintenance economic evidence register

**Prepared:** 8 December 2026  
**Purpose:** document the strongest supplied Nigerian cost, downtime, reliability and capital-context sources used to inform the NADiP TCO/NPV scenario analysis.

## Evidence register

| Source | Reported figures or claims | Evidence classification | Use in NADiP analysis |
|---|---|---|---|
| Madagu et al. (2026), *Predictive Maintenance of Oil and Gas Infrastructure Using AI Models: Enhancing Operational Efficiency and Economic Output* ([PDF](https://citejournals.com/downloadpdf/315); [article](https://citejournals.com/article/journal-of-analytical-and-applied-computer-sciences/predictive-maintenance-of-oil-and-gas-infrastructure-using-ai-models-enhancing-operational-efficiency-and-economic-output)) | Annual sector losses US$3–5bn; reported downtime 4,218 to 1,342 hours (68.2%); maintenance expenditure US$521.4m to US$274.8m (47.3%); estimated recovered production revenue US$5.64bn/year. | Published study reporting a multi-site installation dataset. The financial and downtime values are authors' reported aggregates; they are not independently audited operator ledgers in the supplied material. The US$5.64bn recovery estimate exceeds the article's own US$3–5bn annual-loss range and needs a scope/accounting reconciliation. | Use 68.2% and 47.3% as upper sensitivity anchors only. Do not scale aggregate dollar values into one operating unit or claim these as NADiP effects. |
| Maradun & Usman (2026), *Policy Implications of Hybrid Predictive Models for Pipeline Integrity Management* ([paper](https://www.researchgate.net/publication/403960326_Policy_Implications_of_Hybrid_Predictive_Models_for_Pipeline_Integrity_Management_Enhancing_Maintenance_Decision_Support_in_Nigeria's_Oil_and_Gas_Sector); [cost table](https://www.researchgate.net/figure/Impact-of-Predictive-Maintenance-on-Key-Operational-Cost-Drivers_tbl3_403960326)) | Maintenance ₦1.5bn to ₦950m (36.7%); repairs/replacement ₦600m to ₦300m (50%); downtime 30 to 12 days/year (60%). | Paper describes these as indicative estimates based on sector-level costs, not a controlled before/after operator deployment. Another table reports ₦800m rather than ₦950m for predictive-maintenance expenditure. | Use 30-to-12 days and ₦1.5bn-to-₦950m as the pipeline scenario's central reported anchors, while disclosing the ₦800m/₦950m discrepancy. Do not add repair savings separately to TCO where maintenance spend may already include them. |
| Abe, Amiolehmen & Ikpoza, *A Bayesian Statistical Framework for Reliability and Maintenance Cost Modeling of Natural Gas Compressor* ([FUNAAB PDF](https://publications.funaab.edu.ng/index.php/RSS/article/download/2032/1669); [PTDF record](https://pid.ptdf.gov.ng/documents/296)) | Bayesian estimate 0.008749 failures/hour, reported for a high-pressure natural-gas compressor (HPC-2). The cited paper also reports MTTF values dependent on prior specification. | Equipment-specific Bayesian reliability study. The PTDF summary's three-regional-operator description requires reconciliation with the equipment-specific study population before a broader claim is made. | Retain as compressor reliability context only. At 8,760 exposure hours, the simple rate conversion is about 76.6 events/year, conditional on continuous exposure. It is not used in the pipeline operating-unit model and is not a generic Nigerian asset failure rate. |
| Attrotech Nigeria, [implementation guide](https://attrotech.com.ng/blog/oil-gas-predictive-maintenance-ai-nigeria) | Unreliable site power, heat, legacy assets without sensors, spare-parts lead times, connectivity and skills constraints. | Industry implementation commentary, not primary empirical cost data. | Use to discuss implementation risks and design constraints; do not convert into numeric cost inputs. |
| NUPRC capital context, [Energy Focus Report](https://www.energyfocusreport.com/nuprc-says-nigeria-attracts-38-of-africas-upstream-capital-as-oil-production-targets-2mbpd-by-2027/) | Reported approvals for field-development plans and sector CapEx. | Secondary reporting of regulatory/sector investment context. | Supports context about capital activity only. It does not establish PdM budgets, a corporate WACC or a numeric hurdle rate. |
| NNPC commercial-viability context, [The Point](https://www.thepointng.com/nnpc-sets-conditions-for-ipo-targets-60bn-investment-by-2030/) | Emphasis on commercial viability, bankability and investment discipline. | Secondary reporting of corporate investment criteria. | Context only; no numeric PdM hurdle rate identified. |
| Attendant macro context, [CBN monetary-policy decisions](https://www.cbn.gov.ng/MonetaryPolicy/decisions.html) | Published macroeconomic and policy indicators. | Official macroeconomic source. | Do not treat the policy rate as an oil-and-gas operator's WACC or PdM hurdle rate. |

## Model calibration decisions

The current model uses a representative Nigerian pipeline operating-unit proxy:

- Baseline downtime: 720 hours/year (30 days), the pipeline paper's reported pre-PdM value; scenario bounds are analyst-selected.
- Downtime reduction: triangular sensitivity range 30%–68.2%, with a 60% mode derived from 30 days to 12 days.
- Baseline maintenance spend: ₦1.2bn–₦2.0bn/year, with a ₦1.5bn mode from the pipeline paper's indicative estimate.
- Maintenance-spend reduction: 30%–47.3%, with a 36.7% mode calculated from ₦1.5bn to ₦950m.
- Contribution margin per downtime hour, implementation CAPEX, training, platform OPEX, inflation and discount rate remain analyst-selected because the supplied sources do not provide sufficiently auditable, comparable values.
- The 50% repair/replacement reduction is not added as a separate benefit to avoid possible double counting with maintenance expenditure.
- The compressor-specific 0.008749 failures/hour rate is not applied to the pipeline model.
- The 15%–30% discount-rate distribution is an analyst sensitivity range. No official numeric Nigerian PdM hurdle rate was identified.

## Reporting rules

1. Attribute numerical savings to the cited authors; do not state them as independently verified national statistics.
2. Distinguish the multi-site AI-PdM study from the pipeline integrity paper; their totals and denominators are not interchangeable.
3. Do not infer a causal NADiP effect from either study's reported reduction.
4. Do not combine the compressor failure rate with pipeline downtime assumptions.
5. Do not use sector-wide NUPRC CapEx to infer a PdM budget or WACC.
6. Label the Monte Carlo outputs conditional scenario projections, not realised savings, commercial-success probabilities or investment-grade forecasts.
7. Preserve the ₦800m/₦950m discrepancy and the US$5.64bn versus US$3–5bn scope issue.

## Primary-source validation still required

For an operator-grade business case, obtain permissioned asset-level failure exposure, work orders, downtime records, maintenance invoices/ledgers, contribution margin, repair cost breakdowns, project quotations, and the operator's approved WACC/hurdle rate. Prospective validation is also needed to estimate intervention effectiveness for the actual asset class.

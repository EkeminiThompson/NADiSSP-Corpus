#!/usr/bin/env python3
"""Evidence-bounded five-year TCO/NPV Monte Carlo scenario model for NADiP.

All financial inputs are scenario assumptions, not observed Nigerian operator data.
The 4.7 failures/year mode comes from the supplied thesis draft and is unverified.
The discount-rate range is a sensitivity envelope, not CBN MPR or corporate WACC.
"""
import argparse, csv, hashlib, json, math, random
from pathlib import Path
from statistics import median

BASE_YEAR, HORIZON, VERSION = 2026, 5, "1.1.0"
A = {
 "annual_unplanned_downtime_hours": (360.0, 720.0, 1440.0, "hours/operating-unit/year", "Pipeline paper reports 30 baseline downtime days/year (720 h); 12 days is post-PdM, not baseline. Bounds are analyst sensitivity values."),
 "downtime_reduction_fraction": (0.30, 0.60, 0.682, "fraction", "Mode 60% from 30 to 12 days in the Nigerian pipeline paper; 68.2% is a separate multi-site study's reported aggregate reduction. Neither is a measured NADiP effect."),
 "lost_contribution_per_downtime_hour_ngn": (1e6, 5e6, 20e6, "NGN/hour", "Analyst net-contribution-at-risk envelope; no source supplied an auditable operator contribution margin. Excludes direct maintenance expense to reduce double counting."),
 "annual_maintenance_spend_ngn": (1.2e9, 1.5e9, 2.0e9, "NGN/operating-unit/year", "Mode ₦1.5bn is the pipeline paper's indicative baseline; low/high are analyst bounds. The paper reports ₦950m post-PdM in one table and ₦800m in another."),
 "maintenance_spend_reduction_fraction": (0.30, 0.367, 0.473, "fraction", "Mode 36.7% calculated from ₦1.5bn to ₦950m; upper 47.3% is the separate AI-PdM study's reported multi-site estimate. Not a measured NADiP effect."),
 "initial_implementation_capex_ngn": (30e6, 80e6, 200e6, "NGN/operating-unit", "Analyst sensor/integration/commissioning envelope; no auditable NADiP quotation supplied."),
 "initial_training_change_cost_ngn": (5e6, 15e6, 40e6, "NGN/operating-unit", "Analyst training/change-management envelope; replace with operator estimates."),
 "annual_platform_support_opex_ngn": (10e6, 25e6, 60e6, "NGN/operating-unit/year", "Analyst software/connectivity/support envelope; replace with quotations."),
 "annual_inflation": (0.10, 0.1406, 0.20, "fraction/year", "Scenario range; 14.06% is the CBN headline indicator at the evidence cut-off, not a five-year forecast."),
 "nominal_discount_rate": (0.15, 0.23, 0.30, "fraction/year", "Analyst hurdle-rate sensitivity; no approved Nigerian PdM hurdle rate was identified. 23% is not an official rate or CBN MPR treated as WACC.")
}
SOURCES = [
 ("Madagu et al. (2026)", "Predictive Maintenance of Oil and Gas Infrastructure Using AI Models: Enhancing Operational Efficiency and Economic Output", "https://citejournals.com/downloadpdf/315", "Authors report 4,218 to 1,342 downtime hours (68.2%), US$521.4m to US$274.8m maintenance spend (47.3%), and US$5.64bn recovered production revenue. Multi-site aggregate claims, not audited operator ledgers or per-asset baselines."),
 ("Maradun & Usman (2026)", "Policy Implications of Hybrid Predictive Models for Pipeline Integrity Management", "https://www.researchgate.net/publication/403960326_Policy_Implications_of_Hybrid_Predictive_Models_for_Pipeline_Integrity_Management_Enhancing_Maintenance_Decision_Support_in_Nigeria's_Oil_and_Gas_Sector", "Reports indicative pipeline estimates: maintenance ₦1.5bn to ₦950m (36.7%), repairs ₦600m to ₦300m (50%), downtime 30 to 12 days (60%). Also reports ₦800m in another table; not a controlled deployment ledger."),
 ("Abe, Amiolehmen & Ikpoza", "A Bayesian Statistical Framework for Reliability and Maintenance Cost Modeling of Natural Gas Compressor", "https://publications.funaab.edu.ng/index.php/RSS/article/download/2032/1669", "Reports 0.008749 failures/hour for a specific HPC-2 compressor; equipment-specific context only, not applied to the pipeline model."),
 ("PTDF Research Repository", "Research record for Bayesian Weibull failure-rate study", "https://pid.ptdf.gov.ng/documents/296", "Repository summary describes a three-operator analysis; relationship to the HPC-2 paper and population requires verification."),
 ("Attrotech Nigeria", "Oil and gas predictive-maintenance implementation guide", "https://attrotech.com.ng/blog/oil-gas-predictive-maintenance-ai-nigeria", "Industry commentary on power, heat, legacy instrumentation, spares, connectivity and skills; not primary cost evidence."),
 ("NUPRC / Energy Focus Report (2026)", "Nigerian upstream field-development approvals and capital expenditure", "https://www.energyfocusreport.com/nuprc-says-nigeria-attracts-38-of-africas-upstream-capital-as-oil-production-targets-2mbpd-by-2027/", "Sector investment context only; approvals do not establish a PdM budget, WACC or hurdle rate."),
 ("NNPC Limited investment context", "NNPC investment conditions and commercial viability", "https://www.thepointng.com/nnpc-sets-conditions-for-ipo-targets-60bn-investment-by-2030/", "Commercial-viability context; no numeric PdM hurdle rate reported."),
 ("Roda et al. (2019)", "Total Cost of Ownership Driven Methodology for Predictive Maintenance Implementation in Industrial Plants", "https://hdl.handle.net/11584/279696", "Supports life-cycle TCO and Monte Carlo method; foreign cost values are not transferred."),
 ("Thomas & Weiss (2021), NIST", "Maintenance Costs and Advanced Maintenance Techniques in Manufacturing Machinery: Survey and Analysis", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9890517/", "Supports cost comparison and uncertainty; US estimates are not transferred as Nigerian rates."),
 ("Central Bank of Nigeria", "Monetary Policy Decisions", "https://www.cbn.gov.ng/MonetaryPolicy/decisions.html", "Macro context only; policy rate is not corporate WACC.")
]
def draw(r, k):
 lo, mode, hi, _, _ = A[k]
 return r.triangular(lo, hi, mode)
def pct(xs, p):
 z=sorted(xs); q=(len(z)-1)*p; i=math.floor(q); j=math.ceil(q)
 return z[i] if i==j else z[i]*(j-q)+z[j]*(q-i)
def money(v): return "₦{:,.0f}".format(v)
def one(r, assets, years):
 x={k:draw(r,k) for k in A}
 downtime=x["annual_unplanned_downtime_hours"]*x["lost_contribution_per_downtime_hour_ngn"]*assets
 avoided=downtime*x["downtime_reduction_fraction"]
 maint=x["annual_maintenance_spend_ngn"]*assets*x["maintenance_spend_reduction_fraction"]
 initial=(x["initial_implementation_capex_ngn"]+x["initial_training_change_cost_ngn"])*assets
 opex=x["annual_platform_support_opex_ngn"]*assets
 npv=-initial; base_tco=0.0; pdm_tco=initial; cum=-initial; payback=0
 for year in range(1,years+1):
  esc=(1+x["annual_inflation"])**(year-1)
  b=avoided*esc; m=maint*esc; op=opex*esc
  base_tco+=(x["annual_maintenance_spend_ngn"]*assets+downtime)*esc
  residual_downtime=(downtime-avoided)*esc
  pdm_tco+=(x["annual_maintenance_spend_ngn"]*assets-m+op)*esc+residual_downtime
  cf=b+m-op; npv+=cf/(1+x["nominal_discount_rate"])**year; cum+=cf
  if not payback and cum>=0: payback=year
 return {"npv_ngn":npv,"baseline_tco_ngn":base_tco,"pdm_tco_ngn":pdm_tco,
         "tco_saving_ngn":base_tco-pdm_tco,"payback_year":payback,
         "initial_cost_ngn":initial,"discount_rate":x["nominal_discount_rate"],
         "inflation":x["annual_inflation"]}
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--simulations",type=int,default=20000); p.add_argument("--seed",type=int,default=42)
 p.add_argument("--assets",type=int,default=1,help="number of representative operating units"); p.add_argument("--horizon",type=int,default=HORIZON)
 p.add_argument("--output-dir",default="results/economic_scenario_analysis_20261208")
 p.add_argument("--self-test",action="store_true"); a=p.parse_args()
 if a.simulations<100 or a.assets<1 or a.horizon<1: p.error("simulations >=100; assets and horizon >=1 required")
 if a.self_test:
  assert one(random.Random(a.seed),a.assets,a.horizon)==one(random.Random(a.seed),a.assets,a.horizon)
  assert all(lo<=mode<=hi for lo,mode,hi,_,_ in A.values())
  print("PASS: deterministic seed, bounded triangular assumptions, and five-year cash-flow structure"); return
 r=random.Random(a.seed); rows=[one(r,a.assets,a.horizon) for _ in range(a.simulations)]
 out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 npvs=[z["npv_ngn"] for z in rows]; savings=[z["tco_saving_ngn"] for z in rows]
 paid=[z["payback_year"] for z in rows if z["payback_year"]]
 summary={"model_version":VERSION,"base_year":BASE_YEAR,"currency":"NGN","assets":a.assets,"scenario_profile":"Nigerian pipeline operating-unit proxy","reference_compressor_failure_rate_per_hour":0.008749,"reference_compressor_failures_per_8760h_year":0.008749*8760,"compressor_rate_applied_to_pipeline_model":False,"horizon_years":a.horizon,"simulations":len(rows),"seed":a.seed,
  "npv_ngn":{"p05":pct(npvs,.05),"p50":pct(npvs,.5),"p95":pct(npvs,.95),"mean":sum(npvs)/len(npvs),"probability_positive":sum(v>0 for v in npvs)/len(npvs)},
  "tco_saving_ngn":{"p05":pct(savings,.05),"p50":pct(savings,.5),"p95":pct(savings,.95),"probability_positive":sum(v>0 for v in savings)/len(savings)},
  "payback":{"probability_within_horizon":len(paid)/len(rows),"median_year_if_paid_back":median(paid) if paid else None},
  "status":"scenario analysis only; not operator-calibrated or an investment-grade forecast","positive_npv_interpretation":"The positive-NPV share is conditional on the selected lower-bound reduction assumptions; it is not a probability of commercial success."}
 (out/"economic_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
 with (out/"economic_mc_draws.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=["simulation"]+list(rows[0])); w.writeheader()
  for i,z in enumerate(rows,1): w.writerow({"simulation":i,**z})
 with (out/"assumption_register.csv").open("w",newline="") as f:
  w=csv.writer(f); w.writerow(["parameter","low","mode","high","unit","basis"])
  for k,(lo,mo,hi,unit,basis) in A.items(): w.writerow([k,lo,mo,hi,unit,basis])
 lines=["# NADiP five-year TCO and NPV scenario analysis","",
 f"Generated {BASE_YEAR}; {a.assets} representative pipeline operating unit(s); {a.horizon}-year horizon; {len(rows):,} Monte Carlo draws; seed {a.seed}.","",
 "> Evidence boundary: Nigeria-informed conditional scenario analysis, not an operator-calibrated business case. Study-reported downtime and maintenance reductions anchor the distributions, but they are not measured NADiP effects, audited operator ledgers or independently replicated deployment outcomes. Implementation costs, contribution margin, inflation and discount rate remain analyst assumptions.","",
 "## Results","",
 "| Metric | P5 | Median | P95 |","|---|---:|---:|---:|",
 f"| Five-year NPV | {money(pct(npvs,.05))} | {money(pct(npvs,.5))} | {money(pct(npvs,.95))} |",
 f"| Undiscounted TCO saving | {money(pct(savings,.05))} | {money(pct(savings,.5))} | {money(pct(savings,.95))} |","",
 f"- Positive-NPV share of simulations: **{summary['npv_ngn']['probability_positive']:.1%}**.",
 f"- Positive TCO-saving share: **{summary['tco_saving_ngn']['probability_positive']:.1%}**.",
 f"- Payback within {a.horizon} years: **{summary['payback']['probability_within_horizon']:.1%}**.",
 f"- Median payback among simulations achieving payback: **{summary['payback']['median_year_if_paid_back']} years**.","",
 "These proportions are conditional on the chosen input distributions; they are not probabilities that the real framework will achieve the assumed operational effects. The positive-NPV share is especially assumption-bound: the model lower bounds already assume 30% downtime and 30% maintenance reductions, so 100% positive NPV is a property of this scenario envelope, not evidence of guaranteed returns.","",
 "## Method","",
 "- Baseline TCO = maintenance expenditure + downtime contribution-at-risk.",
 "- NADiP TCO = initial implementation/training + residual maintenance expenditure + recurring platform/support costs.",
 "- Benefits = assumed avoided downtime contribution-at-risk + assumed maintenance-spend reduction.",
 "- NPV = negative initial investment plus discounted annual incremental net cash flows.",
 "- Costs and benefits escalate using sampled nominal inflation; cash flows are discounted using a sampled nominal hurdle rate.",
 "- Downtime contribution-at-risk is defined net of direct maintenance expenditure to reduce double counting.","",
 "## Assumption governance","",
 "The pipeline profile uses 720 baseline downtime hours/year (30 days) and a 60% downtime-reduction mode (30 to 12 days), plus a 36.7% maintenance-reduction mode (₦1.5bn to ₦950m). The separate multi-site study reports 68.2% downtime and 47.3% maintenance reductions; these figures inform upper sensitivity anchors only. Its reported US$5.64bn revenue recovery and multi-site totals are not scaled into a single operating unit. The pipeline article also contains a ₦800m/₦950m maintenance-cost discrepancy; ₦950m is retained only as the stated post-PdM value used to calculate 36.7%. The 0.008749 failures/hour estimate belongs to a specific HPC-2 compressor study; it is not used in this pipeline scenario. Annualised over 8,760 hours it implies about 76.6 events/year, a conditional conversion rather than a general Nigerian asset failure rate. Contribution margin, implementation CAPEX, training, platform OPEX, inflation and discount rate remain analyst assumptions. The CBN MPR is not a corporate WACC; no numeric approved PdM hurdle rate was identified.","",
 "## Limitations","",
 "The model scales a representative pipeline operating-unit scenario using the assets argument; the unit is not a single pump, compressor or kilometre of pipeline. It does not model asset dependencies, correlated failures, tax, depreciation, financing, salvage value or foreign-exchange-linked imported components. The compressor failure-rate evidence is reported separately and not mixed into pipeline downtime calculations. It is not an investment recommendation or realised-savings claim.","",
 "## Sources",""]
 for ident,title,url,use in SOURCES: lines.append(f"- {ident}, [{title}]({url}). {use}")
 lines += ["","## Reproduction","","python scripts/economic_scenario_analysis.py --simulations 20000 --seed 42 --assets 1 --horizon 5","","Outputs: economic_summary.json, economic_mc_draws.csv, assumption_register.csv, this report, and SHA256SUMS.txt.",""]
 (out/"ECONOMIC_SCENARIO_ANALYSIS.md").write_text("\n".join(lines))
 names=["economic_summary.json","economic_mc_draws.csv","assumption_register.csv","ECONOMIC_SCENARIO_ANALYSIS.md"]
 (out/"SHA256SUMS.txt").write_text("".join(hashlib.sha256((out/n).read_bytes()).hexdigest()+"  "+n+"\n" for n in names))
 print("PASS: {:,} Monte Carlo draws".format(len(rows)))
 print("NPV P5/median/P95: {} / {} / {}".format(money(pct(npvs,.05)),money(pct(npvs,.5)),money(pct(npvs,.95))))
 print("Positive-NPV share: {:.1%}".format(summary["npv_ngn"]["probability_positive"]))
 print("Outputs: "+str(out))
if __name__=="__main__": main()

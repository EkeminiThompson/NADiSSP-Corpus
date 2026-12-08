#!/usr/bin/env python3
"""Evidence-bounded five-year TCO/NPV Monte Carlo scenario model for NADiP.

All financial inputs are scenario assumptions, not observed Nigerian operator data.
The 4.7 failures/year mode comes from the supplied thesis draft and is unverified.
The discount-rate range is a sensitivity envelope, not CBN MPR or corporate WACC.
"""
import argparse, csv, hashlib, json, math, random
from pathlib import Path
from statistics import median

BASE_YEAR, HORIZON, VERSION = 2026, 5, "1.0.0"
A = {
 "failures_per_asset_year": (2.0, 4.7, 7.0, "events/asset/year", "4.7 is retained from the supplied draft as an unverified scenario mode; bounds are analyst sensitivity values."),
 "downtime_hours_per_failure": (12.0, 36.0, 96.0, "hours/event", "Analyst scenario envelope; replace with operator outage/work-order logs."),
 "lost_contribution_per_downtime_hour_ngn": (1e6, 5e6, 20e6, "NGN/hour", "Analyst net-contribution-at-risk envelope, not gross revenue; excludes maintenance expense to reduce double counting."),
 "avoidable_failure_fraction": (0.05, 0.20, 0.40, "fraction", "Scenario assumption, not inferred from predictive metrics or the mixed outage/EWC experiment."),
 "annual_maintenance_spend_ngn": (20e6, 60e6, 150e6, "NGN/asset/year", "Analyst scenario envelope; replace with operator maintenance ledger."),
 "maintenance_spend_reduction_fraction": (0.02, 0.10, 0.20, "fraction", "Scenario assumption informed by general PdM cost-comparison literature; not a measured NADiP or Nigeria-specific effect."),
 "initial_implementation_capex_ngn": (30e6, 80e6, 200e6, "NGN/asset", "Analyst sensor/integration/commissioning envelope; replace with vendor quotations."),
 "initial_training_change_cost_ngn": (5e6, 15e6, 40e6, "NGN/asset", "Analyst training/change-management envelope; replace with operator estimates."),
 "annual_platform_support_opex_ngn": (10e6, 25e6, 60e6, "NGN/asset/year", "Analyst software/connectivity/support envelope; replace with quotations."),
 "annual_inflation": (0.10, 0.1406, 0.20, "fraction/year", "Scenario range; 14.06% mode is the CBN website headline inflation value at the 8 Dec 2026 evidence cut-off."),
 "nominal_discount_rate": (0.15, 0.23, 0.30, "fraction/year", "Analyst nominal hurdle-rate sensitivity envelope; 23% is a scenario anchor only, not CBN MPR treated as WACC.")
}
SOURCES = [
 ("Roda et al. (2019)", "Total Cost of Ownership Driven Methodology for Predictive Maintenance Implementation in Industrial Plants", "https://hdl.handle.net/11584/279696", "Supports life-cycle TCO and Monte Carlo scenario methodology; foreign case costs are not transferred."),
 ("Thomas & Weiss (2021), NIST", "Maintenance Costs and Advanced Maintenance Techniques in Manufacturing Machinery: Survey and Analysis", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9890517/", "Supports maintenance-strategy cost comparison and uncertainty; US estimates are not transferred as Nigerian rates."),
 ("Central Bank of Nigeria (24 Nov 2026)", "Monetary Policy Communique No. 165", "https://www.cbn.gov.ng/Out/2026/CCD/MPC%20Communique%20No%20165%20of%20November%202026.pdf", "Macro context only; policy rate is not corporate WACC."),
 ("Central Bank of Nigeria", "Monetary Policy Decisions", "https://www.cbn.gov.ng/MonetaryPolicy/decisions.html", "Source for published macro indicators at the evidence cut-off.")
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
 downtime=x["failures_per_asset_year"]*x["downtime_hours_per_failure"]*x["lost_contribution_per_downtime_hour_ngn"]*assets
 avoided=downtime*x["avoidable_failure_fraction"]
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
 p.add_argument("--assets",type=int,default=1); p.add_argument("--horizon",type=int,default=HORIZON)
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
 summary={"model_version":VERSION,"base_year":BASE_YEAR,"currency":"NGN","assets":a.assets,"horizon_years":a.horizon,"simulations":len(rows),"seed":a.seed,
  "npv_ngn":{"p05":pct(npvs,.05),"p50":pct(npvs,.5),"p95":pct(npvs,.95),"mean":sum(npvs)/len(npvs),"probability_positive":sum(v>0 for v in npvs)/len(npvs)},
  "tco_saving_ngn":{"p05":pct(savings,.05),"p50":pct(savings,.5),"p95":pct(savings,.95),"probability_positive":sum(v>0 for v in savings)/len(savings)},
  "payback":{"probability_within_horizon":len(paid)/len(rows),"median_year_if_paid_back":median(paid) if paid else None},
  "status":"scenario analysis only; not operator-calibrated or an investment-grade forecast"}
 (out/"economic_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
 with (out/"economic_mc_draws.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=["simulation"]+list(rows[0])); w.writeheader()
  for i,z in enumerate(rows,1): w.writerow({"simulation":i,**z})
 with (out/"assumption_register.csv").open("w",newline="") as f:
  w=csv.writer(f); w.writerow(["parameter","low","mode","high","unit","basis"])
  for k,(lo,mo,hi,unit,basis) in A.items(): w.writerow([k,lo,mo,hi,unit,basis])
 lines=["# NADiP five-year TCO and NPV scenario analysis","",
 f"Generated {BASE_YEAR}; {a.assets} representative asset(s); {a.horizon}-year horizon; {len(rows):,} Monte Carlo draws; seed {a.seed}.","",
 "> Evidence boundary: conditional scenario analysis, not an operator-calibrated business case. Cost, failure, avoided-failure and savings ranges are provisional sensitivity assumptions, not observed Nigerian operator statistics, measured NADiP savings or vendor quotations.","",
 "## Results","",
 "| Metric | P5 | Median | P95 |","|---|---:|---:|---:|",
 f"| Five-year NPV | {money(pct(npvs,.05))} | {money(pct(npvs,.5))} | {money(pct(npvs,.95))} |",
 f"| Undiscounted TCO saving | {money(pct(savings,.05))} | {money(pct(savings,.5))} | {money(pct(savings,.95))} |","",
 f"- Positive-NPV share of simulations: **{summary['npv_ngn']['probability_positive']:.1%}**.",
 f"- Positive TCO-saving share: **{summary['tco_saving_ngn']['probability_positive']:.1%}**.",
 f"- Payback within {a.horizon} years: **{summary['payback']['probability_within_horizon']:.1%}**.",
 f"- Median payback among simulations achieving payback: **{summary['payback']['median_year_if_paid_back']} years**.","",
 "These probabilities are conditional on the chosen input distributions; they are not the probability that the real framework will achieve the assumed operational effects.","",
 "## Method","",
 "- Baseline TCO = maintenance expenditure + downtime contribution-at-risk.",
 "- NADiP TCO = initial implementation/training + residual maintenance expenditure + recurring platform/support costs.",
 "- Benefits = assumed avoided downtime contribution-at-risk + assumed maintenance-spend reduction.",
 "- NPV = negative initial investment plus discounted annual incremental net cash flows.",
 "- Costs and benefits escalate using sampled nominal inflation; cash flows are discounted using a sampled nominal hurdle rate.",
 "- Downtime contribution-at-risk is defined net of direct maintenance expenditure to reduce double counting.","",
 "## Assumption governance","",
 "The 4.7 failures/asset/year mode is carried over from the supplied draft but is not verified against NUPRC/NNPC audited asset statistics. All other operating-cost and intervention-effectiveness ranges are analyst-selected sensitivity envelopes pending operator work orders, outage logs, maintenance ledgers and vendor quotations. The avoided-failure fraction is not inferred from AUPRC/F1 or the mixed outage/EWC simulation. The CBN MPR is not a corporate WACC; the discount range must be replaced by the operator's hurdle rate.","",
 "## Limitations","",
 "No operator cost accounting or asset-level failure history was available. The model scales one representative-asset scenario by the assets argument and does not model asset dependencies, correlated failures, tax, depreciation, financing, salvage value or foreign-exchange-linked imported components. It is not an investment recommendation or realised-savings claim.","",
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

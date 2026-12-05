# Economic Analysis and Sensitivity Tables (Objective 4)

**Code**: `src/evaluation/economic.py`, `scripts/run_economics.py`, config `economics` section of `configs/nadip.yaml`.

## Model

Monte-Carlo TCO / NPV using the exact Table 4.9a distributions:

- Lognormal downtime cost per major incident (mean 8.4 MUSD, SD 1.6 MUSD).
- Poisson incidents (λ_reactive = 4.7).
- Uniform spare premium [0.25, 0.45], normal labour rate.
- Fixed labour and spares baselines (reactive vs NADIP).
- 5-year horizon, 5 % discount rate, 10 000 runs.

**Incident reduction mapping** (explicit assumption):

```
reduction = clip(efficacy × AUPRC, 0, 0.95)
λ_NADIP = λ_reactive × (1 - reduction)
```

Default `intervention_efficacy = 0.70`. With AUPRC = 0.85 this yields ≈ 59.5 % reduction (λ ≈ 1.9).  
The mapping is **not** an empirical estimate; it is a modelling choice that links measured AUPRC to the economic scenario.

**Deployment costs**:

- `deployment_capex_musd` and `deployment_opex_musd_per_year` default to **0.0**.
- Consequently the reported NPV is **gross** of any deployment expenditure unless the user overrides the config.
- Unit test confirms that a non-zero capex reduces NPV by exactly that amount.

## Sensitivity

- Fixed-reduction scenarios (20 %, 40 %, 60 %) via `sensitivity()`.
- When multi-seed target-test AUPRC confidence intervals are available, the economics script also evaluates NPV at the CI bounds.

## Closed-form verification

Tests confirm that the Monte-Carlo mean NPV matches the annuity formula derived from Table 4.9a parameters (within sampling error) and that reactive annual TCO ≈ 4.7×8.4 + 42.1 + 26.8 ≈ 108 MUSD.  
**Table 4.9b totals ($456 M TCO / $892 M NPV) are not reproduced by the 4.9a parameters**; the code reports the model that is actually implemented.

## Assumptions not calibrated to Nigerian operator data

| Assumption | Status | Notes |
|---|---|---|
| Downtime cost distribution | Literature / dissertation Table 4.9a | Not fitted to NNPC/NUPRC or operator records (Limitation 6) |
| Incident rate λ = 4.7 | Table 4.9a | Poisson, not empirical count data |
| Intervention efficacy 0.70 | Modelling choice | Share of detected risk converted into avoided major incidents |
| Labour / spares baselines | Table 4.9a | Not validated against Nigerian cost data |
| Deployment capex / opex | Explicitly 0 | Must be set by the user before any net-NPV claim |
| Discount rate 5 % | Table 4.9a | Standard but not Nigeria-specific |

## Reproducible command

```bash
# After scripts/evaluate.py has written evaluation.json with target AUPRC
python scripts/run_economics.py --config configs/nadip.yaml

# Or with an explicit AUPRC (exploratory)
python scripts/run_economics.py --auprc 0.62 --config configs/mac_cpu_experiment.yaml \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed
```

All results remain scenario analysis. No operator savings are claimed.

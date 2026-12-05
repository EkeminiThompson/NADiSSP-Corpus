# Economic Analysis and Sensitivity Tables (Objective 4)

**Code**: `src/evaluation/economic.py`, `scripts/run_economics.py`, config `economics` section of `configs/nadip.yaml`.

**Status (2026-12-05)**: Recalculated against the completed Objective 3 held-out target-test AUPRC.  
Previous figures that used validation AUPRC ≈ 0.624 are **superseded**.

## Held-out performance used as input

From the three-seed (42, 43, 44) Mac CPU evaluation (Objective 3, source-validation threshold):

| Metric (target domain, test) | Full NADIP | Source-only Transformer |
|---|---|---|
| AUPRC | 0.4636 ± 0.0776 | 0.4300 ± 0.0485 |
| F1 | 0.4827 ± 0.0308 | 0.4063 ± 0.0370 |
| RUL RMSE | 38.53 ± 5.73 | 43.57 ± 5.92 |

Overall (source+target) Full NADIP: AUPRC 0.5533 ± 0.0814, F1 0.5482 ± 0.0337, RUL RMSE 33.45 ± 3.32.

These are **held-out test** numbers. Thresholds were chosen on validation only.

## Model

Monte-Carlo TCO / NPV using the exact Table 4.9a distributions (10 000 runs, 5-year horizon, 5 % discount):

```
reduction = clip(efficacy × AUPRC, 0, 0.95)
λ_NADIP = λ_reactive × (1 - reduction)
```

Default `intervention_efficacy = 0.70` (modelling assumption, not an empirical estimate).

With the measured held-out target AUPRC = 0.4636:

- reduction ≈ 32.5 %
- λ_NADIP ≈ 3.175 (vs λ_reactive = 4.7)
- Reactive annual TCO ≈ $108.4 M
- NADIP annual TCO ≈ $75.3 M (≈ 30.6 % lower)
- 5-year NPV ≈ $143.6 M ± $48.6 M (gross of deployment cost)
- P(NPV > 0) ≈ 0.999

Approximate 95 % interval on AUPRC (rough, n=3) ≈ [0.38, 0.55] maps to NPV ≈ $133–154 M.

**Deployment costs**: `deployment_capex_musd` and `deployment_opex_musd_per_year` default to **0.0**.  
NPV above is therefore **gross**. Any real deployment cost must be subtracted by the user.

## Sensitivity (fixed reductions, independent of AUPRC)

| Incident reduction | 5-year NPV mean (MUSD) |
|---|---|
| 20 % | ≈ 122 |
| 40 % | ≈ 156 |
| 60 % | ≈ 190 |

## Table 4.9b discrepancy

Closed-form and Monte-Carlo both confirm that Table 4.9a parameters produce a reactive TCO of ≈ $108 M and an intervention NPV of ≈ $140–190 M (depending on reduction).  
They do **not** reproduce the $456 M TCO / $892 M NPV figures quoted in Table 4.9b.  
The code reports the model that is implemented. The dissertation text requires correction or additional undisclosed inputs.

## Assumptions not calibrated to Nigerian operator data

| Assumption | Status |
|---|---|
| Downtime cost, λ, labour, spares | Table 4.9a / literature only (Limitation 6) |
| Intervention efficacy 0.70 | Modelling choice |
| Deployment capex / opex | Explicitly 0 |
| Discount rate 5 % | Table 4.9a |

## Reproducible command

```bash
# After evaluation.json exists with target-test AUPRC
python scripts/run_economics.py --config configs/mac_cpu_experiment.yaml \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed

# Or override with the measured mean
python scripts/run_economics.py --auprc 0.4636
```

All results remain scenario analysis. No Nigerian operator savings are claimed.

# Objective completion matrix (evidence-based, 5 December 2026)

Status values: **Complete** (evidence archived), **Reduced only** (done below dissertation scale), **Partial**,
**Not done**, **Blocked** (needs something outside the repository). Numbers: [EVIDENCE_20261205.md](EVIDENCE_20261205.md).

## Objective 1: quantify domain shifts

| Item | Status | Evidence / gap |
|---|---|---|
| Per-dataset, per-channel, per-stressor shift | Complete | `experiments/20261205_objective1_diagnostics_v1` |
| Single-stressor counterfactuals, 10 seeds | Complete | `input_space/` |
| Mixed-stressor co-occurrence | Complete | `corpus_summaries.json` |
| Label prevalence and missingness | Complete where recorded | CMAPSS loader records no raw missingness |
| Source-only vs adapted representation shift | Reduced only | `representation/` |
| Domain-classifier diagnostics | Reduced only | group-disjoint probe and model discriminator |
| AI4I / ESPset temporal diagnostics | Not applicable | no time axis |
| 3W scaling issue | Open | near-constant normalised windows; see evidence record section 5 |

## Objective 2: design the framework

| Item | Status | Evidence / gap |
|---|---|---|
| Implementation, resumable and provenance-checked | Complete (CPU) | tests; GPU path untested |
| Source-only and conventional baselines, 10 seeds | Reduced only | LSTM is trained for only 2 epochs |
| Full-vs-source-only AUPRC gain, by dataset | **Not shown on CMAPSS** | CMAPSS +0.027 [-0.025, +0.079]; 3W +0.122 [+0.049, +0.196] with an open 3W scaling issue |
| Component ablations (GRL, SimCLR, Weibull, XGBoost, pretraining, 3W), 10 seeds | Reduced only | `experiments/20261205_reduced_cpu_ablation_v1` |
| Claimed benefit of domain adaptation (GRL/SimCLR) | **Not supported** | no demonstrated gain at reduced scale |

## Objective 3: evaluate performance

| Item | Status | Evidence / gap |
|---|---|---|
| AUPRC, F1, RUL RMSE with seed and test-group uncertainty | Reduced only | aggregate and group-bootstrap JSON |
| **Dissertation-scale evaluation (12 layers, 50/100/50/20)** | **Not done: needs GPU** | `FULL_SCALE_RUNBOOK.md`; CPU estimate in `experiments/20261205_full_scale_cost_estimate` |
| AI4I static benchmark, 10 seeds | Complete | mirror-sourced data |
| ESPset spectral experiment | Not rerun | prior `results_pump_only/` only |
| Explainability (TreeSHAP) | Not rerun | no new evidence this session |
| Host computational performance | Partial | earlier Mac measurements (reduced model) |
| Economics | Scenario only | no operator cost data; Tables 4.9a/4.9b conflict unresolved |

## Objective 4: robustness and generalisability

| Item | Status | Evidence / gap |
|---|---|---|
| Packet loss and outage simulation | Reduced only, 3 seeds | `objective4/` (earlier run, not repeated) |
| Packet-loss method naming | Note | `window_backfill_ffill` backfills leading positions from the first observed sample in the completed window. It is not a persistent prior-window cache and is distinct from the serving API's cached-prediction fallback. Report it separately from forward-fill and zero-fill |
| ONNX parity (neural part only) | Partial | no XGBoost export, no INT8 on target |
| Edge-device latency | **Blocked: hardware** | Jetson / Raspberry Pi or intended device |
| Within-dataset unseen-group evaluation | Reduced only | group-disjoint split |
| Nigerian field validation | **Blocked: operator data and ethics approval** | none exists |

## Release gate

- [x] Test suite passes on the execution branch (see pull request for CI)
- [x] Real corpus rebuilt; fingerprint matches
- [ ] Full-scale NADIP, source-only and ablation results
- [x] Reduced-scale target comparisons, intervals and paired statistics
- [x] Objective 1 dataset, channel and stressor evidence
- [ ] Computational results for the full-scale model; economics clearly bounded in the dissertation
- [ ] Sensor imputation, cache fallback, outage recovery and hardware latency all evidenced
- [ ] Dissertation chapters, tables, abstract and conclusion regenerated (the thesis document is not in this repository)
- [x] Repository text distinguishes simulated conditions from field validation
- [x] Commit, configuration, seeds, data provenance and checksums archived for the new runs

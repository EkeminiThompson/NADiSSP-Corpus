# NADiP research-objective completion matrix

This file is the evidence checklist for the dissertation. A passing test suite establishes software correctness for tested paths; it does not establish that a research objective has been empirically achieved.

## Scope and interpretation rules

- The Nigerian target domain is a **simulated benchmark-derived domain** produced by configured perturbations. It is not live Nigerian operational telemetry.
- CMAPSS is the temporal corpus's valid run-to-failure RUL source; 3W provides event classification. AI4I is a static tabular product-instance benchmark evaluated separately with XGBoost, not pseudo-sequences or a NADiP adaptation domain. ESPset is a separate frequency-domain fault-classification experiment.
- ESPset is frequency-domain vibration spectra. It is evaluated separately for fault classification. It is not given a fabricated time axis, time-domain stressors, or RUL labels.
- Kinetics-400 initialisation is not claimed unless a compatible checkpoint is actually supplied and the load report confirms compatible tensors.
- Economic outputs are scenario projections using explicit assumptions, not operator-calibrated financial forecasts.
- No result belongs in the dissertation until its source output, configuration, seed(s), data provenance, and evaluation split are traceable.

## Objective 1 — Quantify domain shifts

**Objective:** Quantify domain shifts in multivariate sensor data across heterogeneous oil and gas asset domains.

| Evidence | Implementation / output | Completion condition |
|---|---|---|
| Input-space shift by dataset | src/evaluation/diagnostics.py::input_space_report; results/evaluation.json | Report MMD, Sinkhorn W1 and per-channel W1 for each dataset; record sample counts |
| External static benchmark | src/ai4i_experiment.py; results/ai4i_tabular.json | Report AI4I classification separately; do not combine it with temporal domain-shift or RUL claims |
| Shift by channel and stressor | Persisted corpus.npz["flags"]; controlled single-stressor counterfactuals; observed co-occurrence counts | Each of the five configured temporal stressors is isolated by applying it alone to the same clean source windows; mixed-target co-occurrence is reported separately. The AI4I-only sabotage stressor is excluded until a separate static-row protocol is specified |
| Representation shift before/after adaptation | domain_report; embedding_shift in results/evaluation.json | Compare source-only and adapted embeddings on the same held-out rows; report MMD/W1 reductions and a fresh domain-classifier score |
| Reproducibility | Configuration fingerprint, fixed seeds, corpus metadata | Preserve exact config, seed list and corpus metadata with outputs |

**Still required:** run the full corpus and all configured seeds; inspect channel/stressor shortfalls; report label prevalence and missingness as descriptive diagnostics where the source datasets support them. The current shift report characterises clean versus simulated perturbed versions within each dataset; do not describe it as proof of transfer between unrelated datasets or validation on Nigerian field telemetry.

## Objective 2 — Design the NADiP framework

**Objective:** Design a transfer-learning and domain-adaptation framework for predictive maintenance in heterogeneous industrial environments.

| Evidence | Implementation / output | Completion condition |
|---|---|---|
| Framework implementation | src/models/nadip.py, src/training/runner.py, src/training/variants.py | Architecture and training stages execute reproducibly |
| Source-only and adaptation-controlled baselines | scripts/run_ablation.py; results/ablation_results.json | Compare source-only Transformer, XGBoost/LSTM baselines, and full NADiP |
| Component ablations | GRL, SimCLR, Weibull, XGBoost and dataset-restricted variants | Report which components contribute; mark non-applicable variants honestly |
| Target-domain benefit | `scripts/run_ten_seed_evaluation.py`; `results/.../aggregate.json` | Complete all requested matched seeds for full NADiP and source-only Transformer; report target-only paired AUPRC, F1 and RUL RMSE effects with across-seed intervals |

**Recorded:** a ten-seed paired full-NADIP versus source-only Transformer pilot is complete under `configs/mac_cpu_experiment.yaml`; see `docs/TEN_SEED_CPU_PILOT_20261205.md`. It shows positive mean target-domain effects with across-seed intervals excluding zero, but is explicitly exploratory because the CPU architecture and schedule are reduced. **Still required:** full dissertation-scale evaluation and component-isolating multi-seed ablations. This comparison does not identify the causal contribution of individual components.

## Objective 3 — Evaluate predictive, adaptation, computational and economic performance

**Objective:** Evaluate NADiP using appropriate predictive, adaptation, computational and economic metrics.

| Evidence | Implementation / output | Completion condition |
|---|---|---|
| Fault prediction | AUPRC; primary F1 threshold selected on source validation only; secondary target-only threshold uses the retained 30% target-validation labels | Report both threshold protocols separately, with target-domain/per-dataset results and seed-level uncertainty |
| RUL prediction | RUL RMSE using has_rul masks | State valid RUL sample count; current valid RUL evidence is CMAPSS-only |
| Statistical comparisons | `scripts/run_ten_seed_evaluation.py`; paired comparisons across matched seeds | Compare NADiP with source-only on identical target test rows; report across-seed CIs, p-values and effect sizes cautiously. Keep within-seed group-bootstrap uncertainty separate |
| Explainability | TreeSHAP output in results/evaluation.json | Interpret feature and embedding contributions without claiming deep-model SHAP if not implemented |
| Computational performance | Training time, ONNX parity, host latency | Report hardware, software versions, mean and p95; do not transfer host latency to Jetson/Raspberry Pi |
| Economic scenario | scripts/run_economics.py; results/economics_summary.json | Use measured target AUPRC, propagate its seed uncertainty, disclose efficacy and cost assumptions |

**Recorded:** the reduced CPU-profile ten-seed paired comparison is documented in `docs/TEN_SEED_CPU_PILOT_20261205.md`. A host-only batch-one PyTorch-plus-XGBoost CPU inference benchmark was also measured on macOS (mean 11.735 ms, p95 12.779 ms, 85.22 sequences/s, peak process RSS 433.29 MB); see `docs/objective4/deployment_evaluation_report.md`. **Still required:** run the dissertation-scale configuration; archive raw aggregate/per-seed and benchmark JSON files with checksums and exact code/checkpoint provenance; complete component ablations; reconcile all dissertation tables against saved outputs; and assess deployment on the intended edge hardware. Economic outputs must be presented as sensitivity/scenario analysis unless primary operator cost data are available.

## Objective 4 — Robustness and generalisability

**Objective:** Validate robustness and generalisability under operating conditions representative of Nigeria's oil and gas sector.

| Evidence | Implementation / output | Completion condition |
|---|---|---|
| Packet loss | scripts/deployment_sim.py; target-only test rows | Report forward-fill and `window_backfill_ffill` separately; the latter backfills leading positions from the first observed sample in the completed window and is not a persistent prior-window cache. Keep this distinct from the serving API's cached-prediction fallback |
| Connectivity outage and recovery | simulate_outage; retained target validation labels only | Report drift assumptions, buffer size, recovery curve and limitations |
| Serving behaviour | FastAPI service tests; `docs/objective4/onnx_parity_20261205.json` | Service validation and cached-prediction fallback are tested; FP32 ONNX parity is measured for the neural component only. Full ensemble serving remains outstanding |
| Deployment latency | `scripts/benchmark_cpu_deployment.py`; `docs/objective4/deployment_evaluation_report.md`; `docs/objective4/onnx_latency_20261205.json` | Full PyTorch-plus-XGBoost host path: mean 11.735 ms, p95 12.779 ms, 85.22 sequences/s, peak RSS 433.29 MB. Neural-only ONNX host path: mean 0.917–1.379 ms, p95 1.323–2.379 ms. Target-edge hardware, INT8 and full API/network latency remain unmeasured |
| Cross-asset generalisability | Group-wise held-out units/wells within each dataset | Describe this as within-dataset unseen-group evaluation; do not claim leave-one-dataset-out transfer unless that experiment is run |
| Nigerian ecological validity | Public benchmarks plus documented perturbations | Explicitly state that live Nigerian facility validation remains future work without approved local telemetry |

## Run order

Run from the repository root with the project virtual environment active:

1. Verify raw-data inventory and checksums; do not add raw datasets or credentials to Git.
2. Build a candidate without overwriting the existing corpus: python scripts/prepare_corpus.py --set paths.processed_dir=data/processed_candidate_v2.
3. Audit it: python scripts/audit_corpus.py --processed-dir data/processed_candidate_v2. Resolve every ERROR before training.
4. Run the separate static-tabular AI4I benchmark when its CSV is present: python scripts/ai4i_experiment.py.
5. Run temporal ablations against the candidate corpus: python scripts/run_ablation.py --seeds 10 --set paths.processed_dir=data/processed_candidate_v2.
6. Run final evaluation against the same corpus only on suitable compute and after verifying checkpoint/config fingerprints: `scripts/evaluate.py` calls `train_variant` for full NADIP and source-only Transformer, so it can train missing stages; it is **not** a guaranteed inference-only command. Do not run it on the memory-constrained Mac as a quick report-generation step.
7. Run economic scenarios and deployment simulations from the newly generated results.
8. Run the separate pump-level LOPO ESPset spectral experiment when ESPset is present: python scripts/espset_experiment.py.
9. Regenerate figures from the new result artifacts: python scripts/make_figures.py.
10. Run python -m pytest -q. Smoke-config metrics must never be reported as dissertation results.

configs/smoke.yaml is for plumbing checks only; its metrics must never be reported as dissertation results.

## Dissertation release gate

Before declaring the objectives complete:

- [ ] The full test suite and CI pass on the final commit.
- [ ] The real corpus build reports actual counts, missing datasets, shortfalls and normaliser metadata.
- [ ] Full NADiP, source-only and ablation results exist for the configured independent seeds.
- [ ] Target-domain comparisons, confidence intervals and paired statistics are reported.
- [ ] Objective 1 diagnostics include dataset, channel and applied-stressor evidence.
- [ ] Objective 3 includes measured computational results and clearly bounded economic scenarios.
- [ ] Objective 4 distinguishes sensor imputation, service cache fallback, simulated outage recovery and actual hardware latency.
- [ ] The dissertation's tables, abstract and conclusion are regenerated from saved result artifacts; no stale or unsupported numbers remain.
- [ ] Limitations explicitly distinguish simulated Nigerian-relevant conditions from real Nigerian field validation.
- [ ] Data provenance, ethical approvals (if any non-public data are introduced), software commit, configuration and seed list are archived.

# Objective completion matrix (final evidence reconciliation, 8 December 2026)

This matrix separates completed deliverables from scale-limited experiments and external validation requirements. Objective 2's reduced-scale empirical evaluation is now audited as complete at that scale; the separate corrected-v7/v7c full-scale confirmatory programme remains uncompleted. Objective 4 is closed within its computational/simulation scope, with external-validation boundaries explicit. A test pass or archive-integrity check alone is not treated as research validation.

## Objective 1: quantify domain shifts

| Item | Status | Evidence / gap |
|---|---|---|
| Corrected v7 and v7c corpus construction | Complete | Fingerprints recorded in `PREPROCESSING_CORRECTION_20261206.md` |
| Cross-corpus array audit | Complete | Non-feature arrays identical; no unintended differing arrays |
| Group isolation and target-parent integrity | Complete for audited corpora | CMAPSS and 3W group/split checks passed |
| Source-training-only scaling | Complete for audited build | v7/v7c corpus audit |
| Earlier channel/stressor diagnostics | Complete at exploratory scale | `EVIDENCE_20261205.md`; retain caveats |
| Objective A analysis implementation | Complete | Paired RBF-MMD uses all matched groups by default; optional explicit cap; 1,999 permutations by default |
| Corrected v7 Objective A analysis | Complete | 873 matched CMAPSS groups; 151 matched 3W groups; 1,999 permutations |
| Corrected v7c Objective A sensitivity analysis | Complete | 873 matched CMAPSS groups; 151 matched 3W groups; 1,999 permutations |
| Objective A independent output and reproducibility validation | Complete | Deterministic replay reproduced all four JSON summaries and feature/missingness CSVs for both corpora |
| Objective A final repository archive | Complete | Checksummed archive committed at `results/objective_a_archive_20261207/`; commit `a9ff76d394ac03404db88fdb0d3a613efae891b7` |
| 3W within-window variability issue | Open scientific limitation | Window-centred v7c is a sensitivity representation, not proof the issue is resolved |
| AI4I / ESPset temporal diagnostics | Not applicable | Static/tabular and spectral modalities, not temporal histories |

### Objective A result summary

| Corpus | Dataset | Matched groups | MMD² | p-value | Domain-classifier AUC |
|---|---|---:|---:|---:|---:|
| v7 | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7 | 3W | 151 | 0.0119303753 | 0.0005 | 0.996537 |
| v7c | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7c | 3W | 151 | 0.7633234892 | 0.0005 | 0.994252 |

All analyses used 1,999 paired permutations and all matched groups. p=0.0005 is the plus-one permutation resolution floor. Do not directly compare raw 3W MMD² values across v7 and v7c because their feature representations differ. AUC measures domain separability, not predictive-maintenance accuracy or adaptation benefit.

## Objective 2: design and implement the framework

| Item | Status | Evidence / gap |
|---|---|---|
| NADiP implementation and resumable runner | Implemented | Source code, configuration and regression tests |
| CPU/CUDA device-handling correction | Complete | PR #34 merged as `aa10be7f79914ac9f2e9fc793f38b22428a0e140` |
| Automated tests | Latest broad run: 188 passed, 1 failed, 5 errors | The failure and errors were caused by missing `onnx` in the environment; focused Objective A tests passed |
| Reduced-scale empirical evaluation | Complete at reduced scale | 140 records; 14 variants; ten common seeds (42–51); run-record/metric audit passed; not a substitute for full schedule |
| Full-configuration feasibility | Passed for one run | T4 `full_nadip`, seed 42; ~55m53s, no OOM |
| Corrected-v7/v7c full-scale confirmatory matrices | Not completed; deferred | 140 runs per corpus (280 total) not completed because of funding and compute/storage constraints; future extension |
| Empirical benefit of GRL / SimCLR | Not established | Reduced-scale evidence does not show consistent independent benefit; no corrected full-scale confirmation is available |

## Objective 3: independently audit held-out evidence and thesis claims

<badge>Objective 3 audit and evidence-package archival COMPLETE — 7 December 2026</badge>

The agreed audit task—independently reviewing held-out experimental evidence and deciding which thesis performance claims are defensible—is complete. See the [canonical Objective 3 status record](objective3/OBJECTIVE3_STATUS_20261207.md). The completed audit and evidence package are documented in [Objective 3 evidence audit](OBJECTIVE3_EVIDENCE_AUDIT.md) and archived under `experiments/objective3_evidence_extraction_v1/`.

| Audit item | Status | Evidence / qualification |
|---|---|---|
| Read and inventory expected evidence sources | Complete | 13/13 source files read; no missing files |
| Validate extraction and evidence consistency checks | Complete | 11/11 checks passed |
| Reduced-scale ablation evidence | Audited | 14 variants × 10 seeds (42–51); exploratory/historical scale only |
| Checkpoint reload reproducibility | Complete | 140/140 reloads; 560 metric differences all zero within tolerance 0.0001 |
| Held-out group-bootstrap evidence | Audited | 1,000 replicates; 307 groups; 2,859 rows; ten seeds; contrasts not multiplicity-adjusted |
| Component-level claims | Audited | GRL and SimCLR alone do not show consistent benefit; Weibull contrast is positive in the archived reduced-scale experiment |
| AI4I static benchmark | Audited with provenance caveat | Separate static classification; third-party mirror bytes not verified against UCI |
| Input-space and representation diagnostics | Audited | Descriptive; fixed-seed subsampling means repeated values are not independent uncertainty estimates |
| Thesis claim-defensibility decision | Complete | Reported reduced-scale findings may be stated with limitations; full-scale superiority and Nigerian field validity are not established |
| Evidence extraction tables and package archival | Complete — PR #44 | `objective3_file_manifest.csv` and `objective3_metrics.csv` are committed with the summary JSON, extraction report and SHA-256 manifest; Colab suite: 204 passed, 36 warnings |
| Corrected-v7 140-run confirmatory matrix | Pending | Not part of the completed audit; still required for full-scale confirmation |
| Corrected-v7c 140-run sensitivity matrix | Pending | Separate confirmatory programme remains outstanding |
| Nigerian operator-data validation | Pending | Requires governed operator telemetry and external validation |

### Objective 3 audit conclusion

The archived reduced-scale combined-model contrast favours the full NADiP treatment over the source-only Transformer on the reported held-out metrics, but it is a combined, non-single-factor contrast and is not a corrected-v7 full-scale confirmation. Single-factor results do not establish a general benefit from GRL or SimCLR alone. The independent three-seed audit also found wide/overlapping intervals and mixed domain-alignment evidence. Accordingly, no unqualified model-superiority, domain-invariance or Nigerian field-generalisation claim is approved.

**Completion boundary:** Objective 3's evidence-audit and claims-defensibility deliverable is complete. Full-scale predictive-performance confirmation, final-checkpoint deployment evaluation and Nigerian field validation remain open research requirements.

## Objective 4: robustness and generalisability

| Item | Status | Evidence / gap |
|---|---|---|
| Packet-loss / outage / EWC simulation | Completed as a three-seed simulation | Benchmark-derived simulated conditions; mixed recovery (seeds 42–43 did not meet tolerance; seed 44 met it at epoch 2); not field evidence |
| ONNX parity | Partial; neural component only | Seeds 42–44; XGBoost excluded; no full-ensemble parity or INT8 target-device validation |
| Edge-device latency and operational validation | Not performed | Intended hardware, power/thermal, sustained load, security and monitoring measurements absent |
| Within-dataset unseen-group evaluation | Complete in audited split design | Group-disjoint split; broader split replication remains desirable |
| Checkpoint archive integrity and metadata audit | Complete — 7 Dec 2026 | 91/91 SHA-256 manifest entries verified; ten-seed metadata audit (seeds 42–51, config `8feca1f4694f1847`) passed; see `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`. Archive integrity only, not model validation |
| Nigerian operator-data / field validation | Not performed | Requires approved operator telemetry, ethics/data-use authorisation and an agreed independent validation protocol |

## Release gate

- [x] Corrected v7 and v7c corpora built and fingerprint-verified.
- [x] Cross-corpus and group-integrity audits completed.
- [x] CPU/CUDA device fix merged.
- [x] Reduced GPU smoke test passed.
- [x] One full-configuration NADiP feasibility run completed on a T4 without OOM.
- [x] Objective A paired-MMD implementation updated for all matched groups by default and 1,999 permutations.
- [x] Corrected v7 Objective A analysis completed.
- [x] Corrected v7c Objective A sensitivity analysis completed.
- [x] Objective A deterministic output validation and replay completed.
- [x] Objective A generated outputs, replay folders, validation report and provenance archive committed to Git (`results/objective_a_archive_20261207/`).
- [x] Objective 3 evidence extraction tables (`objective3_file_manifest.csv`, `objective3_metrics.csv`) merged to `main` in PR #44 (`0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`); Colab test suite: 204 passed.
- [x] Objective 4 checkpoint archive integrity and ten-seed metadata audit passed (91 manifest entries); this does not complete Objective 4 overall.
- [ ] Corrected v7 primary 140-run matrix completed and audited.
- [ ] Corrected v7c sensitivity 140-run matrix completed and audited.
- [ ] Full-scale matched-seed, Holm-adjusted and test-group bootstrap analyses generated.
- [ ] Final-checkpoint explainability and deployment evaluation completed.
- [ ] Edge hardware measured.
- [ ] Nigerian operator data and field validation obtained.
- [ ] Dissertation chapters, tables, abstract and conclusion regenerated from final verified results.

**Current conclusion:** corpus preparation, software correction/testing, Objective A analysis, Objective A reproducibility validation, and Objective A evidence archiving are complete. The corrected v7/v7c confirmatory model matrices and external validation requirements remain outstanding.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.



## Research accomplishments update — 7 December 2026

This update consolidates verified work completed across the repository. It supersedes older status statements in this README where they describe an earlier snapshot. The evidence remains deliberately separated by dataset modality and experimental scale.

### Completed and archived

- **Corrected temporal corpora and Objective A:** the v7 primary and v7c window-centred sensitivity corpora have recorded fingerprints and passed the documented cross-corpus/group-integrity audits. The domain-shift analysis used all 873 matched CMAPSS groups and 151 matched 3W groups, with 1,999 paired permutations for each dataset/representation. All four analyses returned p=0.0005 (the permutation-resolution floor); domain-classifier AUC ranged from 0.994252 to 1.000000. Deterministic replay reproduced all four JSON summaries and the feature-shift and raw-missingness CSVs exactly. The checksummed archive is in `results/objective_a_archive_20261207/`.
- **Objective 3 evidence audit:** 13/13 expected evidence sources were read and 11/11 extraction checks passed. The historical reduced-scale experiment's 140 checkpoint reloads were reproduced; all 560 metric comparisons had zero differences within the stated tolerance. The held-out group-bootstrap audit covered 1,000 replicates, 307 groups and 2,859 rows. The extraction summary, manifest, metrics CSV, report and checksums are committed in `experiments/objective3_evidence_extraction_v1/` (PR #44).
- **Objective 4 evidence preservation:** the raw deployment simulation, CPU benchmark, configuration, provenance and checksums are archived in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint-integrity audit verified 91/91 SHA-256 entries and the ten-seed metadata for configuration fingerprint `8feca1f4694f1847`.
- **CPU and deployment measurements:** a host-only batch-one full NADiP CPU benchmark recorded mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s and peak RSS 433.29 MB. Neural-only ONNX parity was confirmed for seeds 42–44, with AUPRC differences around 10^-7. These are Mac host measurements; the ONNX graph excludes XGBoost and no INT8 or intended edge-device validation is claimed.
- **ESPset pump-held-out spectral classification:** the archived leave-one-pump-out analysis covers 5,737 spectra from 11 pumps, 12,103 frequency bins and four retained labels. The engineered-feature XGBoost model achieved AUPRC 0.862 (95% pump-cluster bootstrap CI 0.801–0.917), F1 0.821, accuracy 0.929 and macro-F1 0.709. The result is a separate frequency-domain classification task, not temporal prognostics or RUL prediction. Class imbalance and limited pump coverage—particularly only two pumps containing Misalignment—must be disclosed; official raw-data provenance/licensing verification remains a separate requirement.
- **Software and repository validation:** the synced Colab test run associated with the Objective 3 integration reported 204 passed and 36 warnings. A separate GitHub Actions completion-audit run 645 completed successfully on its recorded commit. These validate software/evidence workflows, not model superiority or research-objective completion.
- **Repository integration:** PR #42 archived Objective 4 raw artifacts; PR #43 clarified its partial status; PR #44 committed the Objective 3 manifest and metrics tables; PR #45 synchronized thesis-facing completion documentation.

### Current objective status

| Workstream | Status |
|---|---|
| Objective A corrected-v7/v7c domain-shift analysis and reproducibility archive | Complete |
| Objective 2 framework implementation and software readiness | Implemented; full-scale empirical confirmation outstanding |
| Objective 3 independent evidence audit, extraction and archival | Complete as an audit deliverable; broader empirical-performance objective remains partial |
| Objective 4 computational robustness and deployment-feasibility evaluation | Complete within benchmark/simulation scope; independent field and intended edge validation remain future work |
| ESPset pump-held-out spectral classification experiment | Completed as a separate exploratory modality analysis; provenance and independent validation caveats remain |
| Corrected-v7 primary confirmatory matrix | Outstanding: 14 variants × 10 seeds = 140 runs |
| Corrected-v7c sensitivity matrix | Outstanding: separate 14 × 10 = 140 runs |
| Nigerian operator-data validation | Not performed |
| Intended edge-device / production validation | Not performed |

### Interpretation and claim boundaries

The legacy reduced-scale 140-run ablation, ten-seed CPU checkpoint archive, ESPset spectral analysis, domain-shift analyses and deployment measurements are distinct evidence streams. None substitutes for the corrected-v7/v7c full-scale 280-run confirmatory programme. The target domain used in the temporal experiments is benchmark-derived and simulated, not Nigerian operator telemetry. Do not claim validated Nigerian facility performance, full-scale model superiority, reliable outage recovery across seeds, full-ensemble ONNX parity, INT8 performance or production/edge readiness.

For the detailed evidence map and next steps, see `docs/RESEARCH_ACCOMPLISHMENTS_20261207.md`, `docs/OBJECTIVE_COMPLETION_MATRIX.md`, `docs/evidence/THESIS_EVIDENCE_INDEX.md` and `docs/FULL_SCALE_RUNBOOK.md`.


## 8 December 2026 execution-preparation update

The corrected v7 and v7c corpora were restored in Colab and independently verified against the established 24,000-row corpus fingerprints and NPZ SHA-256 hashes. The preflight runtime was Python 3.13.16, PyTorch 2.14.1+cu130 and an NVIDIA Tesla T4. The full schedule is prepared as 14 variants × seeds 42–51 for each corpus (140 per corpus; 280 planned runs). The new launch cell has been supplied, but no execution log for the new paths has yet been reported.

| Programme | Existing evidence | Current status |
|---|---|---|
| v7 full-config feasibility | One full_nadip seed-42 run and its prediction/aggregate metadata | Feasibility only; not a matrix |
| v7 prior confirmatory partial | Seed-42 records/predictions for full_nadip, no_grl and no_simclr; no complete aggregate/completion ledger; checkpoint folder also contains partial no_weibull material | Partial; preserve and audit compatibility before reuse |
| v7c prior full/confirmatory | No corresponding output/checkpoint directories found in prior Drive inventory | Not evidenced |
| New v7 matrix | experiments/nadip_v7_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |
| New v7c matrix | experiments/nadip_v7c_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |

This does not mean no earlier runs exist; it means neither corpus has a complete 140-run matrix. The new output/checkpoint paths intentionally preserve the earlier partial folders. Do not combine older records with the new paths unless config, experiment fingerprint, corpus fingerprint, prediction artifacts and checkpoint hashes are explicitly verified. Google Drive had approximately 5.84 GB free at preflight and Colab local storage approximately 112.27 GB free; the 280-run checkpoint footprint is not yet measured, so storage is a material risk. No deletion or pruning is assumed.

The authoritative runtime, corpus hashes, prior partial-run inventory, paths and completion gate are recorded in docs/evidence/EXECUTION_STATUS_20261208.md. Objective 2 implementation/readiness is complete, but corrected-v7/v7c full-scale empirical confirmation remains pending. Nigerian operator-data validation and intended edge-device validation remain outstanding.


## Objective 2 close-out addendum — 8 December 2026 (authoritative)

The reduced-scale empirical evaluation is now **COMPLETE at its executed scope**. The existing `experiments/20261205_reduced_cpu_ablation_v1/` audit found 140 run records across all 14 variants and ten common seeds (42–51). All 140 records shared corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` and experiment fingerprint `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`. The audit passed run-record identity, terminal-status, overall AUPRC/F1, metric-bound, common-fingerprint and duplicate-record checks.

| Objective 2 component | Updated status | Boundary |
|---|---|---|
| Framework implementation and resumable experiment runner | Complete | Software implementation |
| Source/configuration readiness audit | Complete as readiness deliverable | Does not prove model superiority |
| Reduced-scale 14-variant × 10-seed empirical evaluation | **Complete** | 140/140 records audited at reduced scale |
| Run-record and metric audit | **PASS** | One corpus fingerprint and one experiment fingerprint across matched records |
| Corrected-v7 full-dissertation-scale matrix | Not completed | 140-run matrix; deferred because of funding/compute/storage constraints |
| Corrected-v7c full-dissertation-scale sensitivity matrix | Not completed | Separate 140-run matrix; deferred for the same reason |
| Nigerian operator-data validation | Not performed | Requires approvals and representative operator telemetry |

This close-out supersedes the earlier wording in this matrix that listed the reduced-scale ablation only as exploratory evidence without a completed 10-seed run-record audit. It does **not** supersede the distinction between reduced-scale and full-dissertation-scale experiments. The full-scale 280-run programme remains uncompleted and must not be marked complete.

The detailed evidence boundary, audit fingerprints and thesis-ready funding limitation are in [Objective 2 reduced-scale close-out](OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md).


## Final status reconciliation — 8 December 2026

| Objective | Final status | Completion boundary |
|---|---|---|
| Objective A — domain-shift analysis | **Complete** | Corrected v7 primary and v7c sensitivity analyses, deterministic replay and checksummed archive. |
| Objective 2 — framework and empirical evaluation | **Complete at reduced scale** | Framework implemented; 140-run reduced-scale evaluation audited across 14 variants and ten common seeds. Corrected-v7/v7c full-scale matrices (280 planned runs) were not completed because of funding and compute/storage constraints. |
| Objective 3 — evidence audit | **Complete as an audit deliverable** | Extraction, validation, checkpoint-reload reproduction and claims-defensibility work completed. It does not substitute for full-scale model-performance confirmation. |
| Objective 4 — robustness and generalisability | **Complete within computational evaluation scope** | Three-seed benchmark-derived packet-loss/outage/EWC simulation, unseen-group evaluation, host CPU benchmark, neural-component ONNX parity and checkpoint-integrity audit completed and archived. The simulation found mixed recovery; no reliable recovery claim is made. Independent Nigerian field validation, intended edge-device measurements and production/operational validation remain external-validation extensions. |

**Reporting rule:** Objective 4 is complete as a computational robustness/deployment-feasibility evaluation, not as a production deployment or independent field-validation programme. Do not claim reliable outage recovery across seeds, full-ensemble ONNX parity, INT8/edge performance, Nigerian operator validation or production readiness. The corrected-v7/v7c full-scale matrices and superiority claims also remain uncompleted.


## Objective 4 close-out — 8 December 2026

**Status: COMPLETE — computational/simulation evaluation.** The objective's computational work package has been executed, measured, archived and bounded:

- Benchmark-derived packet-loss and outage/EWC robustness simulations were run for seeds 42–44. Recovery was mixed: seeds 42 and 43 did not meet the validation recovery tolerance; seed 44 met it at epoch 2. This is a result, not a reason to hide or rerun the experiment until it passes.
- Within-dataset unseen-group evaluation was completed using group-disjoint evaluation splits.
- Full PyTorch-plus-XGBoost host CPU inference was measured: mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s and peak RSS 433.29 MB.
- FP32 ONNX parity and latency were measured for the Transformer/Weibull neural component for seeds 42–44. XGBoost was not exported; INT8 was not measured.
- Checkpoint archive integrity passed for 91/91 SHA-256 entries, with ten-seed metadata consistency verified for the audited configuration.

**Completion boundary:** this closes the computational evaluation against benchmark-derived operational stressors and host inference. It does not establish full-ensemble ONNX parity, reliable recovery across all seeds, INT8, intended edge-device performance, security/load/monitoring validation, production readiness or independent Nigerian operator-field generalisability. Those require equipment, access, approvals and operator data beyond the completed computational study. See `docs/objective4/OBJECTIVE4_CLOSEOUT_20261208.md` for the canonical closure statement.

## Economic performance scenario analysis — Objective (c) component

<badge>Reproducible scenario-modelling deliverable COMPLETE — 8 December 2026</badge>

A standard-library Python implementation now calculates five-year total cost of ownership (TCO), net present value (NPV), simple payback and uncertainty using triangular Monte Carlo input distributions. The deterministic self-test passed and the corrected 20,000-draw run (seed 42; one representative asset) completed successfully in GitHub Actions run 48024557849. See [economic scenario protocol and results](economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md), the script at `scripts/economic_scenario_analysis.py`, and workflow artifact `nadip-economic-scenario-analysis` (artifact ID 16150637670; 90-day retention).

| Metric | P5 | Median | P95 |
|---|---:|---:|---:|
| Five-year NPV | ₦67,541,509 | ₦946,308,621 | ₦3,583,069,726 |
| Undiscounted five-year TCO saving | ₦173,509,869 | ₦1,818,839,037 | ₦6,735,103,801 |

Positive NPV occurred in 97.46% of draws; positive TCO saving in 98.05%; simple payback within five years in 98.845%. These are conditional simulation proportions under provisional analyst-selected input distributions, **not** probabilities of commercial success or measured NADiP savings.

**Completion boundary:** the reproducible computational economic-scenario deliverable is complete. The 4.7 failures/asset/year mode is retained from the thesis draft but is not verified against audited NUPRC/NNPC asset statistics. Cost, downtime, avoided-failure, maintenance-reduction and implementation-cost distributions remain provisional sensitivity assumptions. The 23% discount-rate mode is a scenario anchor, not the CBN MPR used as corporate WACC. Operator-calibrated TCO/NPV, validated intervention effectiveness, and investment-grade economics remain outstanding pending primary operator cost/failure records, vendor quotations and an operator-approved hurdle rate. Therefore, **the economic component of Objective (c) is not fully validated**, and Objective (c) must not be marked wholly complete on this basis.


## Nigerian PdM economic evidence update — 8 December 2026

The economic-scenario model was recalibrated to a Nigerian pipeline operating-unit proxy using the reported 30-to-12 downtime days (60%) and ₦1.5bn-to-₦950m maintenance comparison (36.7%) as central anchors. The separate multi-site study's 68.2% and 47.3% reductions are upper sensitivity anchors only. The new 20,000-draw run passed (seed 42; GitHub Actions run 48029382248; artifact 16153358968): NPV P5/median/P95 ₦5.770bn/₦13.888bn/₦31.495bn; TCO savings P5/median/P95 ₦12.414bn/₦27.612bn/₦60.448bn.

The 100% positive-NPV and five-year-payback shares are conditional on lower bounds that already assume at least 30% reductions; they are not commercial-success probabilities. The model retains analyst assumptions for contribution margin, CAPEX, training, OPEX, inflation and discount rate. The compressor-specific failure rate is not mixed into the pipeline profile; the paper's ₦800m/₦950m discrepancy is disclosed. See the [Nigerian PdM evidence register](economic/NIGERIAN_PDM_EVIDENCE_REGISTER_20261208.md) and [economic protocol](economic/ECONOMIC_SCENARIO_ANALYSIS_PROTOCOL_20261208.md). Operator-calibrated economics and full Objective (c) validation remain outstanding.


## Contributions-to-knowledge cross-reference — 8 December 2026

The study's seven knowledge contributions are consolidated in [CONTRIBUTIONS_TO_KNOWLEDGE_20261208.md](CONTRIBUTIONS_TO_KNOWLEDGE_20261208.md). The cross-reference is: integrated NADiP architecture (framework/model implementation); physics-informed augmentation (data and augmentation pipeline); component interaction/ablation methodology (Objective 2 reduced-scale evaluation and Objective 3 evidence audit); Nigerian-context TCO/NPV framework (economic scenario analysis); serving prototype and computational evaluation (Objective 4); sensor-vulnerability-informed perturbation allocation (augmentation design); and heterogeneous-asset framework (multi-dataset, modality-aware research design). The central document is the authoritative Section 5.5 wording.

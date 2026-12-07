# Objective completion matrix (evidence-based, 7 December 2026)

This matrix separates verified software/corpus work, Objective A domain-shift analysis and validation, the full-configuration feasibility pilot, the still-pending confirmatory experiment programme, and external validation requirements. A test pass or one successful full-config run is not equivalent to completing a research objective.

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
| Reduced-scale component ablations | Complete, exploratory only | Legacy 140-run reduced ablation; not a substitute for full schedule |
| Full-configuration feasibility | Passed for one run | T4 `full_nadip`, seed 42; ~55m53s, no OOM |
| Full-scale component ablations | Not complete | Requires the 140-run v7 matrix and separate v7c sensitivity matrix |
| Empirical benefit of GRL / SimCLR | Not established | Earlier reduced-scale analysis did not demonstrate benefit; await corrected full-scale evidence |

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
| Earlier packet-loss and outage simulation | Reduced only, 3 seeds | Prior evidence; not repeated on corrected full-scale checkpoints |
| ONNX parity | Partial, neural component only | XGBoost not exported; no INT8 target-device validation |
| Edge-device latency | Blocked | Intended Jetson / Raspberry Pi / production hardware not yet tested |
| Within-dataset unseen-group evaluation | Complete in audited split design | Group-disjoint split; broader split replication remains desirable |
| Checkpoint archive integrity and metadata audit | Complete — 7 Dec 2026 | 91/91 SHA-256 manifest entries verified; ten-seed metadata audit (seeds 42–51, config `8feca1f4694f1847`) passed; see `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`. Archive integrity only, not model validation |
| Nigerian field validation | Blocked | Requires operator telemetry, approvals and an agreed validation protocol |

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

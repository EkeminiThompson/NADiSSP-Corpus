# Objective completion matrix (evidence-based, 7 December 2026)

This matrix separates verified software/corpus work, reduced-scale research evidence, a full-configuration feasibility pilot, Objective A's implemented analysis protocol, and the still-pending confirmatory experiment programme. A test pass or one successful full-config run is not equivalent to completing a research objective.

## Objective 1: quantify domain shifts

| Item | Status | Evidence / gap |
|---|---|---|
| Corrected v7 and v7c corpus construction | Complete | Fingerprints recorded in `PREPROCESSING_CORRECTION_20261206.md` |
| Cross-corpus array audit | Complete | Non-feature arrays identical; no unintended differing arrays |
| Group isolation and target-parent integrity | Complete for audited corpora | CMAPSS 1,285 groups; 3W 242 groups; no cross-split group or target-parent mismatch |
| Source-training-only scaling | Complete for audited build | v7/v7c corpus audit |
| Earlier channel/stressor diagnostics | Complete at exploratory scale | `EVIDENCE_20261205.md`; retain caveats |
| Objective A analysis implementation | Implemented and CI-checked | Paired RBF-MMD now uses all matched groups by default; optional explicit cap; 1,999 permutations by default; full-group and shape-validation tests added |
| Corrected v7 Objective A rerun | Pending execution | Must verify actual group counts, permutation count and output manifest |
| Corrected v7c Objective A rerun | Pending execution | Separate sensitivity output; must verify actual group counts and permutation count |
| v7/v7c result validation and comparison | Not started | Do not compare raw W3 MMD² across the different feature representations |
| Objective A report/provenance archive | Not started | Archive only after successful runs and review; do not commit raw/large corpora |
| 3W within-window variability issue | Open scientific limitation | Window-centred v7c is a sensitivity representation, not proof the issue is resolved |
| AI4I / ESPset temporal diagnostics | Not applicable | Static/tabular and spectral modalities, not temporal histories |

## Objective 2: design and implement the framework

| Item | Status | Evidence / gap |
|---|---|---|
| NADiP implementation and resumable runner | Implemented | Source code, configuration and regression tests |
| CPU/CUDA device-handling correction | Complete | PR #34 merged as `aa10be7f79914ac9f2e9fc793f38b22428a0e140` |
| Automated tests | Passed | 187 passed on the corrected PR head |
| Reduced-scale component ablations | Complete, exploratory only | Legacy 140-run reduced ablation; not a substitute for full schedule |
| Full-configuration feasibility | Passed for one run | T4 `full_nadip`, seed 42; ~55m53s, no OOM |
| Full-scale component ablations | Not complete | Requires the 140-run v7 matrix and separate v7c sensitivity matrix |
| Empirical benefit of GRL / SimCLR | Not established | Earlier reduced-scale analysis did not demonstrate benefit; await corrected full-scale evidence |

## Objective 3: evaluate predictive performance

| Item | Status | Evidence / gap |
|---|---|---|
| Corrected v7 primary confirmatory matrix | Pending / not evidenced complete | 14 variants × 10 seeds = 140 runs |
| Corrected v7c sensitivity matrix | Pending / not evidenced complete | Separate 14 variants × 10 seeds = 140 runs |
| Full-scale matched-seed and group-bootstrap analysis | Pending | Run only after each matrix has all reviewed terminal records |
| Reduced-scale metrics and uncertainty | Complete, exploratory only | `EVIDENCE_20261205.md`; old corpus, not corrected v7 |
| Full-config feasibility execution | Complete for one variant/seed only | Does not provide a full performance comparison |
| AI4I static benchmark | Separate prior experiment | Do not pool with temporal prognostics |
| ESPset spectral experiment | Separate / not confirmatory | No full-scale temporal result |
| Explainability and final-checkpoint evaluation | Pending final checkpoints | Must be rerun/verified against final model outputs |

## Objective 4: robustness and generalisability

| Item | Status | Evidence / gap |
|---|---|---|
| Earlier packet-loss and outage simulation | Reduced only, 3 seeds | Prior evidence; not repeated on corrected full-scale checkpoints |
| ONNX parity | Partial, neural component only | XGBoost not exported; no INT8 target-device validation |
| Edge-device latency | Blocked | Intended Jetson / Raspberry Pi / production hardware not yet tested |
| Within-dataset unseen-group evaluation | Complete in audited split design | Group-disjoint split; broader split replication remains desirable |
| Nigerian field validation | Blocked | Requires operator telemetry, approvals and an agreed validation protocol |

## Release gate

- [x] Corrected v7 and v7c corpora built and fingerprint-verified.
- [x] Cross-corpus and group-integrity audits completed.
- [x] CPU/CUDA device fix merged.
- [x] 187 automated tests passed on the corrected PR head.
- [x] Reduced GPU smoke test passed.
- [x] One full-configuration NADiP feasibility run completed on a T4 without OOM.
- [x] Objective A paired-MMD implementation updated for all matched groups by default and 1,999 permutations; CI passed.
- [ ] Corrected v7 Objective A analysis rerun completed.
- [ ] Corrected v7c Objective A sensitivity rerun completed.
- [ ] Objective A result validation, comparison and provenance archive completed.
- [ ] Corrected v7 primary 140-run matrix completed and audited.
- [ ] Corrected v7c sensitivity 140-run matrix completed and audited.
- [ ] Full-scale matched-seed, Holm-adjusted and test-group bootstrap analyses generated.
- [ ] Final-checkpoint explainability and deployment evaluation completed.
- [ ] Edge hardware measured.
- [ ] Nigerian operator data and field validation obtained.
- [ ] Dissertation chapters, tables, abstract and conclusion regenerated from final verified results.

**Current conclusion:** corpus preparation, software correction/testing, Objective A analysis implementation and one-run full-configuration GPU feasibility are complete. The corrected v7/v7c Objective A reruns are the immediate execution task. The confirmatory model matrices and external validation requirements remain outstanding.

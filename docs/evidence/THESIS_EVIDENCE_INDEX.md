# Thesis evidence index

**Researcher and author:** Ekemini Thompson · [ORCID 0009-0006-0072-3905](https://orcid.org/0009-0006-0072-3905) · Nnamdi Azikiwe University, Awka, Nigeria.

This index supports confident, evidence-led reporting of the original NADiP research contribution. The evidence is not limited to model metrics: it includes the framework and software implementation, data/modality design, analysis methods, reproducibility and audit infrastructure, deployment prototype, computational measurements and economic scenario modelling. Each claim below remains tied to its actual evidence and scope.

This index maps dissertation claims to repository evidence and identifies where evidence is absent. Status reconciled 8 December 2026.

| Thesis area / claim | Implementation or evidence | Status / qualification |
|---|---|---|
| Dataset acquisition and preprocessing | `src/data/loaders.py`, `src/data/corpus.py`, `docs/ALIGNMENT.md` | Dataset-specific modality boundaries apply; raw data are not redistributed |
| Group-aware splitting and leakage controls | Corpus audit JSON and `docs/evidence/CORPUS_AUDIT_REPORT.md` | Split/group/parent-link checks recorded; note earlier test-split reuse where relevant |
| 3W missing-value correction | `configs/corpus_v7_missing_aware.yaml`, `docs/PREPROCESSING_CORRECTION_20261206.md` | v7 corrects never-observed values; does not solve flat/frozen 3W windows or simulation shortcut |
| Window-centred sensitivity | `configs/corpus_v7_window_centred.yaml` | v7c is sensitivity-only; no model result may be inferred from corpus audit |
| Objective A domain-shift protocol | `scripts/analyse_domain_shift.py`, `docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md`, `tests/test_domain_shift_analysis.py` | Implemented; all matched groups used by default; 1,999 paired permutations |
| Objective A corrected empirical results | `docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md`; `results/objective_a_archive_20261207/original/` and `replay/` | Completed for v7 and v7c; 873 matched CMAPSS groups and 151 matched 3W groups; p=0.0005 in all four analyses |
| Objective 3 held-out evidence audit, extraction and claims-defensibility decision | `docs/OBJECTIVE3_EVIDENCE_AUDIT.md`, `experiments/objective3_evidence_extraction_v1/` | Audit and package archival complete; canonical status: `docs/objective3/OBJECTIVE3_STATUS_20261207.md`; 13/13 sources read, 11/11 checks passed, 140/140 reduced-scale checkpoint reloads reproduced with 560/560 metric differences zero. `objective3_file_manifest.csv` and `objective3_metrics.csv` are now committed on `main` via PR #44 (merge `0e9fb0b`). Colab suite: 204 passed, 36 warnings. Full-scale confirmatory matrices and Nigerian field validation remain outstanding |
| Objective A reproducibility validation | `results/objective_a_archive_20261207/validation_report.txt`, `PROVENANCE.json`, and `SHA256SUMS.txt` | Passed; exact JSON metrics and feature/missingness CSV reproduction; checksummed archive committed and pushed (commit `a9ff76d394ac03404db88fdb0d3a613efae891b7`) |
| Model architecture and stages | `src/models/`, `src/training/runner.py`, `src/training/variants.py`, `docs/OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md` | Framework implemented; reduced-scale 140-run empirical evaluation audited complete; corrected-v7/v7c full-scale confirmation deferred for funding/compute/storage constraints |
| Legacy reduced-scale performance | `docs/EVIDENCE_20261205.md`, `experiments/20261205_reduced_report_v1/tables.md` | 140-run exploratory evidence; benchmark-derived simulated target |
| Legacy component contrasts | `experiments/20261206_legacy_group_bootstrap_cmapss_v1/group_bootstrap.json` and W3 counterpart | Legacy only; no transfer to corrected v7 |
| Legacy checkpoint reproduction | `docs/evidence/CHECKPOINT_REPRODUCIBILITY_REPORT.md` | 140/140 reloads; archive lacks durable public storage |
| Corrected v7/v7c confirmatory model results | No complete committed result package | Outstanding; Objective A domain-shift findings are not model-performance results |
| Explainability / TreeSHAP | `src/evaluation/explain.py` | Implementation path exists; completed final-model artifact not verified |
| Objective 4 checkpoint archive integrity | `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`, `checkpoints/nadip_mac_cpu_multiseed/full_nadip/SHA256SUMS.txt` | 91/91 manifest entries verified; ten-seed metadata audit passed for config `8feca1f4694f1847`; integrity/provenance only, not model-performance or field validation |
| Deployment / ONNX / API | `scripts/deployment_evaluation.py`, `src/serving/app.py`, `docs/objective4/deployment_evaluation_report.md` | Objective 4 computational evaluation complete: three-seed simulated outage/EWC (mixed recovery), unseen-group evaluation, host CPU benchmark and neural-only ONNX parity for seeds 42–44; checkpoint integrity 91/91 hashes and ten-seed metadata audit. No full-ensemble parity, INT8, intended edge-device or production/field validation is claimed |
| ESPset | `docs/ALIGNMENT.md`, `docs/evidence/ESPSET_SPECTRAL_READINESS_REPORT.md` | Spectral classification only; raw dataset not verified |
| Nigerian field validation | Protocol and external-dependency documentation | Not performed; requires ethics approval and operator data |
| Economic analysis | `src/evaluation/economic.py`, `docs/ALIGNMENT.md` | Scenario assumptions; dissertation Table 4.9a/4.9b inconsistency needs correction |

## Objective A verified values

| Corpus | Dataset | Matched groups | MMD² | p-value | Classifier AUC |
|---|---|---:|---:|---:|---:|
| v7 | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7 | 3W | 151 | 0.0119303753 | 0.0005 | 0.996537 |
| v7c | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7c | 3W | 151 | 0.7633234892 | 0.0005 | 0.994252 |

All four analyses used 1,999 paired permutations and all matched groups. The p-value is at the plus-one permutation resolution floor. Do not compare raw 3W MMD² values across v7 and v7c because their feature representations differ. The domain-classifier AUC quantifies separability, not predictive-maintenance accuracy or adaptation benefit.

## Claim-to-table rules

- Every reported value must point to a committed machine-readable result file, configuration, corpus fingerprint and analysis script.
- The Objective 3 extraction package is committed at `experiments/objective3_evidence_extraction_v1/`; cite its summary, file manifest, metrics table, report and SHA-256 manifest. Treat its legacy reduced-scale contents as audit evidence, not corrected-v7 full-scale results.
- Mark results as legacy reduced-scale, corrected Objective A domain-shift analysis, simulated, host-measured, projected or field-observed.
- Keep CMAPSS RUL separate from 3W event classification, AI4I static classification and ESPset spectral classification.
- Objective A original/replay outputs and validation evidence are committed under `results/objective_a_archive_20261207/`; cite the archived files and provenance rather than transient Colab paths.
- Replace any thesis statement that implies Kinetics-400 initialisation: repository alignment says Kinetics-400 is not used; industrial self-supervised source pretraining is the implemented path.
- Do not claim GRL/SimCLR benefits without corrected single-factor model-performance evidence.
- Do not use Objective A domain-separability findings as evidence of predictive accuracy, transfer benefit, or Nigerian field generalisability.

## Objective 4 status clarification — 7 December 2026

**Historical status (7 December): partially evidenced. Superseded by the 8 December computational close-out.** The raw deployment simulation, CPU benchmark, experiment configuration, provenance and SHA-256 manifest are preserved in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit passed (91/91 SHA-256 entries and metadata checks for seeds 42–51).

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Objective 4 completion boundary (8 December):** the computational robustness/deployment-feasibility evaluation is complete. Full-ensemble parity, INT8, intended edge-device latency/memory/throughput/power/thermal testing, production security/load/monitoring assessment and independent Nigerian operator-data/field validation remain future external-validation work. Thesis statements must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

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


## 8 December 2026 execution-preparation addendum

The v7 and v7c processed corpora were restored in Colab and independently matched the established corpus fingerprints and NPZ SHA-256 hashes (24,000 rows each). This is corpus-integrity evidence, not model-performance evidence. The new full-scale schedule is 14 variants × ten seeds for each corpus (280 planned runs); the launch cell has been prepared, but no execution log for the new paths has been reported. Existing v7 seed-42 pilot and partial confirmatory records are feasibility/partial evidence only. No complete 140-run matrix is currently evidenced for either corpus. The authoritative runtime, Drive paths, prior partial-run inventory and completion criteria are in EXECUTION_STATUS_20261208.md.

Thesis use: it is appropriate to state that the corrected corpora were restored and integrity-verified and that the full-scale confirmatory experiment was prepared. It is not appropriate to report the planned 280 runs as executed, infer performance from partial seed-42 runs, or claim corrected-v7/v7c superiority. Nigerian operator-data validation and edge-device validation remain absent.


## Objective 2 reduced-scale evaluation close-out — 8 December 2026

**Status: complete at reduced scale.** Colab audit of `experiments/20261205_reduced_cpu_ablation_v1/` found 140 records, 14 variants and ten common seeds (42–51). All matched records shared corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` and experiment fingerprint `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`. The run-record/metric audit passed for 140/140 records. The audit checked identity, terminal status, overall AUPRC/F1 validity and bounds, common fingerprints and duplicate records.

**Thesis claim boundary:** these are reduced-scale empirical results. The corrected-v7/v7c full-dissertation-scale 280-run confirmatory programme was not completed because of funding and compute/storage constraints. Do not describe reduced-scale findings as corrected-v7/v7c full-scale confirmation. The Colab-generated audit CSV/JSON files require a separate durable-archive check before citation as committed artifacts.

Canonical close-out: [Objective 2 reduced-scale evaluation](../OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md).


## Final objective status — 8 December 2026

- **Objective A:** complete — corrected-v7/v7c domain-shift analyses and reproducibility archive.
- **Objective 2:** complete at reduced scale — 140 run records, 14 variants and ten common seeds audited. The separate corrected-v7/v7c full-scale 280-run programme was not completed because of funding and compute/storage constraints.
- **Objective 3:** complete as an independent evidence-audit/extraction deliverable; not a substitute for full-scale predictive-performance confirmation.
- **Objective 4:** complete within computational/simulation scope — benchmark-derived robustness simulation, within-dataset unseen-group evaluation, host benchmark, neural-only ONNX parity and checkpoint integrity are complete; approved Nigerian operator-data validation, intended edge-device testing and production/operational validation remain future external-validation work.

For the consolidated completion decision and thesis-ready wording, see [`docs/FINAL_RESEARCH_CLOSEOUT_20261208.md`](../FINAL_RESEARCH_CLOSEOUT_20261208.md).


## Objective 4 final status — 8 December 2026

**Complete within computational/simulation scope.** Cite `docs/objective4/OBJECTIVE4_CLOSEOUT_20261208.md` as the canonical close-out. Do not extend this status to production readiness, intended edge hardware or independent Nigerian field generalisability.


## Contribution-level reporting

The doctoral contribution should be described as an integrated framework-and-evidence programme led by Ekemini Thompson, not as a single benchmark result. Cite the framework implementation, analysis protocols, archived result packages, independent evidence audit, computational evaluation, serving prototype and economic scenario model together where relevant. Distinguish (1) original design and implementation, (2) completed empirical or computational findings, (3) scenario projections, and (4) external validation still required. A limitation in one validation tier does not invalidate contributions established in another tier.

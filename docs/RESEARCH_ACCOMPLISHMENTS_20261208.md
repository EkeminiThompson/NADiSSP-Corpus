# Consolidated research accomplishments and evidence status

**Evidence cut-off: 8 December 2026.** This update adds the corrected-corpus Colab restoration and confirmatory execution preparation to the 7 December evidence inventory. Completed audit and archival deliverables remain distinct from full-scale empirical validation.

## 1. Completed and archived evidence

- **Corrected corpora and Objective A:** v7 and v7c corpus construction, fingerprints, group/split integrity checks, full-group domain-shift analyses and deterministic replay archive are complete. The analyses used 873 matched CMAPSS groups and 151 matched 3W groups with 1,999 paired permutations. All four p-values are 0.0005, the plus-one resolution floor; domain AUC ranges from 0.994252 to 1.000000. The AUCs indicate domain separability, not predictive performance or adaptation benefit.
- **Objective 3 audit and extraction:** 13/13 expected evidence sources were read; 11/11 checks passed; the historical reduced-scale 140/140 checkpoint reloads were reproduced with zero differences across 560 metric comparisons; group bootstrap used 1,000 replicates, 307 groups and 2,859 rows. The evidence package is committed.
- **Objective 4 preservation:** raw deployment/CPU artifacts are archived and 91/91 checkpoint SHA-256 entries were verified. This is integrity/preservation evidence, not completion of deployment validation.
- **ESPset spectral analysis:** separate pump-held-out spectral classification covers 5,737 spectra from 11 pumps. Engineered-feature XGBoost AUPRC is 0.8617 (95% pump-cluster bootstrap CI 0.8012–0.9165). This is frequency-domain classification, not temporal RUL; provenance/licensing and independent local validation remain open.
- **Deployment evidence:** host-only CPU benchmark and neural-only ONNX parity remain as previously reported. ONNX excludes XGBoost; intended edge-device and INT8 performance are not established. Three-seed simulated outage/EWC recovery was mixed.

## 2. Corrected-v7/v7c Colab restoration

The two 24,000-row processed corpora were restored into the Colab repository and independently verified against the established corpus fingerprints and NPZ SHA-256 hashes. Runtime preflight: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA available, NVIDIA Tesla T4. The checkout was on main at `aea509b5677f3ee91b0168ae59d1ead9ab4b641b` with a clean working tree.

## 3. Objective 2 full-scale confirmatory schedule

The dissertation configuration and runner support 14 registered variants × seeds 42–51 = 140 runs per corpus. v7 is the primary corrected corpus; v7c is a separate preprocessing sensitivity corpus. The combined schedule is 280 planned runs. The full launch cell and separate persistent output/checkpoint roots have been prepared.

At this evidence cut-off, the new 8 December launch paths have not been evidenced as launched or completed. Earlier v7 seed-42 feasibility and partial confirmatory records exist in separate Drive folders. They are not complete matrices and must not be merged into the new paths without explicit compatibility checks. No corresponding v7c prior output/checkpoint folder was found in the earlier inventory.

| Workstream | Status |
|---|---|
| Objective A analysis and replay archive | Complete |
| Objective 2 framework implementation/readiness | Implemented; full-scale empirical confirmation pending |
| v7 full-scale matrix | Prepared; 0/140 complete matrix evidenced |
| v7c full-scale matrix | Prepared; 0/140 complete matrix evidenced |
| Objective 3 evidence audit/extraction/archive | Complete as an audit deliverable |
| Objective 4 artifact preservation/checkpoint integrity | Complete as preservation tasks; broader deployment objective partial |
| Nigerian operator-data validation | Not performed |
| Intended edge-device/production validation | Not performed |

## 4. Storage and reproducibility

At preflight, Google Drive had approximately 5.84 GB free and Colab local storage approximately 112.27 GB free. The complete checkpoint footprint for 280 runs has not been measured. Storage is therefore a material risk. No checkpoint pruning/deletion is assumed or authorised. Drive-backed checkpoints improve persistence but do not guarantee recovery from every runtime interruption.

## 5. Thesis reporting boundaries

Do not report planned runs as completed, infer full-scale performance from seed-42 partial records, or claim corrected-v7/v7c superiority before the two 140-run matrices pass the complete audit and inferential-analysis gates. The target domain remains benchmark-derived simulation, not Nigerian operator telemetry. ESPset remains spectral classification, not temporal RUL. Host CPU and neural-only ONNX results do not establish intended edge-device or full-ensemble production readiness. Economic outputs remain scenario analysis, not measured operator savings.

## 6. Canonical evidence locations

- Objective A archive: `results/objective_a_archive_20261207/`
- Objective 3 extraction: `experiments/objective3_evidence_extraction_v1/`
- ESPset LOPO results: `results_pump_only/espset/lopo/`
- Objective 4 raw deployment archive: `docs/objective4/raw_artifacts_20261205/`
- Objective 4 integrity audit: `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`
- Confirmatory audit protocol: `docs/objective2/CONFIRMATORY_MATRIX_AUDIT.md`
- Current execution status: `docs/evidence/EXECUTION_STATUS_20261208.md`
- Objective completion matrix: `docs/OBJECTIVE_COMPLETION_MATRIX.md`
- Thesis evidence index: `docs/evidence/THESIS_EVIDENCE_INDEX.md`

# Thesis evidence index

This index maps dissertation claims to repository evidence and identifies where evidence is absent.

| Thesis area / claim | Implementation or evidence | Status / qualification |
|---|---|---|
| Dataset acquisition and preprocessing | `src/data/loaders.py`, `src/data/corpus.py`, `docs/ALIGNMENT.md` | Dataset-specific modality boundaries apply; raw data are not redistributed |
| Group-aware splitting and leakage controls | Corpus audit JSON and `docs/evidence/CORPUS_AUDIT_REPORT.md` | Split/group/parent-link checks recorded; test split reused in earlier work |
| 3W missing-value correction | `configs/corpus_v7_missing_aware.yaml`, `docs/PREPROCESSING_CORRECTION_20261206.md` | v7 corrects never-observed values; does not solve flat/frozen 3W windows or simulation shortcut |
| Window-centred sensitivity | `configs/corpus_v7_window_centred.yaml` | v7c is sensitivity-only; no model result may be inferred from corpus audit |
| Model architecture and stages | `src/models/`, `src/training/runner.py`, `src/training/variants.py` | Implementation present; dissertation-scale GPU run outstanding |
| Legacy reduced-scale performance | `docs/EVIDENCE_20261205.md`, `experiments/20261205_reduced_report_v1/tables.md` | 140-run exploratory evidence; benchmark-derived simulated target |
| Legacy component contrasts | `experiments/20261206_legacy_group_bootstrap_cmapss_v1/group_bootstrap.json` and W3 counterpart | Legacy only; no transfer to corrected v7 |
| Legacy checkpoint reproduction | `docs/evidence/CHECKPOINT_REPRODUCIBILITY_REPORT.md` | 140/140 reloads; archive lacks durable public storage |
| Corrected v7/v7c confirmatory results | No complete committed result package | Outstanding; no corrected performance claim |
| Explainability / TreeSHAP | `src/evaluation/explain.py` | Implementation path exists; completed final-model artifact not verified |
| Deployment / ONNX / API | `scripts/deployment_evaluation.py`, `src/serving/app.py`, `docs/objective4/deployment_evaluation_report.md` | Host-only evidence; corrected-model and edge-device evaluation outstanding |
| ESPset | `docs/ALIGNMENT.md`, `docs/evidence/ESPSET_SPECTRAL_READINESS_REPORT.md` | Spectral classification only; raw dataset not verified |
| Nigerian field validation | Protocol and external-dependency documentation | Not performed; requires ethics approval and operator data |
| Economic analysis | `src/evaluation/economic.py`, `docs/ALIGNMENT.md` | Scenario assumptions; dissertation Table 4.9a/4.9b inconsistency needs correction |

## Claim-to-table rules

- Every reported value must point to a committed machine-readable result file, configuration, corpus fingerprint and analysis script.
- Mark results as legacy reduced-scale, corrected confirmatory, simulated, host-measured, projected or field-observed.
- Keep CMAPSS RUL separate from 3W event classification, AI4I static classification and ESPset spectral classification.
- Never cite a local-only JSON as though a clean repository checkout can reproduce it.
- Replace any thesis statement that implies Kinetics-400 initialisation: repository alignment says Kinetics-400 is not used; industrial self-supervised source pretraining is the implemented path.
- Do not claim GRL/SimCLR benefits without corrected single-factor evidence.

### Objective 4 — raw deployment artifacts

Archived deployment evidence:
- `docs/objective4/raw_artifacts_20261205/deployment.json`
- `docs/objective4/raw_artifacts_20261205/cpu_deployment_benchmark.json`
- `docs/objective4/raw_artifacts_20261205/mac_cpu_experiment.yaml`
- `docs/objective4/raw_artifacts_20261205/PROVENANCE.txt`
- `docs/objective4/raw_artifacts_20261205/SHA256SUMS.txt`

The archive checksum verification passed. Refer to `docs/objective4/deployment_evaluation_report.md` for interpretation and limitations. This is evidence preservation, not full Objective 4 validation.

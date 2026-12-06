# Full dissertation-scale run: runbook

**Execution status: not run.** No corrected dissertation-scale v7/v7c GPU matrix is currently evidenced in the repository. The reduced CPU ablation and checkpoint-reload exercise are separate legacy evidence; neither substitutes for corrected full-scale runs.

## Canonical execution procedure

Use [docs/evidence/COLAB_EXECUTION_GUIDE.md](evidence/COLAB_EXECUTION_GUIDE.md) as the step-by-step cloud/Colab procedure. It specifies:

- current `main` checkout and environment provenance;
- corrected v7 and v7c corpus preparation and required fingerprints;
- a reduced-profile GPU smoke test explicitly not counted as confirmatory evidence;
- the full 12-layer, d_model=192 dissertation configuration;
- separate 14-variant × 10-seed (140-run) v7 primary and v7c sensitivity matrices;
- resumable execution, paired/group-bootstrap analysis and archival requirements.

## Fixed scientific protocol

- Primary preprocessing: v7 missing-aware 3W handling; expected corpus fingerprint `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- Sensitivity preprocessing: v7c missing-aware plus window-centred 3W; expected corpus fingerprint `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.
- Architecture/training schedule: `configs/dissertation_full.yaml`, merged over `configs/nadip.yaml`; 12 layers, d_model 192, stages 50 / 100 / 50 / 20 epochs.
- Seeds: 42–51.
- Variants: the 14 predeclared variants in `scripts/run_experiment.py`.
- Keep v7 and v7c in separate corpus, checkpoint and output directories. Never pool their run records.

## Completion gate

A protocol is not complete until all 140 expected variant/seed records have terminal, reviewed statuses; failed and not-applicable runs are explained; checkpoint hashes and reloads are verified; matched-seed and group-bootstrap analyses are generated; and the complete provenance/results archive is stored durably. Missing records must remain missing—not silently dropped from aggregates.

The full-scale runner's non-zero exit on failed/not-run records is intentional. A passing CI suite establishes software checks only, not scientific results. Benchmark-derived target windows are simulated and must not be described as Nigerian field validation.

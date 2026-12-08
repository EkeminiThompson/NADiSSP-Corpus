# Full dissertation-scale run: runbook

**Execution status (6 December 2026): feasibility pilot passed; confirmatory matrices pending.** One `full_nadip` run (seed 42) completed using the full dissertation configuration on a Colab NVIDIA T4 without an out-of-memory failure. It took approximately 55 minutes 53 seconds. This is a feasibility result only: it is not the 14-variant × 10-seed v7 primary matrix and must not be counted as its first record. Its manifest was created for the one-variant/one-seed pilot.

## Verified environment and software state

- Repository main includes PR #34 merge commit `aa10be7f79914ac9f2e9fc793f38b22428a0e140`.
- Corrected software suite: 187 tests passed on the PR head before merge.
- Colab GPU feasibility: NVIDIA Tesla T4, 15.64 GB reported GPU memory; full-config `full_nadip`, seed 42 completed.
- Stage 1: 50/50 epochs; stage 2: 100/100; stage 3 early-stopped at epoch 26; stage 4 completed.
- Reduced GPU smoke test also passed. Neither smoke nor feasibility pilot is confirmatory evidence.

## Canonical protocol

Use [docs/evidence/COLAB_EXECUTION_GUIDE.md](evidence/COLAB_EXECUTION_GUIDE.md) for the full procedure.

- Primary corpus: v7, fingerprint `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- Sensitivity corpus: v7c, fingerprint `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.
- Full model: `configs/dissertation_full.yaml`; 12 layers, d_model 192, stage schedules 50 / 100 / 50 / 20 epochs.
- Seeds: 42–51.
- Variants: the 14 predeclared variants in `scripts/run_experiment.py`.
- Planned programme: 140 v7 primary runs plus 140 separate v7c sensitivity runs.

## Required separation of outputs

Do not reuse the feasibility-pilot directories for the full matrix. The pilot manifest contains only `full_nadip` and seed 42. Start the confirmatory matrix in a fresh output directory and a fresh checkpoint directory, with all 14 variants and seeds 42–51 in the initial command. Keep v7c in its own corpus, output, checkpoint and manifest paths.

## v7 primary matrix

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7 \
  --set data.w3_missing_policy=train_mean \
  --output-dir /persistent/nadip_v7_confirmatory_20261206 \
  --checkpoint-dir /persistent/nadip_v7_confirmatory_checkpoints_20261206 \
  --seeds 42 43 44 45 46 47 48 49 50 51
```

## v7c sensitivity matrix

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7c \
  --set data.w3_missing_policy=train_mean \
  --set data.w3_representation=window_centred \
  --output-dir /persistent/nadip_v7c_sensitivity_20261206 \
  --checkpoint-dir /persistent/nadip_v7c_sensitivity_checkpoints_20261206 \
  --seeds 42 43 44 45 46 47 48 49 50 51
```

Use persistent storage. Resume each matrix with the exact same config, seed list and paths. Inspect with `--status-only`; aggregate only after all planned records have terminal statuses. Do not combine matrices or silently omit failures.

## Completion gate

A matrix is complete only when all 140 expected variant/seed records have reviewed terminal statuses; failures and not-applicable runs are explained; checkpoint hashes and reloads are verified; matched-seed contrasts and test-group bootstrap analyses are generated; per-dataset results and limitations are reported; and manifests, environment metadata, logs and checksums are archived durably.

The benchmark-derived target domain is simulated. It is not Nigerian operator telemetry or field validation. A passing test suite and a successful single-run feasibility pilot do not establish model superiority or completion of the dissertation objectives.


## Resource-constrained status update — 8 December 2026

The reduced-scale Objective 2 evaluation is closed: 14 variants × ten common seeds (42–51), 140 run records, one shared corpus fingerprint and one shared experiment fingerprint; the run-record/metric audit passed. See [Objective 2 reduced-scale close-out](OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md).

The full-dissertation-scale corrected-v7 and corrected-v7c matrices were **not completed**. The planned 140 + 140 runs are deferred because funding and available compute/persistent storage are insufficient. This is a documented research limitation, not a successful full-scale result. Do not launch another full campaign under the current resource constraint and do not fill unexecuted cells with projected metrics.

The original run commands and completion gate below are retained as a future protocol if funding becomes available. They are not current instructions to resume training. The existing reduced-scale findings remain exploratory and cannot be relabelled as full-configuration confirmation.

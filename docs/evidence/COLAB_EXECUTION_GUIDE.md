# Cloud / Colab execution guide for corrected confirmatory experiments

**Execution status (6 December 2026):** environment and CUDA feasibility checks passed. A reduced GPU smoke test passed. One full-configuration `full_nadip` seed-42 run completed on an NVIDIA Tesla T4 without OOM. The 140-run v7 primary matrix and separate 140-run v7c sensitivity matrix remain to be executed and audited. This guide is a procedure, not evidence that those matrices are complete.

## 1. Start from reviewed repository state

```bash
git clone https://github.com/EkeminiThompson/NADiSSP-Corpus.git
cd NADiSSP-Corpus
git checkout main
git rev-parse HEAD
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

The reviewed main merge commit for the device-handling correction is `aa10be7f79914ac9f2e9fc793f38b22428a0e140`. Record the exact checkout and runtime environment before training:

```bash
mkdir -p /persistent/nadip_provenance
git rev-parse HEAD > /persistent/nadip_provenance/git_commit.txt
python --version > /persistent/nadip_provenance/python.txt
python -m pip freeze > /persistent/nadip_provenance/pip_freeze.txt
nvidia-smi > /persistent/nadip_provenance/nvidia_smi.txt
```

Mount Drive or cloud object storage before creating corpora, checkpoints or results. Do not rely on ephemeral notebook disk. Do not commit raw data, processed arrays, checkpoints or experiment outputs.

## 2. Corrected corpus fingerprints

The corrected corpora have already been built and cross-audited. If rebuilding, the expected fingerprints are:

- v7 primary: `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- v7c sensitivity: `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.

v7 uses missing-aware 3W handling. v7c additionally uses window-centred 3W representation. Keep them separate. See [preprocessing correction](../PREPROCESSING_CORRECTION_20261206.md).

## 3. Reduced GPU smoke test (not confirmatory)

The reduced smoke test was run and passed on the Colab T4. It is only an execution-plumbing check:

```bash
python scripts/run_experiment.py \
  --config configs/corpus_v7_missing_aware.yaml \
  --processed-dir data/processed_v7 \
  --output-dir /persistent/nadip_smoke_v7 \
  --checkpoint-dir /persistent/nadip_smoke_v7_checkpoints \
  --seeds 42 --variants full_nadip source_only_transformer
```

## 4. Full-configuration feasibility pilot (completed; do not count as confirmatory)

One `full_nadip`, seed 42 run using `configs/dissertation_full.yaml` completed on a Tesla T4. It completed stage 1 (50 epochs), stage 2 (100 epochs), stage 3 (early stop at epoch 26) and stage 4, in approximately 3,353 seconds. There was no OOM. The pilot output manifest contains only that one variant and seed. Preserve it as a separate feasibility artifact; do not resume the full matrix in that directory.

## 5. Launch the v7 primary matrix in a fresh directory

The planned primary matrix is 14 variants × 10 seeds (42–51) = 140 runs. Start with all variants and all seeds in the first invocation so that the manifest describes the intended matrix.

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7 \
  --set data.w3_missing_policy=train_mean \
  --output-dir /persistent/nadip_v7_confirmatory_20261206 \
  --checkpoint-dir /persistent/nadip_v7_confirmatory_checkpoints_20261206 \
  --seeds 42 43 44 45 46 47 48 49 50 51
```

## 6. Launch the v7c sensitivity matrix separately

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

Do not mix v7 and v7c records, checkpoints or manifests. Keep each matrix on persistent storage. Resume by rerunning the exact same command with the same configuration, seeds and paths. Use `--status-only` to inspect progress and `--retry-failed` to retry failed jobs while retaining their failure records.

## 7. Statistical analysis and archival

Only after all 140 expected records for a matrix have reviewed terminal statuses:

- inspect and explain every failed or not-applicable record;
- verify checkpoint hashes and reload checkpoints without retraining;
- generate matched-seed contrasts and Holm-adjusted p-values;
- run paired group-cluster bootstrap on held-out test assets/wells;
- report results separately by dataset and domain;
- retain diagnostics for 3W within-window variability and simulated-target shortcuts;
- preserve manifests, environment metadata, commit SHA, logs, retry history and checksums;
- copy checkpoints and result archives to durable storage and verify copied hashes.

## 8. Research-integrity constraints

- Simulated target windows are not Nigerian field telemetry or operator validation.
- v7 is primary; v7c is sensitivity analysis.
- Legacy reduced-scale results and the one-run full-config feasibility pilot are not substitutes for confirmatory matrices.
- Do not report RUL for 3W, AI4I or ESPset without valid RUL labels.
- A green test suite verifies software behaviour, not model performance or research hypotheses.
- Report null and negative findings; do not hand-enter or infer missing metrics.

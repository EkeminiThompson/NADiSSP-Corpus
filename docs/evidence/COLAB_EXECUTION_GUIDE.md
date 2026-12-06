# Cloud / Colab execution guide for corrected confirmatory experiments

**Execution status: pending.** This guide is an execution procedure, not evidence that the corrected experiments have run. Use a CUDA-enabled runtime with persistent storage. The local Mac CPU environment is suitable for code inspection and small diagnostics, not the dissertation-scale matrix.

## 1. Start from the reviewed repository state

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

Install a CUDA-compatible PyTorch build only if the pinned requirements do not match the selected Colab/runtime CUDA stack. Record the exact environment before training:

```bash
mkdir -p /persistent/nadip_provenance
git rev-parse HEAD > /persistent/nadip_provenance/git_commit.txt
python --version > /persistent/nadip_provenance/python.txt
python -m pip freeze > /persistent/nadip_provenance/pip_freeze.txt
nvidia-smi > /persistent/nadip_provenance/nvidia_smi.txt
```

Mount persistent Drive or cloud object storage before creating corpora, checkpoints or results. Do not rely on ephemeral notebook disk. Keep licensed raw datasets in access-controlled storage; do not commit restricted raw data.

## 2. Prepare the two corrected corpora

Use the full dissertation configuration as the base. The v7 and v7c preprocessing options are explicit CLI overrides so the corpus fingerprint is reproducible.

### v7 primary corpus: missing-aware 3W handling

```bash
python scripts/prepare_corpus.py \
  --config configs/dissertation_full.yaml \
  --set paths.processed_dir=data/processed_v7 \
  --set data.w3_missing_policy=train_mean
```

Expected corpus fingerprint:

`d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`

### v7c sensitivity corpus: missing-aware plus window-centred 3W

```bash
python scripts/prepare_corpus.py \
  --config configs/dissertation_full.yaml \
  --set paths.processed_dir=data/processed_v7c \
  --set data.w3_missing_policy=train_mean \
  --set data.w3_representation=window_centred
```

Expected corpus fingerprint:

`1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`

Verify both fingerprints before training; stop if either differs:

```bash
python - <<'PY'
from src.data import load_corpus
from src.data.fingerprint import corpus_fingerprint

expected = {
    "data/processed_v7": "d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f",
    "data/processed_v7c": "1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb",
}
for path, wanted in expected.items():
    raw = load_corpus(path)
    actual = corpus_fingerprint(raw["corpus"], raw["meta"])
    print(path, actual, "OK" if actual == wanted else "MISMATCH")
    if actual != wanted:
        raise SystemExit(f"Fingerprint mismatch for {path}")
PY
```

Keep the legacy corpus fingerprint separate: `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`. Do not substitute it for v7/v7c.

## 3. GPU smoke test (not a confirmatory run)

Before launching the full schedule, run one reduced-profile seed and two variants. This tests the CUDA execution path and persistent checkpoint writing; it does not count toward the 140-run v7 or v7c matrices.

```bash
python scripts/run_experiment.py \
  --config configs/corpus_v7_missing_aware.yaml \
  --processed-dir data/processed_v7 \
  --output-dir /persistent/nadip_smoke_v7 \
  --checkpoint-dir /persistent/nadip_smoke_v7_checkpoints \
  --seeds 42 --variants full_nadip source_only_transformer
```

Confirm CUDA is available in the runtime, checkpoints are written to persistent storage, and a restart reuses completed records rather than silently retraining. If this smoke test fails, diagnose it before the full matrix.

## 4. Run the dissertation-scale v7 primary matrix

The full protocol is 14 variants × 10 seeds (42–51) = 140 planned runs. The full architecture and training schedule are defined in `configs/dissertation_full.yaml` (12 layers, d_model 192; stages 50 / 100 / 50 / 20 epochs). The `configs/corpus_v7_missing_aware.yaml` file is a reduced-scale CPU profile and must not be used for dissertation-scale confirmatory results.

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7 \
  --set data.w3_missing_policy=train_mean \
  --output-dir /persistent/nadip_v7_full_20261206 \
  --checkpoint-dir /persistent/nadip_v7_full_checkpoints \
  --seeds 42 43 44 45 46 47 48 49 50 51
```

The runner's default variant list contains the 14 predeclared variants. To run a deliberate shard, use `--shard i/n` with distinct offsets and the same immutable output/checkpoint directories. Ensure the manifest has been created before starting additional workers; do not allow two workers to write the initial manifest simultaneously. After all shards finish, aggregate once:

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7 \
  --set data.w3_missing_policy=train_mean \
  --output-dir /persistent/nadip_v7_full_20261206 \
  --checkpoint-dir /persistent/nadip_v7_full_checkpoints \
  --seeds 42 43 44 45 46 47 48 49 50 51 \
  --aggregate-only
```

Resume by rerunning the exact same command and directories. The runner checks the experiment/corpus fingerprint and refuses to reuse records from a different protocol. Use `--status-only` to inspect progress and `--retry-failed` to retry failed jobs while retaining their previous failure records. Never delete failure records to make a matrix appear complete.

## 5. Run the v7c sensitivity matrix separately

v7c is a separate 140-run sensitivity programme. Do not mix its outputs, checkpoints or manifest with v7.

```bash
python scripts/run_experiment.py \
  --config configs/dissertation_full.yaml \
  --processed-dir data/processed_v7c \
  --set data.w3_missing_policy=train_mean \
  --set data.w3_representation=window_centred \
  --output-dir /persistent/nadip_v7c_full_20261206 \
  --checkpoint-dir /persistent/nadip_v7c_full_checkpoints \
  --seeds 42 43 44 45 46 47 48 49 50 51
```

If sharding is used, run the final `--aggregate-only` command with the same config, overrides, seeds and paths.

## 6. Statistical analysis and archival

Only after every planned seed/variant has a verified terminal status:

- verify all 140 expected records for the relevant protocol and inspect every failure/not-applicable status;
- validate checkpoint hashes and reload checkpoints without retraining;
- generate matched-seed contrasts and Holm-adjusted p-values from the saved per-seed predictions;
- run paired group-cluster bootstrap on the held-out test assets/wells;
- report results per dataset and domain, not only pooled;
- retain the 3W shortcut diagnostics and explicitly qualify simulated-target findings;
- run explainability and deployment evaluation only against the final, verified checkpoints;
- preserve manifests, environment metadata, commit SHA, logs, retry history and SHA256SUMS;
- copy checkpoints and result archives to durable storage and verify the copied hashes.

Do not report an aggregate as complete while any expected seed/variant is missing or failed. The runner's exit status is non-zero when failed or not-run records remain.

## 7. Research-integrity constraints

- Simulated target-domain windows are not Nigerian field telemetry or operator validation.
- The corrected v7 matrix is the primary analysis; v7c is sensitivity analysis.
- Legacy reduced-scale results remain exploratory and must not be relabelled as full-scale confirmatory evidence.
- Do not report RUL for 3W, AI4I or ESPset where valid RUL labels are absent.
- A green CI suite verifies software behaviour, not model performance or research hypotheses.
- Record negative and null findings; do not replace them with simulated or hand-entered metrics.

# Cloud / Colab execution guide for corrected confirmatory experiments

## Purpose

The local Mac CPU environment is suitable for code inspection, smoke tests and small diagnostics, not the full dissertation-scale matrix. Use a CUDA-enabled cloud runtime with persistent storage for long runs. This guide does not claim that the runs have already been executed.

## 1. Prepare persistent storage

- Use a GPU runtime with sufficient VRAM and disk for the corpus, checkpoints and result directories.
- Mount persistent Drive or cloud object storage before training. Do not rely on ephemeral notebook disk.
- Record GPU model, driver, CUDA, Python, PyTorch, package lock, repository commit and runtime start/end times.
- Keep raw datasets in storage with access controls; do not commit restricted raw data.

## 2. Clone and verify

```bash
git clone https://github.com/EkeminiThompson/NADiSSP-Corpus.git
cd NADiSSP-Corpus
git checkout docs/evidence-completion-20261206
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Install a CUDA-compatible PyTorch build matching the runtime only if the repository requirements do not already select it. Save `pip freeze`, `nvidia-smi` and `git rev-parse HEAD` to the experiment provenance directory.

## 3. Prepare and fingerprint corrected corpus

Use licensed source files and the repository's documented raw-data layout. Build the corrected primary corpus with `configs/corpus_v7_missing_aware.yaml` and verify the exact recorded fingerprint:

`d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.

Build the sensitivity corpus with `configs/corpus_v7_window_centred.yaml` and verify:

`1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.

Do not continue if a fingerprint differs. Keep the legacy fingerprint separate: `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`.

## 4. GPU smoke test before full execution

Run a single-seed, two-variant smoke test into a disposable directory using the corrected config and verified corpus. Confirm CUDA is actually used, checkpoints are written to persistent storage, and a restart resumes rather than silently retraining. Do not count the smoke test as one of the predeclared confirmatory runs.

## 5. Full corrected matrix

The full confirmatory schedule is 14 variants × 10 seeds (42–51) for v7; run v7c separately as a sensitivity programme. The current v7 YAML files are explicitly reduced-scale CPU profiles, not the dissertation-scale protocol. For dissertation-scale training, use the dissertation-full config and ensure the v7/v7c preprocessing settings are applied without changing architecture or schedule inadvertently. Freeze a single protocol before launch.

Example reduced-profile smoke / pilot command (verify the CLI against current help):

```bash
python scripts/run_experiment.py \
  --config configs/corpus_v7_missing_aware.yaml \
  --seeds 42 --variants full_nadip source_only_transformer \
  --processed-dir data/processed_v7 \
  --output-dir /persistent/smoke_v7 \
  --checkpoint-dir /persistent/smoke_v7_ckpt
```

For the full matrix, use the approved dissertation-scale configuration and the documented runner's resumable invocation. Keep one immutable output directory per protocol/fingerprint. Do not mix v7 and v7c records.

## 6. Analysis and archival

After every run is complete:
- verify seed completion and all status fields;
- validate checkpoint hashes and reload without retraining;
- generate paired seed-level statistics and Holm-adjusted contrasts;
- run group-cluster bootstrap on engines/wells;
- run per-dataset metrics and 3W shortcut diagnostics;
- run explainability and deployment evaluation against the final checkpoint;
- write manifests, environment metadata, stdout/stderr logs and SHA256SUMS;
- copy checkpoints and result archives to durable storage.

## 7. Research-integrity checks

Never substitute simulated metrics for executed results. Preserve failures and retry history. Never claim field validation from benchmark-derived target views. Do not report RUL on 3W, AI4I or ESPset. A passing CI suite is not an experimental result.

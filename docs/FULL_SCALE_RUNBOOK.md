# Full dissertation-scale run: runbook

**Status: not run.** No GPU was available to the 5 December 2026 execution session, and the CPU estimate in
`experiments/20261205_full_scale_cost_estimate/` makes a CPU run impractical. Nothing under
`experiments/` is a full-scale result.

## What it runs
`configs/dissertation_full.yaml`: 12 layers, d_model 192, schedules 50 / 100 / 50 / 20, seeds 42–51, the same
corpus, split, threshold protocol and variant list as the reduced ablation. The GPU code path has **not** been
exercised; run the smoke step below first.

## Steps (on a CUDA machine)

```bash
git clone https://github.com/EkeminiThompson/NADiSSP-Corpus && cd NADiSSP-Corpus
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # CUDA build of torch
python -m pytest -q

# corpus: CMAPSS text files in data/raw/CMAPSS, the petrobras/3W repository in data/raw/3W
python scripts/prepare_corpus.py --set paths.processed_dir=data/processed_candidate_v5
# the recorded fingerprint must be b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d

# GPU smoke run (uncommitted-code guard stays on; results go to a throwaway directory)
python scripts/run_experiment.py --config configs/reduced_cpu_ablation.yaml \
  --processed-dir data/processed_candidate_v5 --seeds 42 --variants full_nadip source_only_transformer \
  --output-dir /tmp/gpu_smoke --checkpoint-dir /tmp/gpu_smoke_ckpt

# measure this GPU before committing to the full run
python scripts/estimate_full_scale_cost.py --config configs/dissertation_full.yaml \
  --processed-dir data/processed_candidate_v5 --output experiments/cost_estimate_gpu.json

# headline pair first, then everything (same output directory: completed runs are skipped)
ARGS="--config configs/dissertation_full.yaml --processed-dir data/processed_candidate_v5 \
  --output-dir experiments/<date>_full_scale_v1 --checkpoint-dir /persistent/ckpt_full_v1"
python scripts/run_experiment.py $ARGS --variants full_nadip source_only_transformer
python scripts/run_experiment.py $ARGS
```

The manifest records the variant list of the first invocation; `aggregate.json` and `seed_completion.json`
cover the variants of the most recent one, so finish with the full command.

## Resuming
Rerun the same command. Stages 1–3 resume at the last finished epoch; stage 4 and 5 rerun from the stage-3
checkpoint. Checkpoints carry SHA-256 sidecars and run identity and are refused if they do not match.
`--status-only` lists progress; `--retry-failed` retries failed runs and keeps the earlier failure record.
Keep the checkpoint directory on persistent storage (cloud notebooks lose local disk).

## After it finishes
```bash
python scripts/run_objective1_diagnostics.py $COMMON --output-dir experiments/<date>_objective1_full_v1 \
  --experiment-dir experiments/<date>_full_scale_v1 --checkpoint-dir /persistent/ckpt_full_v1
python scripts/analyse_group_bootstrap.py --experiment-dir experiments/<date>_full_scale_v1 \
  --processed-dir data/processed_candidate_v5 --output-dir experiments/<date>_full_scale_bootstrap_v1
python scripts/make_experiment_report.py --experiment-dir experiments/<date>_full_scale_v1 \
  --diagnostics-dir experiments/<date>_objective1_full_v1 --output-dir experiments/<date>_full_scale_report_v1 \
  --label "FULL dissertation-scale protocol"
```
(`$COMMON` = `--config configs/dissertation_full.yaml --processed-dir data/processed_candidate_v5`.)
Archive checkpoints as a release asset or external storage; their hashes are already in each run record.

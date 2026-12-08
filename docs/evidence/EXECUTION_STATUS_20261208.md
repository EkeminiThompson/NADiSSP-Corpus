# Corrected-v7/v7c execution status — 8 December 2026

**Status: corpora restored and integrity-verified; full confirmatory execution prepared but not yet evidenced as launched or completed.**

## Runtime and repository

- Colab checkout: `/content/NADiSSP-Corpus`; branch `main`; HEAD at preflight `aea509b5677f3ee91b0168ae59d1ead9ab4b641b`; working tree clean.
- Python 3.13.16; PyTorch 2.14.1+cu130; CUDA available; NVIDIA Tesla T4; approximately 14.56 GB reported GPU memory.
- Colab local disk: approximately 112.27 GB free. Google Drive: approximately 5.84 GB free at preflight. These are point-in-time observations, not storage guarantees.

## Restored corpora

Both corrected corpora were restored under `data/processed_v7` and `data/processed_v7c`. Independent checks matched the previous corpus audit:

| Corpus | Rows | Corpus fingerprint | NPZ SHA-256 |
|---|---:|---|---|
| v7 primary | 24,000 | `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | `895502eb92d1b3a4396a97623b7243a7f2b8d5c14688c682ce53b7641ea04bb0` |
| v7c sensitivity | 24,000 | `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | `7c74e38bf11239249e8d21a54b351a6cc14de8b5d698a1e3c50fcf3f46809e20` |

Do not regenerate or modify these corpora during confirmatory execution.

## Confirmatory design

The dissertation configuration is `configs/dissertation_full.yaml`. The matrix includes 14 variants:

- `full_nadip`
- `no_grl`
- `no_simclr`
- `no_weibull`
- `no_xgb`
- `no_pretrain`
- `no_3w_espset`
- `grl_only`
- `simclr_only`
- `grl_weibull`
- `source_pretrained_transformer`
- `source_only_transformer`
- `source_only_xgboost`
- `source_only_lstm`

Seeds are 42–51. This is 140 runs per corpus and 280 planned runs total. The runner writes per-run records, held-out predictions, manifests, completion ledgers, aggregates and checksums; it reuses only completed records with matching experiment fingerprints and refuses incompatible records.

## New planned persistent paths

| Corpus | Outputs | Checkpoints |
|---|---|---|
| v7 | `NADiSSP-Corpus/experiments/nadip_v7_confirmatory_full_20261208` | `NADiSSP-Corpus/checkpoints/nadip_v7_confirmatory_full_20261208` |
| v7c | `NADiSSP-Corpus/experiments/nadip_v7c_confirmatory_full_20261208` | `NADiSSP-Corpus/checkpoints/nadip_v7c_confirmatory_full_20261208` |

Logs are planned under `NADiSSP-Corpus/logs/confirmatory_20261208`. These are planned paths, not evidence that training has started.

## Existing partial outputs — preserve

The previous Drive inventory found:
- A v7 full-config feasibility folder with `full_nadip`, seed 42, prediction and aggregate/completion metadata. This is one run, not a matrix.
- A separate v7 confirmatory partial folder with seed-42 records/predictions for `full_nadip`, `no_grl` and `no_simclr`, without a complete aggregate or seed-completion ledger.
- Its checkpoint directory also contained partial `no_weibull` material, which does not match the three experiment records and requires inspection before any reuse.
- No corresponding v7c full/confirmatory output or checkpoint folders were found.

Do not copy or merge old records into the new paths until the config, experiment fingerprint, corpus fingerprint, prediction artifacts and checkpoint hashes are explicitly audited. Preserve the original partial folders.

## Current execution status

| Programme | Planned | Complete matrix evidenced |
|---|---:|---:|
| v7 primary | 140 | 0/140 |
| v7c sensitivity | 140 | 0/140 |
| Total | 280 | 0/280 |

This does not mean no earlier runs exist; seed-42 partial outputs do exist. It means neither corpus has a complete 140-run confirmatory matrix. The launch cell has been provided, but no execution log for the new paths has been reported at this evidence cut-off.

## Completion gate

For each corpus, require:
1. All 140 expected variant/seed records with terminal status `ok`.
2. Correct corpus and experiment fingerprints on every record.
3. All 140 held-out prediction files readable and aligned.
4. Completion ledger consistent with individual records.
5. Every referenced checkpoint present, with matching SHA-256/size and successful reload checks.
6. Aggregates and matched-seed comparisons regenerated from audited records.
7. Pre-specified multiplicity-adjusted and paired group-bootstrap analyses completed.
8. Config, environment, logs, manifests, checksums and provenance archived.

Only then may the corrected full-scale matrix be reported as complete.

## Scientific and storage boundaries

- Target conditions remain benchmark-derived simulations, not Nigerian operator telemetry.
- The historical reduced-scale 140-run audit is separate from this corrected full-scale 280-run programme.
- Drive free space was approximately 5.84 GB at preflight; the 280-run checkpoint footprint has not been measured. Storage is a material risk. This record does not authorise deleting or pruning any checkpoint.
- Drive-backed files improve persistence but do not guarantee seamless recovery from every Colab interruption.

**Conclusion:** corpus restoration and integrity verification are complete; full confirmatory execution is prepared; empirical completion remains pending.


## Subsequent Objective 2 close-out update — 8 December 2026

After the execution-preparation snapshot above, the existing reduced-scale experiment records were audited in Colab. This is a separate experiment directory and must not be confused with the new corrected-v7 full-scale paths.

- Reduced-scale directory: `experiments/20261205_reduced_cpu_ablation_v1/`
- Run records discovered: 140
- Variants: 14/14
- Common seeds: 42–51
- Matched records: 140/140
- Corpus fingerprint: `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`
- Experiment fingerprint: `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`
- Run-record/metric audit: PASS

The audit generated `objective2_run_manifest.csv`, `objective2_metrics_by_run.csv`, `objective2_metrics_summary.csv`, `objective2_evidence_summary.json` and `OBJECTIVE2_REDUCED_SCALE_EVALUATION.md` in the Colab runtime. The generated files are not presumed committed merely because they existed in Colab; durable archival must be checked.

**Updated decision:** Objective 2's reduced-scale empirical evaluation is complete. The corrected-v7 and corrected-v7c full-dissertation-scale matrices (140 each; 280 total) remain not completed and are deferred due to funding/compute/storage constraints. This later audit does not change the earlier 0/140 status for the new v7 full-scale output directory or establish a v7c full-scale run. The full-scale matrices are a future extension, not a current training instruction.


## Original Google Drive workspace inventory — 8 December 2026

The original workspace at `/content/drive/MyDrive/NADiSSP-Corpus` was inspected separately from the temporary GitHub clone. The following inventory was observed:

| Drive path | Observed contents | Interpretation |
|---|---|---|
| `experiments/nadip_v7_confirmatory_20261206/` | Manifest; three seed-42 run JSON files and matching compressed predictions (`full_nadip`, `no_grl`, `no_simclr`) | Partial v7 confirmatory evidence only; not a complete matrix |
| `experiments/nadip_v7_full_20261206/` | Manifest; one `full_nadip` seed-42 run/prediction; `seed_completion.json` | One full-config feasibility run, not a matrix |
| `experiments/nadip_v7_reduced_20261208/` | Manifest; no seed JSON records found | No completed run record evidenced in this folder at inspection |
| `checkpoints/nadip_v7_confirmatory_20261206/` | 51 files | Partial checkpoint material; do not infer all are complete/reloadable without per-checkpoint audit |
| `checkpoints/nadip_v7_full_20261206/` | 16 files | Partial/full-config seed-42 checkpoint material |
| `checkpoints/nadip_v7_reduced_20261208/` | 3 files | No complete run record evidenced |
| `archives/nadip_corrected_corpora_v7_v7c_20261206.tar.gz` | `data/processed_v7/{corpus_meta.json,corpus.npz}` and `data/processed_v7c/{corpus_meta.json,corpus.npz}` | Corrected corpora are archived; the extracted `data/processed_v7` and `data/processed_v7c` folders were absent in the Drive root at inspection |

The separate historical reduced-scale audit of 140 records was performed in a Colab checkout directory (`experiments/20261205_reduced_cpu_ablation_v1/`) and that directory was **not found in the original Drive workspace** during this inventory. Do not claim its generated audit CSV/JSON files are present in Drive or committed unless separately verified. The reduced-scale audit result remains as reported in the corresponding close-out, but its output-artifact durability must be treated separately from the existence of the Drive seed-42 experiments.

The `false` fields found in run metadata are configuration/provenance values, not a blanket completion flag: `config.data.target_label_in_task_loss: false` means target labels are excluded from task loss; `config.data.use_op_settings: false` means operating settings are disabled; `corpus_meta.datasets.w3.has_rul: false` records that 3W has no RUL ground truth; and `git.dirty: false` indicates a clean working tree. None of these values by itself means an experiment failed or is incomplete.

**Inspection was read-only.** No Drive files were modified, moved, overwritten or deleted. Keep the original Drive archive and partial run folders as provenance; do not merge them into another experiment directory without matching config, experiment/corpus fingerprints, predictions and checkpoint hashes.

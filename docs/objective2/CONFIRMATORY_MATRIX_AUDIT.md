# Corrected v7/v7c confirmatory matrix audit

The repository's experiment runner writes one JSON record per variant/seed, held-out predictions, a manifest, a seed-completion ledger, aggregate statistics and checksums. The audit script verifies these outputs without running or resuming training.

## Run after the matrices have been launched

Use the exact persistent paths used for each matrix:

```bash
python scripts/audit_confirmatory_matrices.py \
  --v7-dir /content/drive/MyDrive/NADiSSP-Corpus/experiments/nadip_v7_confirmatory_full_20261208 \
  --v7c-dir /content/drive/MyDrive/NADiSSP-Corpus/experiments/nadip_v7c_confirmatory_full_20261208 \
  --v7-checkpoints /content/drive/MyDrive/NADiSSP-Corpus/checkpoints/nadip_v7_confirmatory_full_20261208 \
  --v7c-checkpoints /content/drive/MyDrive/NADiSSP-Corpus/checkpoints/nadip_v7c_confirmatory_full_20261208
```

The checkpoint arguments are required for a full integrity verdict. Without them, the script can inspect manifests, records and prediction files, but cannot claim that checkpoint bytes match the recorded hashes.

## What is checked

For each corpus, the script expects the canonical corpus fingerprint, the 14 registered variants and seeds 42–51. It then inspects all 140 expected run-record paths and checks:

- record identity, run status and corpus fingerprint;
- saved held-out prediction gzip JSON, row uniqueness and aligned prediction lengths;
- checkpoint files, SHA-256 hashes and byte sizes when a checkpoint root is supplied;
- agreement between `seed_completion.json` and individual run records.

It writes `latest.json` and `latest.md` under `results/confirmatory_matrix_audit/`.

## Interpretation

A matrix is marked complete only if all 140 runs have status `ok`, every prediction artifact is readable, the completion ledger agrees with the run records, and checkpoint files/hashes are verified. Failed, not-applicable, missing or malformed records keep the matrix incomplete. The script does not retry or modify anything.

The experiment runner already produces matched-seed contrasts and Holm-adjusted comparisons in `aggregate.json`. The existing `scripts/paired_group_bootstrap.py` performs paired group-cluster bootstrap for full NADiP versus source-only Transformer using existing checkpoints. Run inferential analyses only after the relevant matrix is audited complete; do not treat a partial aggregate as confirmatory.

## Canonical design

- v7 primary corpus fingerprint: `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- v7c sensitivity fingerprint: `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.
- 14 variants × seeds 42–51 = 140 runs per matrix.
- v7 and v7c must retain separate output and checkpoint directories.

See [the full-scale runbook](../FULL_SCALE_RUNBOOK.md), [Colab execution guide](../evidence/COLAB_EXECUTION_GUIDE.md), and [asset-adaptation design review](ASSET_ADAPTATION_DESIGN_REVIEW.md).


## 8 December 2026 execution paths and current state

The current Colab launch plan uses separate paths: v7 outputs NADiSSP-Corpus/experiments/nadip_v7_confirmatory_full_20261208, v7 checkpoints NADiSSP-Corpus/checkpoints/nadip_v7_confirmatory_full_20261208, v7c outputs NADiSSP-Corpus/experiments/nadip_v7c_confirmatory_full_20261208, and v7c checkpoints NADiSSP-Corpus/checkpoints/nadip_v7c_confirmatory_full_20261208. The corpora were restored and hash-verified. At this evidence cut-off, the launch cell has been supplied but no execution log for these new paths has been returned. Prior v7 seed-42 pilot/partial outputs exist in different folders; they must not be silently copied into the new matrices. Check experiment fingerprints and checkpoint hashes before considering reuse. The full 140-run-per-corpus audit gate remains unchanged. See ../evidence/EXECUTION_STATUS_20261208.md.

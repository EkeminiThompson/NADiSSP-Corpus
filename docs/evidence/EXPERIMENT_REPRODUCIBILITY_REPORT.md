# Experiment reproducibility report

## Legacy reduced-scale experiment

- Corpus fingerprint: `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`.
- Experiment fingerprint: `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`.
- Matrix: 14 variants × seeds 42–51 = 140 runs.
- Recorded run status: all 140 successful in the reduced-scale legacy run.
- Checkpoint reload/reproduction: 140/140; max absolute difference 0.0 at tolerance 1e-4.
- Archive SHA-256: `8d46cad93034ea4d846ff2193e924170d6fb471d01df5a47d41cac3e0eed4b80`.
- Archive status: not durably hosted; it was handed to the repository owner in parts and the hash was committed.

The reproducibility check reloads the archived checkpoint files through the normal inference/training entry point, checks file hashes, recomputes AUPRC/F1/RUL RMSE and validation threshold, and checks that reload does not modify or retrain checkpoints. It is not a retraining-from-scratch experiment.

## Corrected corpora

| Corpus | Fingerprint | Purpose |
|---|---|---|
| Legacy | `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` | Existing reduced-scale results |
| v7 | `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | Corrected missing-aware primary |
| v7c | `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | Window-centred sensitivity |

The audit reports exact fingerprint agreement and bit-identical CMAPSS features; 13/13 non-feature arrays are identical across the legacy and corrected representations. These are corpus-level checks, not model-run reproducibility.

## Corrected model-run status

The execution ledger supplied for this project reports v7 0/140 and v7c 0/140 complete. This repository snapshot contains no completed corrected-v7/v7c run manifests, aggregate metrics or seed-level result set. Consequently no corrected-model reproduction result can be claimed.

## Reproduction checklist

- Rebuild raw corpus and verify fingerprint before training.
- Record git SHA, config hash, experiment fingerprint, corpus fingerprint and software/hardware versions.
- Use immutable output and checkpoint directories per protocol.
- Persist seed-level JSON, predictions, threshold, failures, logs and checkpoint SHA-256 sidecars.
- On completion, validate every checkpoint hash and reload without retraining.
- Compare recomputed metrics to stored metrics at a predeclared tolerance.
- Archive checkpoints and results in durable storage; test download and clean-environment extraction.
- Keep v7, v7c and legacy outputs separate.

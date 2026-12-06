# Verified execution status — 6 December 2026

This record distinguishes work verified in the current development cycle from work still outstanding. It is not a substitute for the machine-readable run manifests and archived checkpoints.

## Repository and software

- Repository main includes merge commit `aa10be7f79914ac9f2e9fc793f38b22428a0e140` (PR #34), which corrects CPU/CUDA device placement in inference and loss helpers.
- The user reported **187 passed** in the full automated test suite on the corrected PR head.
- A separate CUDA matrix test passed on a Colab NVIDIA Tesla T4; reported allocated GPU memory was 0.13 GB for that test.

## Corrected corpora

- v7 primary fingerprint: `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- v7c sensitivity fingerprint: `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.
- Cross-audit: non-feature arrays identical (13/13); no unintended differing arrays; CMAPSS features identical; the v7c-specific additional array is `w3_level`.
- Group integrity: 1,285 CMAPSS groups and 242 3W groups in the audit; no group crossed splits and no target-parent group/split mismatch was found.
- Scaling was fitted on source-training data only.
- Archived processed corpora and audit archive SHA256: `c9502f8343169a7f692a2947fd7d3a645c9b4636b31a01083878ebb16fb4afcf`.

## GPU execution evidence

### Reduced smoke test

The reduced v7 configuration ran `full_nadip` and `source_only_transformer`, seed 42, on Colab GPU. Both completed; the output aggregate recorded zero incomplete runs. This is a plumbing test only.

### Full-configuration feasibility pilot

One run was executed with `configs/dissertation_full.yaml`, v7 corpus, `full_nadip`, seed 42:

| Stage | Configured | Completed | Runtime |
|---|---:|---:|---:|
| Industrial source pretraining | 50 epochs | 50 | 687.1 s |
| SimCLR contrastive stage | 100 epochs | 100 | 1,563.9 s |
| Joint training | 50 epochs | 26 (early stop) | 1,065.5 s |
| Weibull / survival stage | configured | completed | 6.4 s |
| **Total** | | | **3,353 s (~55m53s)** |

Hardware: NVIDIA Tesla T4, reported GPU memory 15.64 GB. The run completed without OOM. Stage-3 early stopping is a recorded training outcome, not a crash.

**Manifest boundary:** the feasibility pilot manifest was created for only `full_nadip` and seed 42. It is not the full 14-variant × 10-seed matrix. Do not resume the confirmatory programme in the pilot output/checkpoint directories. Start the formal v7 matrix with a fresh output path, fresh checkpoint path and all variants/seeds in the initial command.

## Confirmatory programme status

| Programme | Planned | Verified complete |
|---|---:|---:|
| v7 primary | 14 variants × 10 seeds = 140 | 0/140 evidenced |
| v7c sensitivity | 14 variants × 10 seeds = 140 | 0/140 evidenced |

A matrix must not be called complete until every expected run has a reviewed terminal status, checkpoint hashes/reloads are verified, matched-seed and group-bootstrap analyses are generated, and outputs are archived durably.

## Scientific boundaries

- The target domain is generated from benchmark windows with configured stressors; it is not Nigerian operator telemetry.
- 3W has no RUL ground truth; AI4I and ESPset remain separate static/spectral tasks.
- The older reduced-scale findings remain exploratory and must not be relabelled as corrected full-scale findings.
- The 3W within-window variability issue remains a scientific limitation. v7c is a sensitivity representation, not proof the issue has been resolved.
- No field validation, edge-device measurement or operator-derived economic validation is evidenced here.

## Reproduction and provenance

The full command sequence, persistent-storage requirements and analysis gates are in [COLAB_EXECUTION_GUIDE.md](COLAB_EXECUTION_GUIDE.md). The corrected corpus fingerprints and preprocessing decisions are in [PREPROCESSING_CORRECTION_20261206.md](../PREPROCESSING_CORRECTION_20261206.md).

# Objective 4 checkpoint archive integrity and metadata audit

**Audit date:** 7 December 2026  
**Status:** PASS — archive integrity and ten-seed metadata consistency only  
**Archive commit:** `40d90a5636c35552d70a090b3d8c0c1906919c61`  
**Merged to `main` in:** `cd2816459b7b972f3aacac6647e5680fc996643b`

## 1. Scope

This record closes the checkpoint-archive integrity and provenance-audit task. It does **not** declare Objective 4 as a whole complete.

The archived files are under:

`checkpoints/nadip_mac_cpu_multiseed/full_nadip/`

The committed SHA-256 manifest contains **91 file entries**:
- Configuration `8feca1f4694f1847`: seven files for each of seeds 42–51 (70 entries).
- Configuration `93a3b0c4ba5d6413`: seven files for each of seeds 42–44 (21 entries).

## 2. Integrity verification

The repository owner ran the following from the repository root:

```bash
sha256sum -c checkpoints/nadip_mac_cpu_multiseed/full_nadip/SHA256SUMS.txt
```

**Observed result:** all 91 manifest entries returned `OK`. An earlier failed attempt was caused by running the command from inside the checkpoint subdirectory, which made the manifest's repository-relative paths resolve incorrectly; rerunning from the repository root passed.

## 3. Ten-seed metadata audit

The metadata audit covered configuration `8feca1f4694f1847`, variant `full_nadip`, for seeds **42–51**.

| Field | Verified value |
|---|---|
| Configuration fingerprint | `8feca1f4694f18470b880df0ecd968b47bfc754c5277fe6811b20cb35fc1a45c` |
| Corpus fingerprint | `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` |
| Protocol version | `nadip-hybrid-masked-heterogeneous-v9` |
| Python | `3.11.15` |
| PyTorch | `2.2.2` |
| Configured seed count | `10` |
| Per-run metadata seeds | 42–51 |

For all ten audited metadata files:
- The configuration fingerprint matched the expected value.
- The top-level corpus fingerprint matched `corpus_meta.fingerprint`.
- The corpus fingerprint matched across all ten seeds.
- The metadata seed matched the seed directory (42–51).
- The configured base seed remained 42; this is distinct from each run's recorded seed.

Each audited seed directory contains metadata and stage artifacts for industrial pretraining, SimCLR, joint training, Weibull/RUL and XGBoost, including the stage-1 progress artifact.

**Metadata audit result: PASS (10/10 seeds).**

The second configuration (`93a3b0c4ba5d6413`) is represented by 21 checksum-manifest entries for seeds 42–44. It was included in archive checksum verification but was **not** part of the ten-seed metadata audit above.

## 4. What this PASS establishes

- The 91 files listed in the committed manifest passed the owner's SHA-256 verification from the repository root.
- The ten `8feca1f4694f1847` metadata records have consistent configuration and corpus fingerprints and the expected seed identities.
- The checkpoint archive and its manifest are committed and merged into `main`.

## 5. What this PASS does not establish

This archive audit is not:
- a model-performance evaluation or model-superiority result;
- a checkpoint deserialization/reload audit or independent reproduction of training;
- completion of the corrected v7 primary 140-run matrix or v7c sensitivity 140-run matrix;
- a full Objective 4 robustness/generalisation evaluation;
- target Jetson/Raspberry Pi/production edge-hardware validation;
- Nigerian operator-telemetry validation or field deployment.

The repository's existing Objective 4 limitations remain: packet-loss/outage evidence is reduced-scale; ONNX parity covers only the neural component; XGBoost is not exported; INT8 and intended edge-device latency are unverified; and Nigerian field validation requires governed operator data, approvals and a validation protocol.

## 6. Final disposition

**Checkpoint archive integrity and ten-seed metadata audit: COMPLETE.**  
**Objective 4 overall: PARTIALLY EVIDENCED / NOT FULLY VALIDATED.**

Do not convert this archive-integrity PASS into a claim of predictive superiority, confirmatory full-scale completion, or external field generalisability.

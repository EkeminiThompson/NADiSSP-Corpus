# Consolidated research accomplishments and evidence status

**Evidence cut-off: 8 December 2026 (final reconciliation).** This document is the consolidated index of verified work across the NADiP dissertation repository. It distinguishes completed implementation, exploratory experiments, audit/archival deliverables and outstanding empirical validation. A completed software or evidence-preservation task is not automatically a completed research objective.

## 1. Research framework and reproducibility infrastructure

The repository implements a multi-stage industrial time-series framework comprising source-domain self-supervised pretraining, target-domain contrastive learning, joint domain-adversarial training with gradient reversal, a Weibull-modulated survival/RUL head and an XGBoost component. The experiment infrastructure includes group-aware data partitioning, source-training-only scaling, validation-derived thresholds, variant registration, resumable stage checkpoints, per-seed records, held-out prediction exports, provenance and integrity auditing.

The dissertation-scale architecture/configuration is pinned at 12 Transformer layers, d_model=192 and stage schedules 50/100/50/20 epochs. One full-configuration full_nadip seed-42 feasibility run completed on a Colab NVIDIA T4 in approximately 55m53s without OOM. This was a feasibility pilot, not a confirmatory matrix.

A separate reduced-scale ablation completed 14 variants × 10 seeds (140 runs). The historical experiment used a 2-layer, d_model=64 Transformer and short schedules. Its pooled simulated-target full-NADiP versus source-only Transformer AUPRC was 0.462 versus 0.397 (paired difference +0.065; across-seed 95% CI +0.015 to +0.115); F1 difference +0.050 (CI −0.013 to +0.113); RUL RMSE benefit +5.56 cycles (CI −0.61 to +11.73). Only the pooled AUPRC across-seed interval excluded zero. The pooled benefit depended on 3W: the CMAPSS-only AUPRC difference was +0.027 (CI −0.025 to +0.079), which includes zero. These are exploratory legacy results, not corrected-v7 results; GRL and SimCLR alone did not show a consistent independent benefit.

## 2. Corrected corpus construction and Objective A

Two corrected temporal corpora are fingerprinted and audited:

- v7 primary: `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`.
- v7c sensitivity: `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.

The v7 pathway corrects treatment of never-observed 3W samples during fitting; v7c additionally applies within-window centring as a sensitivity representation. Cross-corpus integrity and group/parent split checks passed for the audited builds.

Objective A domain-shift analysis is complete for both representations. It used all matched groups and 1,999 paired group-label permutations for each dataset/representation:

| Corpus | Dataset | Matched groups | MMD² | p-value | Domain-classifier AUC |
|---|---|---:|---:|---:|---:|
| v7 | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7 | 3W | 151 | 0.0119303753 | 0.0005 | 0.996537 |
| v7c | CMAPSS | 873 | 0.2494066276 | 0.0005 | 1.000000 |
| v7c | 3W | 151 | 0.7633234892 | 0.0005 | 0.994252 |

The p-value 0.0005 is the plus-one resolution floor for 1,999 permutations, not a zero probability. The raw 3W MMD² values should not be compared directly between v7 and v7c because the representations differ. High domain-classifier AUC indicates domain separability, not predictive accuracy or adaptation benefit.

The independent deterministic replay reproduced all four JSON summaries and the feature-shift and raw-missingness CSV outputs exactly. Original/replay outputs, validation report, corpus metadata, script, provenance and SHA-256 checksums are committed under `results/objective_a_archive_20261207/`.

## 3. Objective 3 evidence extraction and claims audit

The independent held-out evidence audit and claims-defensibility deliverable is complete:

- 13/13 expected source files read.
- 11/11 extraction/validation checks passed.
- Historical reduced-scale 140/140 checkpoint reload reproductions.
- 560 metric comparisons with zero differences within tolerance 0.0001.
- Group bootstrap: 1,000 replicates, 307 groups and 2,859 held-out rows.
- Colab test suite on the synced integration branch: 204 passed, 36 warnings.

The committed evidence package is `experiments/objective3_evidence_extraction_v1/`, including the JSON summary, source manifest, extracted metrics CSV, human-readable report and SHA-256 manifest. The two CSVs were merged via PR #44. This closes the evidence-audit/extraction task; it does not complete the wider empirical predictive-performance objective or replace corrected-v7/v7c confirmatory training.

## 4. ESPset: separate spectral fault-diagnosis experiment

The pump-held-out ESPset-derived LOPO analysis is archived in `results_pump_only/espset/lopo/`. It contains 5,737 spectra from 11 pumps and 12,103 frequency bins. Four labels were retained: normal, Misalignment, Rubbing and Unbalance; faulty-sensor labels were excluded.

| Model | AUPRC (95% pump-cluster bootstrap CI) | F1 | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Engineered features + XGBoost | 0.862 [0.801, 0.917] | 0.821 | 0.929 | 0.709 |
| Spectrum + XGBoost | 0.729 [0.612, 0.877] | 0.749 | 0.898 | 0.552 |
| Spectral CNN | 0.284 [0.246, 0.351] | 0.340 | 0.617 | 0.264 |
| Spectral CNN + spectral normalisation | 0.336 [0.232, 0.574] | 0.425 | 0.596 | 0.357 |

The engineered-feature XGBoost result is strongest in this comparison. However, the collection is imbalanced (4,801 normal, 70 Misalignment, 290 Rubbing, 576 Unbalance); Misalignment appears on only two pumps. This is a frequency-domain classification task, not a temporal sequence or RUL experiment. Official-source release/provenance/licence verification and independent Nigerian vibration-spectrum validation remain outstanding.

## 5. Objective 4: robustness, deployment and integrity evidence

### Archived raw evidence and checkpoint integrity

The raw deployment simulation, CPU benchmark output, configuration, provenance and SHA-256 manifest are archived in `docs/objective4/raw_artifacts_20261205/` (PR #42). The checkpoint archive-integrity audit verified 91/91 SHA-256 entries; the ten-seed metadata audit passed for seeds 42–51 with configuration fingerprint `8feca1f4694f1847`. This establishes integrity of the archived files, not completion of deployment validation.

### CPU inference and ONNX parity

The batch-one full NADiP CPU inference benchmark (including XGBoost when enabled) on macOS 10.15.8 x86_64 recorded:

- Mean: 11.7347 ms; p50: 11.6782 ms; p95: 12.7787 ms.
- Throughput: 85.2175 sequences/s.
- Peak process RSS: 433.29 MB.

The separate ONNX measurements cover the Transformer/Weibull neural component only, not the full neural-plus-XGBoost ensemble. For seeds 42–44, neural PyTorch/ONNX output parity was within approximately 10^-7 AUPRC difference. Neural-only ONNX CPU mean latency was 1.379 ms (seed 42), 0.917 ms (seed 43) and 1.010 ms (seed 44). These are host Mac measurements; they do not establish target edge-device or production performance. INT8 measurements are absent.

### Outage/EWC simulation

In the three-seed benchmark-derived outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. Recovery evidence is mixed and does not establish reliable recovery across seeds. The stress conditions are simulated; no Nigerian facility outage or operator telemetry was used.

## 6. Repository integration and software validation

- PR #42: archived Objective 4 raw deployment and CPU artifacts.
- PR #43: clarified Objective 4 partial status and remaining closure criteria.
- PR #44: added Objective 3 file manifest and metrics CSV.
- PR #45: synchronized Objective 3 completion and limitations throughout thesis-facing repository documentation.
- Colab test suite on the Objective 3 integration branch: 204 passed, 36 warnings.
- GitHub Actions completion-audit run 645 completed successfully on its recorded commit.

Test/CI success establishes software behaviour only; it does not establish scientific hypotheses or external validity.

## 7. Objective status at the evidence cut-off

| Objective / workstream | Status | Remaining work |
|---|---|---|
| Objective A: corrected-v7/v7c domain-shift analysis and reproducibility archive | Complete | Continue to disclose 3W within-window variability and simulated-domain limitations |
| Objective 2: framework and reduced-scale empirical evaluation | Complete at reduced scale | 140 audited records across 14 variants and ten common seeds; corrected-v7/v7c full-scale matrices deferred because of funding and compute/storage constraints |
| Objective 2: corrected-v7 primary matrix | Not completed; deferred | 140 full-scale runs not completed; future extension contingent on resources |
| Objective 2: corrected-v7c sensitivity matrix | Not completed; deferred | Separate 140-run full-scale matrix not completed; future extension contingent on resources |
| Objective 3: independent evidence audit/extraction | Complete as an audit deliverable | Corrected full-scale predictive-performance evaluation remains part of broader empirical work |
| Objective 4: robustness, deployment and generalisability | Complete within computational evaluation scope | Three-seed simulation, unseen-group evaluation, host CPU benchmark, neural-only ONNX parity and checkpoint integrity completed; independent operator/field, intended edge-device and production/operational validation remain future work |
| ESPset LOPO spectral classification | Experiment completed and archived | Provenance/licensing audit, class-coverage caveats and independent local validation |
| Nigerian operator-data validation | Not performed | Ethics approval, data-use authorisation, de-identification and representative operator telemetry |
| Edge/production validation | Not performed | Target hardware, power/thermal, sustained load, security and operational workflow evidence |

## 8. Required reporting boundaries

1. The benchmark-derived target domain is simulated, not Nigerian operator telemetry.
2. The legacy 140-run reduced-scale ablation and the 10-seed checkpoint integrity audit are not the corrected-v7/v7c full-scale 280-run programme.
3. Objective A domain separability is not evidence of adaptation benefit or predictive superiority.
4. ESPset is spectral classification, not temporal prognostics or RUL.
5. CPU and ONNX numbers are host-only; neural-only ONNX parity is not full-ensemble parity.
6. The outage/EWC recovery result is mixed across three seeds.
7. No Nigerian facility field validation, edge-device validation or production readiness is claimed.

## 9. Canonical evidence locations

- Objective A archive: `results/objective_a_archive_20261207/`
- Objective 3 extraction: `experiments/objective3_evidence_extraction_v1/`
- ESPset LOPO results: `results_pump_only/espset/lopo/`
- Objective 4 raw deployment archive: `docs/objective4/raw_artifacts_20261205/`
- Objective 4 integrity audit: `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`
- Confirmatory runbook: `docs/FULL_SCALE_RUNBOOK.md`
- Objective completion matrix: `docs/OBJECTIVE_COMPLETION_MATRIX.md`
- Thesis evidence index: `docs/evidence/THESIS_EVIDENCE_INDEX.md`


## 8 December 2026 execution-preparation update

The corrected v7 and v7c corpora were restored in Colab and independently verified against the established 24,000-row corpus fingerprints and NPZ SHA-256 hashes. The preflight runtime was Python 3.13.16, PyTorch 2.14.1+cu130 and an NVIDIA Tesla T4. The full schedule is prepared as 14 variants × seeds 42–51 for each corpus (140 per corpus; 280 planned runs). The new launch cell has been supplied, but no execution log for the new paths has yet been reported.

| Programme | Existing evidence | Current status |
|---|---|---|
| v7 full-config feasibility | One full_nadip seed-42 run and its prediction/aggregate metadata | Feasibility only; not a matrix |
| v7 prior confirmatory partial | Seed-42 records/predictions for full_nadip, no_grl and no_simclr; no complete aggregate/completion ledger; checkpoint folder also contains partial no_weibull material | Partial; preserve and audit compatibility before reuse |
| v7c prior full/confirmatory | No corresponding output/checkpoint directories found in prior Drive inventory | Not evidenced |
| New v7 matrix | experiments/nadip_v7_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |
| New v7c matrix | experiments/nadip_v7c_confirmatory_full_20261208 | Not evidenced launched; 0/140 complete |

This does not mean no earlier runs exist; it means neither corpus has a complete 140-run matrix. The new output/checkpoint paths intentionally preserve the earlier partial folders. Do not combine older records with the new paths unless config, experiment fingerprint, corpus fingerprint, prediction artifacts and checkpoint hashes are explicitly verified. Google Drive had approximately 5.84 GB free at preflight and Colab local storage approximately 112.27 GB free; the 280-run checkpoint footprint is not yet measured, so storage is a material risk. No deletion or pruning is assumed.

The authoritative runtime, corpus hashes, prior partial-run inventory, paths and completion gate are recorded in docs/evidence/EXECUTION_STATUS_20261208.md. Objective 2 implementation/readiness is complete, but corrected-v7/v7c full-scale empirical confirmation remains pending. Nigerian operator-data validation and intended edge-device validation remain outstanding.


## 10. Objective 2 reduced-scale empirical evaluation close-out — 8 December 2026

The 14-variant reduced-scale ablation experiment has now passed a consolidated run-record/metric audit. The audit discovered 140 records across all 14 variants and ten common seeds (42–51). All 140 records shared a single corpus fingerprint (`b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`) and a single experiment fingerprint (`3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764`). No duplicate variant/seed records or blocking validation issues were reported. The audit generated a run manifest, per-run metric table, summary table, JSON evidence summary and Markdown report in the Colab experiment directory.

This closes Objective 2's **reduced-scale empirical evaluation deliverable**. It does not close the separate full-dissertation-scale corrected-v7/v7c programme: 140 runs per corpus, 280 total, were not completed. Because funding and available compute/storage were insufficient, the full-scale matrices are recorded as a resource limitation and future extension. No metrics are assigned to unexecuted runs.

The audit's run-record/metric checks do not independently prove checkpoint hash/reload integrity for this exact experiment directory. Historical checkpoint-reload evidence documented in the Objective 3 audit remains a separate evidence stream. The audit files generated in Colab must be copied into durable storage and verified before being described as committed.

See [Objective 2 reduced-scale close-out](OBJECTIVE2_REDUCED_SCALE_CLOSEOUT_20261208.md) and the [objective completion matrix](OBJECTIVE_COMPLETION_MATRIX.md).


## 10. Final research completion position — 8 December 2026

| Objective | Status | Final interpretation |
|---|---|---|
| Objective A — domain-shift analysis | Complete | Corrected-v7/v7c analysis, reproducibility and archival completed. |
| Objective 2 — framework and evaluation | Complete at reduced scale | 140 records, 14 variants and ten common seeds audited. The corrected-v7/v7c full-scale 280-run programme was not completed because of funding and compute/storage constraints. |
| Objective 3 — evidence audit | Complete as an audit deliverable | Evidence extraction, validation, checkpoint-reload reproduction and claims-defensibility review completed. |
| Objective 4 — robustness and generalisability | Complete within computational evaluation scope | Benchmark-derived robustness simulation, unseen-group evaluation, host CPU benchmark, neural-component ONNX parity and checkpoint integrity completed and archived. Intended-hardware deployment and independent Nigerian field validation remain future work. |

The original Google Drive workspace was re-inspected on 8 December. It contains partial seed-42 v7 confirmatory records (three run/prediction pairs), one v7 full-config seed-42 run, a separate reduced-run directory with no seed JSON records, and the corrected-v7/v7c corpus archive. These Drive records are useful provenance and partial-run evidence, but they do not establish a complete full-scale matrix. Configuration booleans such as `target_label_in_task_loss: false` and `use_op_settings: false` describe experiment settings; `git.dirty: false` indicates a clean working tree. They are not experiment-completion failures.

**Objective 4 is marked complete within its computational/simulation scope.** The three-seed outage/EWC simulation had mixed recovery; this negative/qualified result is retained. The host CPU benchmark and neural-only ONNX parity do not establish intended edge-device performance, and no independent Nigerian operator-data/field validation has been performed. These remain explicit limitations and future validation work.


## Objective 4 close-out — 8 December 2026

The computational robustness and deployment-feasibility evaluation is complete. Evidence includes benchmark-derived packet-loss/outage/EWC simulation across seeds 42–44, unseen-group evaluation, full PyTorch-plus-XGBoost host CPU inference benchmarking, FP32 neural-component ONNX parity/latency, and the 91-entry checkpoint archive integrity audit with ten-seed metadata verification. The mixed recovery outcome is reported as observed. No claim is made for full-ensemble ONNX, INT8, intended edge hardware, production readiness or independent Nigerian operator-field generalisability. Canonical close-out: `docs/objective4/OBJECTIVE4_CLOSEOUT_20261208.md`.

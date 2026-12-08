# Deployment Evaluation Report (Objective 4)

**Updated**: 2026-12-08 after final evidence and archive reconciliation.

## What is measured vs projected

| Item | Status |
|---|---|
| Packet-loss / outage + EWC | Three-seed simulation completed; raw deployment output, configuration, provenance and checksums preserved in `docs/objective4/raw_artifacts_20261205/`; mixed recovery across seeds |
| ONNX export + parity | Target-Mac FP32 export and numerical parity measured for seeds 42–44 for the Transformer/Weibull neural component; XGBoost is excluded. Target-Mac INT8 accuracy/latency remains unmeasured |
| Latency / memory / model size | Full PyTorch-plus-XGBoost host CPU benchmark and neural-only ONNX Runtime host latency measured; measurements are host-only |
| Edge-device (Jetson, RPi, A100) latency | Not measured; Table 4.10 numbers remain projections |
| Production Nigerian facility | Not executed |

## PyTorch CPU benchmark (inference-only)

Script: `scripts/benchmark_cpu_deployment.py`

It **never trains**. It resolves the config- and corpus-fingerprinted run directory when the protocol-versioned runner is present, and supports the legacy `<variant>/seed<k>/` layout when protocol metadata is unavailable. For `full_nadip`, it requires the final `stage4_weibull.pt` checkpoint and `stage5_xgb.joblib` ensemble; if either is missing it exits with status 2. It does not call `train_variant`.

Measured fields (host only):

- end-to-end `Trained.predict` mean / p50 / p95 latency (ms), including XGBoost when enabled
- throughput (sequences/s)
- PyTorch thread count and saved XGBoost estimator worker count
- neural model parameter size (MB); XGBoost artifact size is included in checkpoint file sizes
- **peak_rss_mb**: process maximum resident set size after the timed loop (`resource.ru_maxrss`)
- **peak_python_mb**: tracemalloc peak during the timed loop
- checkpoint file sizes
- host environment

**Exact command** (requires existing checkpoints; does not touch Objective 3 artifacts):

```bash
python scripts/benchmark_cpu_deployment.py \
  --config configs/mac_cpu_experiment.yaml \
  --seed 42 \
  --repeats 50 \
  --threads 1 \
  --output-dir results/objective4_cpu_benchmark_20261205 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

Output: `results/objective4_cpu_benchmark_20261205/cpu_deployment_benchmark.json` (field `end_to_end_cpu` contains full-pipeline latency and memory measurements).

Any number is a measurement on the machine that runs it. It is **not** production-edge or Jetson performance.

## Measured host CPU benchmark — 5 December 2026

**Status: measured on the user's Mac; host-only evidence.** The inference-only benchmark completed successfully with no blocker using the reduced CPU configuration, seed 42, 50 timed repeats, five warm-up calls, batch size 1, and one PyTorch thread. The prediction path was `Trained.predict_including_xgboost_if_enabled`, so the reported latency includes the XGBoost stage when enabled.

| Measurement | Result |
|---|---:|
| Mean end-to-end latency | **11.735 ms/sequence** |
| Median (p50) latency | **11.678 ms** |
| p95 latency | **12.779 ms** |
| Throughput | **85.22 sequences/s** |
| Peak process RSS | **433.29 MB** |
| Peak Python allocation (tracemalloc) | 0.241 MB |
| Neural model parameter size | 357,448 bytes (about 0.341 MiB) |
| PyTorch threads | 1 |
| XGBoost workers | 2 |

**Host:** macOS 10.15.8, x86_64, four reported CPUs; Python 3.11.15; PyTorch 2.2.2; CUDA unavailable.

The benchmark JSON was written locally to `results/objective4_cpu_benchmark_ten_seed_20261205/cpu_deployment_benchmark.json`. The recorded checkpoint artifacts were: `stage2_simclr.pt` 376,461 bytes; `stage1_industrial_pretrain.pt` 377,394 bytes; `stage3_joint.pt` 376,724 bytes; `stage1_industrial_pretrain.progress.pt` 1,055,165 bytes; `stage4_weibull.pt` 376,710 bytes; and `stage5_xgb.joblib` 171,267 bytes.

**Interpretation boundary:** these are measured single-host, batch-one inference results for this software/configuration/checkpoint combination. They are not measurements on Jetson, Raspberry Pi, A100, or a production edge device; they do not establish power consumption, thermal behaviour, long-duration throughput, concurrent-request performance, or full FastAPI/network latency. `peak_rss_mb` is process maximum RSS and `peak_python_mb` is tracemalloc allocation; they are different memory measures and should not be added. The model-size field is neural parameter size, not the complete deployed package size. The PyTorch nested-tensor warning about `norm_first=True` is a performance-path notice, not a failed benchmark.

**Provenance and archive status:** the Objective 4 raw deployment and CPU artifacts, configuration, provenance and checksums are preserved in `docs/objective4/raw_artifacts_20261205/` (PR #42). The separate checkpoint archive-integrity audit is recorded in `docs/objective4/CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md`. Cite the archived package and its manifest; do not treat the summary tables in this report as substitutes for raw results.

### Packet-loss imputation terminology

For the higher-loss packet-loss condition, the code reports `window_backfill_ffill`: leading missing samples in the completed input window are filled from the first observed sample in that same window, and later gaps use forward-fill. This is a window-internal imputation proxy, **not** a persistent edge cache carried over from a previous window or a device-side cache measurement. The serving API's `edge_cache` fallback is a separate cached-prediction behaviour and must not be conflated with this packet-loss imputation result.

## Held-out robustness (packet loss, outage + EWC)

Script: `scripts/deployment_sim.py`

- `--seeds 42 43 44` (or `--seed` for one seed)
- Loads existing checkpoints and does not retrain the saved base model; simulated outage recovery deliberately fine-tunes an in-memory model copy with EWC, and this is an online-adaptation simulation rather than a new base-model training run.
- Primary threshold from **source-validation labels only** (`bundle.idx("val", domain=0, labelled=True)`)
- Held-out test windows for packet loss; packet-loss metrics use the loaded full `Trained.predict` path (Transformer/Weibull plus XGBoost when enabled).
- Outage/EWC recovery currently evaluates the Transformer/Weibull neural component only; the XGBoost stage is not updated online, and the output labels this limitation. The in-memory recovery update must not be described as a production or field-observed recovery.
- ONNX export is attempted for the Transformer/Weibull neural component only; the XGBoost ensemble is not exported. Failure is recorded and is **not** treated as success

```bash
python scripts/deployment_sim.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --output-dir results/objective4_deployment_corrected_20261205 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

Output: `results/objective4_deployment_corrected_20261205/deployment.json`

The user-side deployment run completed for seeds 42–44 and its summary is archived in [deployment_simulation_summary_20261205.md](deployment_simulation_summary_20261205.md). The original full `results/objective4_deployment_corrected_20261205/deployment.json` remains a local experiment artifact and should be preserved with a SHA-256 checksum and exact checkpoint/config provenance; the summary is not a substitute for that raw file.

## Economics

NPV / TCO figures remain an **illustrative scenario** (zero default capex/opex, uncalibrated efficacy). They are not measured Nigerian operator savings.

## ONNX status

The exporter explicitly selects the legacy PyTorch ONNX exporter (`dynamo=False`) when that argument is available. On PyTorch versions without the argument (including the project's original 2.2.x environment), the legacy exporter remains the default. The CI compatibility path passes the ONNX export/parity/INT8 smoke test. In addition, target-Mac FP32 export, numerical parity, and neural-component ONNX Runtime latency were measured for seeds 42–44; detailed results are recorded below. Target-Mac INT8 and full-ensemble parity remain unmeasured.

Important scope limits:
- Exported graph contains the Transformer/Weibull neural component only; the XGBoost ensemble is not exported.
- CI parity/quantization tests are software checks, not production-edge latency or accuracy measurements.
- Target-Mac FP32 neural-component parity and latency are now measured; do not generalise these results to INT8, the full neural-plus-XGBoost ensemble, or production edge hardware.
## Target-Mac ONNX parity and latency — 5 December 2026

Target-machine FP32 ONNX numerical parity completed for seeds 42, 43, and 44. The export contains the Transformer/Weibull neural component only; it does not contain XGBoost. Maximum absolute RUL differences were 3.81e-5–4.58e-5, maximum absolute failure-probability differences were 1.79e-7–3.28e-7, and held-out test AUPRC differences between PyTorch neural and ONNX neural outputs were 7.35e-9–1.12e-7. Full results: [onnx_parity_20261205.json](onnx_parity_20261205.json).

ONNX Runtime CPU latency was measured with 200 repeats, 50-step windows, and 41 channels on macOS 10.15.8 x86_64:

| Seed | Mean (ms) | p95 (ms) | Throughput (sequences/s) |
|---|---:|---:|---:|
| 42 | 1.379 | 2.379 | 725.06 |
| 43 | 0.917 | 1.323 | 1,090.57 |
| 44 | 1.010 | 1.650 | 990.03 |

Machine-readable results: [onnx_latency_20261205.json](onnx_latency_20261205.json). These timings are neural-component-only and must not be presented as full NADiP ensemble latency. The separate full PyTorch-plus-XGBoost host benchmark remains 11.735 ms mean, 12.779 ms p95, 85.22 sequences/s, and 433.29 MB peak process RSS.

The known PyTorch warning about nested-tensor fast-path eligibility with `norm_first=True` appeared during parity evaluation; the process completed and returned parity metrics. No INT8 accuracy/latency measurement is claimed. No Jetson, Raspberry Pi, or production-edge device was tested.

## Service

`src/serving/app.py` implements forward-fill + normaliser preprocessing, three-tier alerts, 72 h edge-cache fallback, and a JSONL feedback buffer. Unit tests cover the happy path and offline fallback. The service never retrains in place.

## Existing Objective 3 artifacts

`results_pump_only/`, evaluation JSON, and all checkpoints under `checkpoints/nadip_mac_cpu_multiseed` are left untouched.

## Raw deployment artifact archive — 2026-12-07

The original deployment simulation and CPU benchmark outputs are now preserved in `docs/objective4/raw_artifacts_20261205/`, together with the experiment configuration, provenance record and SHA-256 manifest.

Archived files:
- `deployment.json`
- `cpu_deployment_benchmark.json`
- `mac_cpu_experiment.yaml`
- `PROVENANCE.txt`
- `SHA256SUMS.txt`

All three archived data/configuration files passed SHA-256 verification. The source commit recorded in the provenance file is `40d90a5636c35552d70a090b3d8c0c1906919c61`.

This closes the raw deployment-output archival gap. It does not constitute a new experiment or establish production readiness. The existing limitations remain: benchmark-derived rather than Nigerian operator telemetry, limited deployment-simulation seed coverage, no production edge-device validation, no INT8 evaluation, and no complete production-serving overhead assessment.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.


## Final Objective 4 evidence reconciliation — 8 December 2026

**Overall status: partially evidenced; Objective 4 is not complete.** The preservation and integrity subtasks are complete, but the available evaluation does not satisfy independent generalisability or intended deployment validation.

### Completed evidence and bounded conclusions

- Three-seed benchmark-derived packet-loss/outage/EWC simulation completed for seeds 42–44. Seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested schedule; seed 44 met it at epoch 2. This is a mixed simulation result, not reliable recovery across seeds or field evidence.
- Host-only batch-one PyTorch-plus-XGBoost CPU benchmark recorded mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s and peak process RSS 433.29 MB. These measurements apply only to the tested Mac host, checkpoint and configuration.
- Neural-component ONNX parity was measured for seeds 42–44, with AUPRC differences around 10^-7 and host ONNX mean latency of 1.379 ms, 0.917 ms and 1.010 ms respectively. The exported graph excludes XGBoost; this is not full-ensemble parity.
- The separate checkpoint archive audit verified 91/91 SHA-256 entries and passed the ten-seed metadata audit for configuration fingerprint `8feca1f4694f1847`. This establishes archive integrity, not deployment accuracy or external validity.
- The raw deployment and CPU artifacts, configuration, provenance and checksums are preserved in `docs/objective4/raw_artifacts_20261205/` as documented by the archive PR and integrity audit. The original Drive workspace also contains partial v7 seed-42 run/prediction records and corrected-corpus archives; these are not Objective 4 field evidence and do not establish completed corrected-v7/v7c matrices.

### Outstanding evidence required for full Objective 4 completion

1. Evaluate the corrected final model using reproducible end-to-end neural-plus-XGBoost parity and serving tests.
2. Measure latency, memory, throughput, power and thermal behaviour on the intended edge hardware under representative sustained load.
3. Complete operational, security, monitoring, failure-handling and integration assessment.
4. Obtain appropriately authorised and de-identified Nigerian operator telemetry and maintenance outcomes, then conduct independent group-aware field validation under an approved protocol.
5. Reconcile measured deployment economics with operator-supplied cost data; current NPV/TCO outputs remain scenario analysis.

### Thesis-ready reporting language

> Objective 4 was partially evaluated using benchmark-derived packet-loss and outage simulations, host-machine inference benchmarks, neural-component ONNX parity tests and checkpoint-integrity verification. Recovery performance was mixed across three seeds. The available results demonstrate software-level feasibility and preservation of experimental artifacts, but do not establish full-ensemble deployment parity, intended edge-device performance, production readiness or generalisability to Nigerian operating facilities. These require further validation using the intended hardware and independently collected, appropriately authorised operator data.

Do not convert the outstanding items above into completed claims. Objective 4 should remain marked **partially complete / partially evidenced** in the dissertation and repository completion matrix.


## Objective 4 final disposition — 8 December 2026

The computational robustness and deployment-feasibility evaluation is **complete within the benchmark/simulation scope**. The completed work includes the three-seed packet-loss/outage/EWC simulation, within-dataset group-disjoint evaluation, host CPU inference benchmarking, FP32 neural-component ONNX parity/latency, and the separate checkpoint archive-integrity audit. The mixed outage-recovery result is retained: seeds 42 and 43 did not meet the defined recovery tolerance, while seed 44 met it at epoch 2.

This completion does not establish reliable recovery across seeds, full neural-plus-XGBoost ONNX parity, INT8 performance, intended edge-device performance, production readiness or independent Nigerian operator-field generalisability. These are explicitly classified as future external-validation extensions. The canonical status and thesis-ready scope statement are in [Objective 4 close-out](OBJECTIVE4_CLOSEOUT_20261208.md).

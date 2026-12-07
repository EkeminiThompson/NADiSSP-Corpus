# Deployment evaluation report

## Evidence status

Deployment implementation exists, and prior host-only measurements are recorded. This is not a completed edge deployment or operational validation.

| Component | Evidence status |
|---|---|
| FastAPI inference service | Implemented; input validation, missing-data quality status and cached-prediction fallback are covered by tests |
| Neural ONNX export/parity | Earlier host-side neural-only measurements are documented; do not infer XGBoost ensemble parity |
| INT8 quantisation | New evaluator contains a measured comparison path; no corrected-v7 completed output artifact verified |
| XGBoost ONNX / end-to-end ensemble | Evaluation code exists; no verified corrected-model result artifact; serving API note states API serves neural ONNX only |
| Host CPU latency | Prior Mac measurement: mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s, peak RSS 433.29 MB; local JSON artifact not committed |
| Packet-loss/outage/EWC simulation | Earlier three-seed user-side simulation described in the objective-4 report; raw JSON is local and requires archival |
| Edge hardware | Not measured |
| Production facility | Not executed |

## Interpretation of the Mac benchmark

The 11.735 ms mean latency is a single-host, batch-one inference measurement under the documented reduced configuration, Python 3.11.15 / PyTorch 2.2.2 on macOS 10.15.8 x86_64. It is not a Jetson, Raspberry Pi, A100, or industrial edge-device result. It does not establish network latency, concurrency, thermal stability, power use or production availability. The JSON and exact run provenance remain to be archived for clean-checkout reproducibility.

## Current evaluator

`scripts/deployment_evaluation.py` was added to the current branch for neural ONNX, INT8, XGBoost ONNX, end-to-end parity and in-process API checks. Its own docstring specifies that it does not train and that host metrics are not edge-device metrics. It must be run with a matching corrected corpus and trained checkpoints before its outputs can be reported. Any failed parity/export/API check must remain a failure, not be silently converted to a pass.

Example invocation after the corrected v7 checkpoints exist:

```bash
python scripts/deployment_evaluation.py \
  --config configs/corpus_v7_missing_aware.yaml \
  --seeds 42 43 \
  --n-rows 1000 \
  --output-dir experiments/<dated>_deployment_v7_v1 \
  --set paths.processed_dir=data/processed_v7 \
  --set paths.checkpoint_dir=<persistent-v7-checkpoints>
```

Confirm the script's CLI options against the checked-out version before execution.

## Required closure

1. Execute against the final corrected model/checkpoints and archive the JSON plus SHA256SUMS.
2. Resolve any API/evaluator failures and document the exact serving graph (neural-only vs full ensemble).
3. Measure the target edge device itself, including cold/warm latency, p50/p95/p99, throughput, memory, CPU, power and thermal behaviour.
4. Run sustained-load, concurrent-request, network interruption, cache expiry and fault-injection tests.
5. Add production security controls: authentication/authorisation, TLS termination, rate limiting, request limits, audit logging and monitoring.
6. Complete operator workflow, maintenance escalation and human oversight design.
7. Do not call simulated packet loss, cached predictions or in-process TestClient latency “field deployment”.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.


## Evidence-preservation update — 7 December 2026

The previously local deployment simulation and CPU benchmark outputs have since been archived, together with configuration, provenance and SHA-256 manifest, under `docs/objective4/raw_artifacts_20261205/` (PR #42). The checkpoint archive-integrity audit also passed 91/91 SHA-256 entries and the ten-seed metadata audit for configuration fingerprint `8feca1f4694f1847`. This supersedes the earlier statement that the raw JSON was not committed.

The archived batch-one full NADiP CPU measurement is mean 11.7347 ms, p50 11.6782 ms, p95 12.7787 ms, throughput 85.2175 sequences/s and peak RSS 433.29 MB on macOS 10.15.8 x86_64. It includes XGBoost when enabled, but remains a host-only result.

The separate ONNX parity record covers only the Transformer/Weibull neural component for seeds 42–44; XGBoost is excluded. Neural AUPRC differences were approximately 10^-7. Neural-only ONNX CPU mean latencies were 1.379 ms, 0.917 ms and 1.010 ms for seeds 42, 43 and 44, respectively. These are not end-to-end ensemble timings. No INT8 or intended edge-device measurements were completed. Objective 4 remains partially evidenced, not complete.

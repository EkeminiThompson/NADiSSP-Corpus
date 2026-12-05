# Deployment Evaluation Report (Objective 4)

**Code locations**: `src/evaluation/deployment.py`, `scripts/deployment_sim.py`, `scripts/benchmark_latency.py`, `src/serving/app.py`, `Dockerfile`.

## ONNX Export and INT8 Quantisation

**Implementation**:

- `export_onnx`: wraps the NADIP transformer (with optional Weibull median RUL) in an `_Export` module, exports with dynamic batch axis, opset 17.
- `quantize_int8`: dynamic INT8 quantisation via `onnxruntime.quantization.quantize_dynamic` (weight_type=QInt8).
- Parity check (`onnx_parity`): max absolute difference on RUL and failure probability between PyTorch and ONNX Runtime on a small batch.
- AUPRC of the exported models is recomputed on the same held-out target test rows.

**Verification**:

- Unit test asserts parity < 1e-3 (RUL) / 1e-4 (fail) and that INT8 benchmarking succeeds with the explicit “Not a measurement of Jetson…” note.
- Script writes `models/nadip.onnx` and `models/nadip_int8.onnx` plus the parity / AUPRC numbers into `deployment.json`.

**Status**: Export path is correct and tested. No exported models or deployment.json are present in the current results inventory.

## Inference Latency, Memory and Computational Measurements

**What is measured**:

- `benchmark_onnx` / `scripts/benchmark_latency.py`: wall-clock latency (mean, p95) and throughput on the **host that runs the script**, single-threaded CPUExecutionProvider, batch=1, after warmup.
- Explicit note in every latency record: “Measured on this host only. Not a measurement of Jetson / Raspberry Pi / A100.”
- Target of 120 ms is checked only against the host measurement.

**What is not measured**:

- Peak memory, model size on disk after quantisation, FLOPs, or any edge-device (Jetson, Raspberry Pi) latency.
- Table 4.10 device numbers are projections and must remain labelled as such.

**Mac CPU reference**: Any latency numbers obtained on the author’s MacBook Pro are host-specific exploratory measurements only. They must never be cited as production-hardware performance.

## Deployment Claims vs Experimental Outputs

- The service (`src/serving/app.py`) correctly implements:
  - Forward-fill + source-fitted normaliser preprocessing.
  - Three-tier alert (red/amber/green) using configurable thresholds.
  - Edge-cache fallback (72 h limit) when offline or inference fails.
  - JSONL feedback buffer for later EWC updates (service itself never retrains).
- Docker healthcheck and FastAPI endpoints are present and unit-tested.
- **No production deployment has been executed.** All claims of edge-device latency, memory footprint, or real Nigerian facility behaviour remain unsupported by experimental outputs.

## Reproducible commands

```bash
# Full protocol (requires datasets + compute)
python scripts/deployment_sim.py --config configs/nadip.yaml

# Exploratory Mac CPU profile (do not treat as thesis results)
python scripts/deployment_sim.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

# Latency on a target device (copy the .onnx first)
python scripts/benchmark_latency.py models/nadip.onnx --window 50 --channels 41
```

Existing checkpoints and results directories are preserved.

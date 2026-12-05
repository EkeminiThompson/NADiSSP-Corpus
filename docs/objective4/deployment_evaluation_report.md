# Deployment Evaluation Report (Objective 4)

**Updated**: 2026-12-05 against completed Objective 3 held-out results (seeds 42–44).

## What is measured vs projected

| Item | Status |
|---|---|
| Packet-loss / outage + EWC | Implemented and unit-tested; full multi-seed `deployment.json` not yet archived on main |
| ONNX export + INT8 | Code present; export currently blocked in some environments by `torch.onnx` clamp + missing `onnxscript` |
| Latency / memory / model size | New PyTorch CPU benchmark script provided; measurements are host-only |
| Edge-device (Jetson, RPi, A100) latency | Not measured; Table 4.10 numbers remain projections |
| Production Nigerian facility | Not executed |

## PyTorch CPU benchmark (recommended when ONNX is blocked)

Script: `scripts/benchmark_cpu_deployment.py`

It loads an existing checkpoint (no retraining if the stage files are present), runs a single-batch forward pass on CPU, and records:

- mean / p50 / p95 latency (ms)
- throughput (sequences/s)
- model parameter size (MB)
- checkpoint file sizes
- full host environment (Python, torch, platform, CPU count, CUDA flag)

**Exact command for the user's Intel Mac** (uses existing checkpoints, does not touch Objective 3 artifacts):

```bash
python scripts/benchmark_cpu_deployment.py \
  --config configs/mac_cpu_experiment.yaml \
  --seed 42 \
  --repeats 50 \
  --threads 1 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

Output: `results/.../cpu_deployment_benchmark.json`

If the corpus or checkpoint is missing the script prints the blocker and the same command.

**Important**: Any number produced by this script is a measurement on the machine that runs it. It is **not** a production-edge or Jetson result. Do not cite Mac latency as production-hardware performance.

## ONNX status

`export_onnx` in `src/evaluation/deployment.py` wraps the model and calls `torch.onnx.export`.  
In the audit environment the export failed with:

- `ModuleNotFoundError: No module named 'onnxscript'`
- subsequent `aten::clamp` type error when `onnxscript` was installed

Until that path is fixed on the target machine, use the PyTorch CPU benchmark above. Do not fabricate ONNX latency or INT8 accuracy numbers.

## Service

`src/serving/app.py` implements forward-fill + normaliser preprocessing, three-tier alerts, 72 h edge-cache fallback, and a JSONL feedback buffer. Unit tests cover the happy path and offline fallback. The service never retrains in place.

## Existing Objective 3 artifacts

`results_pump_only/`, evaluation JSON, and all checkpoints under `checkpoints/nadip_mac_cpu_multiseed` are left untouched.

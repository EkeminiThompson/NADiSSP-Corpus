# Explicit Assumptions, Limitations and Recommendations

## Critical distinctions (must be preserved in any thesis text)

| Claim type | What the code actually does | What must **not** be claimed |
|---|---|---|
| Packet-loss / outage robustness | Synthetic stress on held-out benchmark windows | Real SCADA packet-loss traces or Nigerian facility outages |
| EWC recovery | Buffered fine-tune on simulated drifted val windows | Field-observed recovery times or online learning in production |
| Latency | Wall-clock on the host that runs `benchmark_onnx` | Jetson / Raspberry Pi / A100 / production-edge performance |
| Economic NPV | Monte-Carlo scenario with efficacy × measured AUPRC, capex/opex = 0 | Verified operator savings or net benefit after deployment cost |
| Domain | CMAPSS + 3W (and optional AI4I/ESPset) with simulated Nigerian stressors | Live Nigerian oil & gas telemetry |

## Assumptions not calibrated against Nigerian oil & gas operator data

1. All economic parameters (downtime cost, λ, labour, spares) come from dissertation Table 4.9a / literature, not from NNPC, NUPRC or operator records (Limitation 6).
2. Intervention efficacy = 0.70 is an unestimated modelling constant.
3. Deployment capex and opex are zero by default; any positive values must be supplied by the user.
4. Sensor drift during outage is a simple parametric ramp, not a fitted process from real telemetry.
5. Packet-loss patterns are i.i.d. Bernoulli; real links exhibit bursty or correlated losses.
6. Mac CPU latency and the reduced `mac_cpu_experiment.yaml` architecture/schedules are exploratory only.

## Limitations of current experimental evidence

- Full held-out test evaluation (`scripts/evaluate.py`) and deployment simulation (`scripts/deployment_sim.py`) have not been executed on the dissertation-scale protocol in the provided inventory.
- Mac CPU multi-seed results are validation-only ablations on a reduced model; they are useful for debugging but must be labelled exploratory.
- No edge-device benchmarks, memory profiles, or INT8 accuracy-drop numbers on target hardware exist.
- ESPset is handled in a separate frequency-domain pathway; it is not part of the temporal NADIP deployment path audited here.

## Recommended additional experiments (justified)

1. Execute `deployment_sim.py` and `evaluate.py` on the full protocol (or at least the three existing Mac seeds) and archive `deployment.json` + `evaluation.json`.
2. Benchmark latency and peak memory of the INT8 ONNX model on the actual Table 4.10 edge devices.
3. Replace the parametric drift with residual statistics or missingness patterns extracted from any available Nigerian SCADA samples (when access is granted).
4. Sensitivity of NPV to non-zero deployment capex/opex and to the efficacy parameter.
5. Ablation of EWC λ and of the decision to leave the XGBoost stage frozen during recovery.
6. Stress the edge-cache path with realistic burst-loss traces.

## Reproducible commands and changed files

### Commands (do not overwrite existing results)

```bash
# Unit tests (always safe)
python -m pytest -q tests/test_evaluation.py tests/test_deployment_serving.py

# Economics (after evaluation.json exists)
python scripts/run_economics.py --config configs/nadip.yaml

# Deployment simulation (writes new results/deployment.json and models/)
python scripts/deployment_sim.py --config configs/nadip.yaml
```

### Files added by this audit (no existing results or checkpoints modified)

- `docs/objective4/robustness_audit.md`
- `docs/objective4/deployment_evaluation_report.md`
- `docs/objective4/economic_analysis.md`
- `docs/objective4/assumptions_limitations.md` (this file)

All existing checkpoints under `checkpoints/`, processed corpora, and result JSON/Markdown files remain untouched.

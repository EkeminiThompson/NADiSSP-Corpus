> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Explicit Assumptions, Limitations and Recommendations (updated)

**Updated**: 2026-12-05 after Objective 3 held-out evaluation (seeds 42–44).

## Critical distinctions

| Claim type | What exists | What must not be claimed |
|---|---|---|
| Predictive performance | Held-out target AUPRC 0.4636 ± 0.0776 (3 seeds) | Earlier validation-only or 60–68 % domain-shift reduction claims |
| Packet-loss / outage | Synthetic stress on benchmark windows | Real SCADA traces or Nigerian facility outages |
| EWC recovery | Buffered fine-tune on simulated drift | Field-observed recovery times |
| Latency | PyTorch CPU benchmark on the host that runs it | Jetson / RPi / A100 / production-edge performance |
| Economics | Scenario NPV ≈ $144 M gross (efficacy 0.70 × AUPRC 0.4636, capex/opex = 0) | Measured Nigerian operator savings |
| Domain | CMAPSS + 3W with simulated stressors | Live Nigerian oil & gas telemetry |

## Stale figures corrected

- Previous audit used validation AUPRC ≈ 0.624 for economics. That is superseded by the held-out target AUPRC 0.4636.
- Domain-shift reductions of 60–68 % are not supported by the final embedding-shift numbers (18.7 % MMD, 20.7 % Sinkhorn; both intervals cross zero).

## Assumptions not calibrated to Nigerian operator data

1. All Table 4.9a cost and rate parameters.
2. Intervention efficacy = 0.70.
3. Zero deployment capex and opex (NPV is gross).
4. Parametric (not data-driven) sensor drift during outages.
5. i.i.d. packet loss.

## Commands for local verification (Intel Mac, existing checkpoints)

```bash
# CPU deployment benchmark (no CUDA, no retraining if checkpoints exist)
python scripts/benchmark_cpu_deployment.py \
  --config configs/mac_cpu_experiment.yaml --seed 42 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

# Economics with measured held-out AUPRC
python scripts/run_economics.py --auprc 0.4636

# Optional: full deployment simulation (packet-loss + outage + attempted ONNX)
python scripts/deployment_sim.py \
  --config configs/mac_cpu_experiment.yaml --seeds 42 43 44 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

Objective 3 evaluation artifacts and `results_pump_only/` are not modified.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The raw deployment simulation and CPU benchmark outputs, configuration, provenance and SHA-256 manifest are now archived in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit passed 91/91 SHA-256 checks and the ten-seed metadata audit. These are completed archival/integrity tasks, not proof that Objective 4 is complete.

The deployment evidence uses benchmark-derived windows with simulated packet loss, drift and outage conditions, not Nigerian operator telemetry. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested schedule; seed 44 met it at epoch 2. This is mixed recovery evidence, not reliable recovery across seeds. CPU measurements are host-only; ONNX parity covers the Transformer/Weibull neural component only, not XGBoost. INT8 and intended edge-device performance have not been measured.

Objective 4 remains open pending corrected-model end-to-end ensemble/serving evaluation, measurements on intended edge hardware, operational/security/load assessment, and approved independent Nigerian operator-data/field validation. Do not claim production readiness, edge-device validation or Nigerian field validation. This note supersedes earlier statements that the raw outputs remain unarchived.

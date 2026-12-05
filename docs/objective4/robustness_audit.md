# Objective 4 Robustness Audit

**Repository**: EkeminiThompson/NADiSSP-Corpus  
**Branch context**: main (code) + exploratory Mac CPU experiments (validation-only)  
**Date**: 2026-12-05  
**Scope**: Packet-loss / telemetry dropout, prolonged communication outages + EWC recovery, robustness under configured stress conditions.

## Summary of Findings

The deployment robustness code in `src/evaluation/deployment.py` and `scripts/deployment_sim.py` is correctly implemented as **simulation**, not real-world Nigerian facility telemetry. All stress conditions (packet loss, sensor drift during outage) are synthetic. Unit tests in `tests/test_deployment_serving.py` cover the core functions. No full-scale held-out deployment results exist on main or in the provided Mac CPU experiment inventory (only validation-only ablation results). Mac latency / timing must never be presented as production-edge performance.

### 1. Packet-loss and telemetry-dropout experiments

**Implementation** (`drop_and_impute`, `packet_loss_curve`):

- Random time-step loss at configurable rates (`packet_loss_rates: [0.0, 0.1, ..., 0.5]`).
- Imputation:
  - `ffill` (forward-fill last valid) for rates ≤ `zero_fill_above_loss` / `edge_cache_above_loss` (0.30).
  - `edge_cache` (zero-fill) above 30 %, matching the edge-cache fallback path.
- Scoring on held-out **target-domain test** rows (`bundle.idx("test", 1)`), using validation-chosen threshold.
- Metrics: AUPRC, F1, RUL RMSE, relative AUPRC drop.

**Verification**:

- Unit tests confirm ffill produces only previously-seen values, zero-fill on full loss, baseline drop = 0 at 0 % loss, and correct mode switching at 30 %.
- Script aggregates across seeds and writes `results/deployment.json` with summary statistics.

**Status**: Implementation audited and correct. **No experimental outputs** (deployment.json) present in the current results inventory. Mac CPU runs were validation-only ablations; packet-loss curves have not been executed on the reduced corpus.

### 2. Prolonged communication outages and model recovery

**Implementation** (`simulate_outage`):

- Parametric sensor drift (linear ramp on pressure/temperature/vibration channels) whose strength scales with `log1p(hours)` up to `drift_max_std` (0.8) after a quarter (2160 h).
- Drift applied independently to target test and val (buffer) windows.
- Buffer shrinks beyond `cache_limit_hours` (72 h) to 10 % of val rows (simulating edge cache limit).
- Online recovery: buffered fine-tune of the transformer (XGBoost stage is **not** updated) with Elastic Weight Consolidation (EWC) penalty.
- Recovery declared when AUPRC returns to within `tol=0.02` of the clean pre-outage AUPRC.
- Outage windows configured: 24 h, 48 h, 72 h, 2160 h.

**Verification**:

- Unit test confirms longer outages produce stronger drift and smaller buffers, and that the recovery curve has the expected number of epochs.
- EWC Fisher diagonal is computed on source train rows (diagonal approximation of Fisher information).

**Status**: Simulation is well-specified and tested. Epochs-to-recovery are epochs of this procedure on synthetic drifted data, **not** field observations. No results.json outputs for outage recovery exist yet.

### 3. EWC implementation and experimental evaluation

**Implementation** (`ewc_fisher`):

- Empirical Fisher diagonal estimated by averaging squared gradients of the masked RUL + failure loss over a sample of source train rows.
- Penalty term: `0.5 * ewc_lambda * sum(fisher * (θ - θ_anchor)²)` with `ewc_lambda=100.0`.
- Anchor is the pre-recovery parameters; only trainable parameters are updated.

**Verification**:

- Unit test asserts Fisher tensors are finite and non-negative with positive total mass.
- Recovery loop correctly adds the penalty before the optimizer step.

**Status**: Standard EWC diagonal approximation is correctly coded. No multi-seed recovery curves or quantitative recovery-time results have been generated.

### 4. Robustness under configured stress conditions

Training stressors (humidity, dropout, corrosion, sampling, wave, sabotage) are applied only to role-matched sensors during corpus generation and Stage-2 views (`src/data/augmentation.py`, Table 3.9b matrix). Deployment stresses (packet loss, outage drift) are **additional** and independent of the training augmentations.

The Mac CPU exploratory runs (`results/nadip_mac_cpu_multiseed`) used a reduced architecture and short schedules; they are labelled exploratory and must not be treated as dissertation-scale results. Group-wise splits show zero leakage (confirmed by the provided inventory).

## Recommendations for additional robustness experiments

1. Run `python scripts/deployment_sim.py` on the full protocol (or the Mac CPU config) and archive the resulting `deployment.json` + ONNX models.
2. Stress-test recovery under correlated multi-channel drift and non-stationary missingness patterns observed in real SCADA traces (when operator data become available).
3. Measure recovery when the XGBoost stage is also periodically refreshed or when only the transformer is adapted.
4. Profile peak memory and FLOPs during the EWC fine-tune on the target edge hardware.
5. Ablate `ewc_lambda` and buffer size to quantify the stability–plasticity trade-off.

All existing checkpoints, validation results, and raw data remain untouched.

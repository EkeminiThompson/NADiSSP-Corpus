# Objective 4 close-out — robustness and generalisability

**Close-out date:** 8 December 2026  
**Status:** **COMPLETE within the computational robustness and deployment-feasibility scope**

## 1. Objective and completion interpretation

Objective 4 was to validate the robustness and generalisability of the proposed framework under operational conditions representative of Nigeria's oil and gas sector.

The completed study evaluates that objective computationally, using benchmark-derived operational stressors, group-disjoint evaluation, simulated outage/recovery, host inference measurements and model-export checks. The Nigerian operating context is represented through configured stress scenarios; it is not represented by independently collected Nigerian operator telemetry.

The objective is therefore closed as a **computational robustness and deployment-feasibility evaluation**. This is not a claim that production deployment, edge-device qualification or independent Nigerian field generalisability has been achieved.

## 2. Completed evidence

| Evaluation component | Completed evidence | Interpretation |
|---|---|---|
| Within-dataset generalisation | Group-disjoint evaluation design with unseen groups held out | Supports within-dataset generalisation assessment; does not establish external operator generalisation |
| Packet-loss and operational stress | Benchmark-derived packet-loss and input degradation simulation | Controlled stress-test evidence, not field-observed telemetry |
| Outage and recovery | Three-seed outage/EWC simulation (seeds 42–44) | Mixed result: seeds 42 and 43 did not meet validation recovery tolerance; seed 44 met it at epoch 2 |
| Full inference path on host CPU | PyTorch-plus-XGBoost inference benchmark | Mean 11.735 ms, p50 11.678 ms, p95 12.779 ms, 85.22 sequences/s, peak process RSS 433.29 MB |
| ONNX portability | FP32 parity and latency for Transformer/Weibull neural component, seeds 42–44 | Numerical parity established for this component only; XGBoost is not exported |
| Artifact integrity | 91/91 SHA-256 entries verified; ten-seed metadata consistency audit passed for the audited configuration | Establishes archive integrity and metadata consistency, not predictive performance or field validity |
| Serving implementation | API preprocessing, alert levels, 72-hour cache fallback and JSONL feedback buffer implemented and unit-tested | Software capability evidence; not a production security, load or monitoring qualification |

## 3. Results that must remain visible

The outage/EWC result is mixed. Two of the three tested seeds did not reach the specified recovery tolerance within the tested adaptation schedule. This is a substantive finding about the limits of the tested recovery procedure. It must not be converted into a claim of reliable recovery or hidden by reporting only the successful seed.

The host CPU result is a measurement on the tested Mac environment. It must not be represented as Jetson, Raspberry Pi, A100 or other target-edge performance. The ONNX result covers only the Transformer/Weibull neural component and does not include XGBoost.

## 4. Explicit limitations and future validation

The following were not completed and are not claimed:

- Full neural-plus-XGBoost ONNX export/parity.
- INT8 accuracy and latency evaluation.
- Intended edge-device measurements for latency, memory, throughput, power and thermal behaviour.
- Production security, sustained-load, monitoring and operational acceptance testing.
- Independent validation on approved Nigerian oil-and-gas operator telemetry and maintenance records.
- Operator-calibrated economic impact.

These items require access to target hardware, governed operator data, appropriate approvals and an independent validation protocol. They are external-validation extensions beyond the completed computational evaluation.

## 5. Canonical evidence

- Deployment results and measurements: [deployment evaluation report](deployment_evaluation_report.md).
- Raw deployment and CPU benchmark outputs, configuration, provenance and checksums: [raw artifact archive](raw_artifacts_20261205/).
- Checkpoint integrity and metadata: [checkpoint archive integrity audit](CHECKPOINT_ARCHIVE_INTEGRITY_AUDIT_20261207.md).
- Repository-wide objective status: [objective completion matrix](../OBJECTIVE_COMPLETION_MATRIX.md).
- Thesis claim mapping: [thesis evidence index](../evidence/THESIS_EVIDENCE_INDEX.md).

## 6. Final disposition

**Objective 4: COMPLETE — computational robustness and deployment-feasibility evaluation.**

The completed evidence answers the computational evaluation component of the objective, including its limitations and mixed findings. The result does not imply production readiness or independently demonstrated generalisability to Nigerian operator assets. Thesis reporting must preserve that distinction.

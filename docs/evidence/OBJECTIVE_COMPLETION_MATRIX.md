# PhD objective completion matrix

This matrix records evidence status, not aspirational implementation. “Implemented” does not mean “experimentally demonstrated”.

| Objective | Required evidence | Repository status | What remains before closure |
|---|---|---|---|
| O1 — Characterise heterogeneous assets and domain shift | Dataset provenance, missingness, distribution/representation diagnostics, group-disjoint split audit | **Partially evidenced**: corpus audit and legacy diagnostics committed | Corrected-v7 diagnostics beyond the preprocessing audit; independent raw-data/provenance verification; ESPset raw data and licensing; explain 3W channel observability and simulated shortcut |
| O2 — Develop transfer-learning/domain-adaptation framework | Reproducible model, controlled baselines, matched-seed component ablations, corrected confirmatory evaluation | **Implemented; reduced-scale legacy evaluation complete; corrected confirmatory evaluation outstanding** | Run v7 14×10 matrix and v7c sensitivity matrix at the approved protocol scale; complete independent baselines, corrected bootstrap, Holm-adjusted contrasts and representation diagnostics |
| O3 — Evaluate predictive performance and reliability | Held-out metrics, uncertainty, subgroup/dataset analyses, calibration and robustness | **Evidence audit/extraction package complete; empirical objective remains partially evidenced** | Corrected-v7 performance; group bootstrap and subgroup analyses tied to corrected full-scale checkpoints; calibration/threshold analysis; robustness under defensible perturbations; avoid pooling incompatible tasks. The completed Objective 3 audit package is archival/claims-defensibility evidence, not a substitute for these model evaluations. |
| O4 — Assess deployment feasibility and operational relevance | Export/parity, latency, throughput, memory, fault handling, target hardware and field evaluation | **Partially implemented / host-only evidence** | Run corrected deployment evaluator; verify full ensemble serving; collect edge hardware measures; security/monitoring/load tests; operator workflow and approved field validation |

## Cross-cutting gates

| Gate | Status | Closure evidence |
|---|---|---|
| Reproducible code and CI | **PASS on current `main`**: run 645 (`47643430698`) for `0871490e487140c364c2ec6312d4ac59ef23c843`; test job and completion-audit artifact completed | Keep CI green on subsequent changes and preserve exact run metadata |
| Legacy run reproducibility | 140/140 reloads; max metric difference 0.0 | Objective 3 evidence package committed under `experiments/objective3_evidence_extraction_v1/`; durable repository files include manifest, extracted metrics, summary, report and checksums. This is legacy reduced-scale reproduction, not corrected-v7 confirmation. |
| Corrected corpus identity | v7 and v7c fingerprints recomputed = recorded | Rebuild independently from licensed raw data and verify checksums |
| Corrected experiment completion | Not complete in repository; execution ledger reports 0/280 | Seed-level manifests, predictions, aggregate, checkpoints and checksums for both profiles |
| Explainability | No completed TreeSHAP result artifact verified | Final model/checkpoint, stable feature map, held-out background data, grouped explanations and stability analysis |
| Ethics and field data | Not available | Institutional approval, operator permission, data governance and independent facility cohort |
| Dissertation traceability | Partial alignment matrix exists | Map every thesis claim/table/figure to code, config, raw source and committed result artifact |

## Rules for marking an objective complete

- Software implementation alone is not sufficient for an empirical objective.
- A smoke test is not a full experiment.
- Re-loading old checkpoints is not retraining from scratch.
- Simulated targets are not field observations.
- A host benchmark is not an edge-device benchmark.
- An absent artifact is “not evidenced”, not “passed”.

## Objective 4 status clarification — 7 December 2026

**Status: partially evidenced; not complete.** The 7 December archive commit preserves the raw deployment simulation and CPU benchmark outputs, experiment configuration, provenance and SHA-256 manifest in `docs/objective4/raw_artifacts_20261205/`. The separate checkpoint archive-integrity audit also passed (91/91 SHA-256 entries and metadata checks for seeds 42–51). These are completed archival and integrity tasks; neither is evidence that the full Objective 4 research objective has been satisfied.

The available deployment evidence is bounded to benchmark-derived windows with simulated packet loss, drift and outage conditions, plus host-machine CPU/ONNX measurements. In the three-seed outage/EWC simulation, seeds 42 and 43 did not meet the defined validation recovery tolerance within the tested adaptation schedule; seed 44 met it at epoch 2. This mixed result does not establish reliable recovery across seeds. ONNX parity covers the Transformer/Weibull neural component only; XGBoost is not included in that export. INT8 performance and intended edge-device performance have not been measured.

**Outstanding before Objective 4 can be marked complete:** corrected-model deployment evaluation with reproducible end-to-end ensemble parity and serving measurements; measured latency, memory, throughput, power and thermal behaviour on the intended deployment hardware; operational/security/load and monitoring assessment; and independent, appropriately approved Nigerian operator-data/field validation with a defined protocol. Any thesis statement must distinguish host benchmark results and benchmark-derived simulation from edge deployment and Nigerian field evidence.

This status note supersedes any earlier wording in this document that describes raw outputs as still unarchived or implies that the deployment simulation alone completes Objective 4. It does not invalidate the reported measurements; it narrows their interpretation to the evidence actually obtained.


## Research evidence update — 7 December 2026

The current evidence inventory has expanded since the earlier matrix snapshot. Objective A's corrected-v7 and v7c full-group domain-shift analyses and deterministic replay archive are complete. Objective 3's audit/extraction deliverable is complete (13/13 sources, 11/11 checks, 140/140 legacy reduced-scale checkpoint reloads and zero differences across 560 metric comparisons). Objective 4's raw deployment archive and 91-entry checkpoint integrity audit are complete as preservation tasks only. A separate ESPset LOPO spectral classification result is archived (5,737 spectra, 11 pumps; engineered-feature XGBoost AUPRC 0.862, 95% pump-cluster CI 0.801–0.917).

These additions do not change the central empirical closure gates: the corrected-v7 140-run primary matrix and corrected-v7c 140-run sensitivity matrix remain outstanding; the broader predictive-performance objective remains partially evidenced; and Nigerian operator-data/field validation, full ensemble deployment validation and intended edge-device testing have not been performed. See `docs/RESEARCH_ACCOMPLISHMENTS_20261207.md` and the canonical per-objective status files.

# PhD objective completion matrix

This matrix records evidence status, not aspirational implementation. “Implemented” does not mean “experimentally demonstrated”.

| Objective | Required evidence | Repository status | What remains before closure |
|---|---|---|---|
| O1 — Characterise heterogeneous assets and domain shift | Dataset provenance, missingness, distribution/representation diagnostics, group-disjoint split audit | **Partially evidenced**: corpus audit and legacy diagnostics committed | Corrected-v7 diagnostics beyond the preprocessing audit; independent raw-data/provenance verification; ESPset raw data and licensing; explain 3W channel observability and simulated shortcut |
| O2 — Develop transfer-learning/domain-adaptation framework | Reproducible model, controlled baselines, matched-seed component ablations, corrected confirmatory evaluation | **Implemented; reduced-scale legacy evaluation complete; corrected confirmatory evaluation outstanding** | Run v7 14×10 matrix and v7c sensitivity matrix at the approved protocol scale; complete independent baselines, corrected bootstrap, Holm-adjusted contrasts and representation diagnostics |
| O3 — Evaluate predictive performance and reliability | Held-out metrics, uncertainty, subgroup/dataset analyses, calibration and robustness | **Legacy exploratory evidence available** | Corrected-v7 performance; group bootstrap; per-dataset and subgroup results; calibration/threshold analysis; robustness under defensible perturbations; avoid pooling incompatible tasks |
| O4 — Assess deployment feasibility and operational relevance | Export/parity, latency, throughput, memory, fault handling, target hardware and field evaluation | **Partially implemented / host-only evidence** | Run corrected deployment evaluator; verify full ensemble serving; collect edge hardware measures; security/monitoring/load tests; operator workflow and approved field validation |

## Cross-cutting gates

| Gate | Status | Closure evidence |
|---|---|---|
| Reproducible code and CI | **PASS on current `main`**: run 645 (`47643430698`) for `0871490e487140c364c2ec6312d4ac59ef23c843`; test job and completion-audit artifact completed | Keep CI green on subsequent changes and preserve exact run metadata |
| Legacy run reproducibility | 140/140 reloads; max metric difference 0.0 | Durable archive location and independent clean-environment reproduction |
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

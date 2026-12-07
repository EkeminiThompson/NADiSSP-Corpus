# Objective 3 — held-out evidence audit and claims-defensibility report

**Audit status: COMPLETE — 7 December 2026.**  
**Scientific scope limitation: full-scale confirmatory evaluation and Nigerian field validation remain outstanding.**

## Audit question

Independently audit the held-out experimental evidence and determine whether the performance claims in the thesis are defensible.

## Decision

The audit is complete. The evidence supports reporting observed performance differences in the archived benchmark-derived experiments, with explicit scale, uncertainty and provenance qualifications. It does **not** support an unqualified claim that the proposed framework has established full-scale superiority, robust domain adaptation, or generalisation to Nigerian oil-and-gas facilities.

The defensible thesis position is therefore a qualified one: report the observed reduced-scale benchmark results and their uncertainty; distinguish component effects from the combined model; retain null/mixed findings; and state that full-scale v7/v7c confirmatory evaluation and Nigerian operator-data validation have not yet been completed.

## Evidence inspected

The extraction package read all 13 expected evidence sources and found no missing files. All 11 extraction checks passed. The package is preserved at `experiments/objective3_evidence_extraction_v1/`, including the JSON summary, CSV manifest, CSV metrics table, Markdown report and SHA-256 checksums.

| Evidence item | Verified finding | Interpretation boundary |
|---|---|---|
| Reduced-scale ablation | 14 variants × 10 seeds (42–51); experiment fingerprint `3001b000a84af1f8ab6f3dcca9194a6a37312731b2335728bc91482b7d3f6764` | Historical reduced-scale evidence; not corrected-v7 full-scale confirmation |
| Checkpoint reload audit | 140/140 runs reproduced; 560 metric differences checked; all zero within tolerance 0.0001 | Deterministic reload reproducibility, not independent replication |
| Group bootstrap | 1,000 group-bootstrap replicates; 307 groups; 2,859 held-out rows; ten training seeds | Conditional uncertainty for the recorded reduced-scale experiment; contrasts are not multiplicity-adjusted |
| Combined model vs source-only Transformer | AUPRC difference 0.06484 (95% CI 0.03106–0.10214); F1 difference 0.05002 (0.01614–0.08716); RUL-RMSE improvement-oriented difference 5.56192 (4.42899–6.64415) | Positive values favour the treatment; this is a combined, non-single-factor contrast |
| GRL added to pretrained Transformer | AUPRC −0.02849 (−0.05568–0.00261); F1 −0.02437 (−0.04747–−0.00022); RUL-RMSE improvement-oriented difference −0.97813 (−1.59866–−0.34052) | Does not show a consistent benefit from adding GRL alone |
| SimCLR added to pretrained Transformer | AUPRC −0.01791 (−0.04920–0.02445); F1 −0.03604 (−0.05707–−0.01050); RUL-RMSE improvement-oriented difference −1.41878 (−2.24058–−0.51149) | Does not support a general SimCLR benefit in this reduced-scale contrast |
| Weibull added to GRL-only | AUPRC +0.07379 (0.01400–0.12199); F1 +0.06067 (0.00433–0.10320); RUL-RMSE improvement-oriented difference +5.63828 (4.67766–6.57740) | Positive component contrast in this historical experiment; requires corrected full-scale confirmation |
| AI4I static benchmark | 10,000 rows, ten seeds; AUPRC 0.7260 (95% CI 0.6658–0.7862) | Separate static/tabular classification; downloaded third-party mirror bytes were not verified against UCI |
| Input-space diagnostics | Composite MMD 0.4101; W1 0.8518; Sinkhorn 2.8999 | Fixed subsampling seed makes repeated per-seed values identical; zero-width intervals are not uncertainty estimates |
| Window variability | 56 channel/domain rows | Descriptive diagnostic |
| Training dynamics | 14 variants | Reduced-scale training behaviour |
| Full-scale runtime estimate | Explicitly labelled `planning_estimate_not_a_result` | Planning only; not experimental evidence |

The group-bootstrap sign convention is “positive favours treatment”; reported intervals are not multiplicity-adjusted. The combined full-model contrast cannot isolate the contribution of any single component.

A separate three-seed held-out audit recorded observed improvements but wide, overlapping intervals; domain-alignment evidence was mixed, with MMD/Sinkhorn intervals including zero, a high external-domain discriminator and a near-chance model discriminator. These findings do not establish statistically reliable superiority or successful domain invariance.

## Claims decision

| Potential thesis claim | Audit decision |
|---|---|
| The complete framework showed an observed advantage over a source-only Transformer in the archived reduced-scale benchmark experiment | Defensible only with the reported point estimates, intervals, scale and non-multiplicity-adjusted qualification |
| GRL alone improves predictive performance | Not supported by the archived reduced-scale contrast |
| SimCLR alone improves predictive performance | Not supported by the archived reduced-scale contrast |
| Weibull modelling improved the GRL-only variant in the archived reduced-scale experiment | Supported within that experiment; not yet confirmed at corrected full scale |
| The framework has established full-scale superiority | Not established |
| The framework has been validated on Nigerian operator telemetry or real Nigerian facilities | Not established; the target domain is benchmark-derived and simulated |
| AI4I results corroborate temporal RUL performance | Not valid; AI4I is a separate static/tabular task |
| Checkpoint reloads independently replicate the model training experiment | Not valid; they establish deterministic reload agreement for the recorded runs |

## Outstanding work (not part of this completed audit)

1. Complete and audit the corrected-v7 14-variant × 10-seed matrix.
2. Complete and audit the separate corrected-v7c 14-variant × 10-seed sensitivity matrix.
3. Generate the full-scale matched-seed, multiplicity-adjusted and held-out group-bootstrap comparisons from those matrices.
4. Re-evaluate explainability and deployment using final, audited checkpoints.
5. Obtain appropriately governed Nigerian operator data and conduct external validation before making field-generalisation claims.

## Reproducibility and archive

- Evidence summary: `experiments/objective3_evidence_extraction_v1/objective3_evidence_summary.json`
- File manifest: `experiments/objective3_evidence_extraction_v1/objective3_file_manifest.csv`
- Metrics table: `experiments/objective3_evidence_extraction_v1/objective3_metrics.csv`
- Extraction report: `experiments/objective3_evidence_extraction_v1/OBJECTIVE3_EVIDENCE_EXTRACTION.md`
- Checksums: `experiments/objective3_evidence_extraction_v1/SHA256SUMS.txt`

**Completion statement:** Objective 3's independent held-out evidence audit and thesis-claims defensibility assessment are complete and archived. This completion records the audit deliverable and its conclusions; it does not waive the outstanding full-scale confirmatory or external-validation requirements.


## Evidence package archival update — 7 December 2026

The two structured extraction tables are now committed on the repository `main` branch:

- `experiments/objective3_evidence_extraction_v1/objective3_file_manifest.csv`
- `experiments/objective3_evidence_extraction_v1/objective3_metrics.csv`

They are included alongside `objective3_evidence_summary.json`, `OBJECTIVE3_EVIDENCE_EXTRACTION.md` and `SHA256SUMS.txt`. PR #44 merged the tables in commit `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`. The Colab software test suite passed 204 tests with 36 warnings. This completes evidence extraction and archival; it does not complete corrected-v7/v7c full-scale confirmatory evaluation or Nigerian operator-data/field validation.

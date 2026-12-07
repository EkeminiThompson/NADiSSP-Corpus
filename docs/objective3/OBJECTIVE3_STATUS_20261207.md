# Objective 3 status — evidence audit, extraction and archival

**Status as of 7 December 2026: AUDIT / EXTRACTION / ARCHIVAL COMPLETE.** This status does not declare the broader empirical predictive-performance objective complete.

## Completed deliverable

The independent held-out evidence audit and claims-defensibility review is complete. The extraction process read all 13 expected source files and passed all 11 validation checks.

The committed package is:

`experiments/objective3_evidence_extraction_v1/`

| File | Purpose |
|---|---|
| `objective3_evidence_summary.json` | Machine-readable summary of audit findings |
| `objective3_file_manifest.csv` | Inventory of source and extracted evidence files |
| `objective3_metrics.csv` | Extracted metric records and provenance fields |
| `OBJECTIVE3_EVIDENCE_EXTRACTION.md` | Human-readable extraction and validation report |
| `SHA256SUMS.txt` | Integrity manifest |

The two CSV tables were merged to `main` through [PR #44](https://github.com/EkeminiThompson/NADiSSP-Corpus/pull/44), merge commit `0e9fb0b0ca6061d061c1a6615fbb2497c9012be1`.

## Verified audit results

- Expected source files read: 13/13.
- Evidence validation checks passed: 11/11.
- Reduced-scale experiment: 14 variants × 10 seeds (42–51).
- Checkpoint reload reproduction: 140/140 runs.
- Metric comparisons: 560; non-zero differences: 0.
- Group-bootstrap evidence: 1,000 replicates, 307 groups and 2,859 rows.
- Colab software test suite on the synced branch: 204 passed, 36 warnings.

## Interpretation boundary

This package audits and preserves existing evidence. The 140-run checkpoint reload is for the historical reduced-scale experiment, not a corrected-v7 full-scale training matrix. The pooled reduced-scale result is exploratory; the CMAPSS-only contrast is uncertain, and the package does not establish a general independent benefit from GRL or SimCLR.

The audit does not establish:
- corrected-v7 primary 140-run confirmatory results;
- corrected-v7c sensitivity 140-run results;
- full-scale empirical superiority or calibrated predictive reliability;
- Nigerian operator-data or independent field validation;
- edge-device or production deployment readiness.

## Remaining empirical work

1. Complete and audit the corrected-v7 primary matrix (14 variants × 10 seeds).
2. Complete and audit the separate corrected-v7c sensitivity matrix (14 × 10).
3. Run matched-seed, per-dataset, multiplicity-adjusted and test-group uncertainty analyses on those corrected results.
4. Complete final-checkpoint explainability and corrected-model deployment evaluation.
5. Obtain governed, appropriately approved Nigerian operator telemetry before making field-validation claims.

## Thesis reporting instruction

Cite the committed extraction package for audit and provenance statements. Label the historical ablation as reduced-scale exploratory evidence. Do not present the audit as corrected-v7/v7c confirmatory performance or Nigerian field validation.

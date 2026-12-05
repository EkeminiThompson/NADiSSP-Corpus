# Target-Parent Integrity Audit (Verified)

**Corpus**: `data/processed_candidate_v5/corpus.npz`  
**Date verified**: 2026-12-05  
**Status**: PASS (independent audit)

## Counts

| Quantity | Value |
|---|---|
| Target rows (domain = 1) | 14 000 |
| Unique parent source rows | 7 351 |
| Source rows with `base = -1` | all source-domain rows |

## Integrity checks (all PASS)

1. All target `base` indices are within source corpus bounds.
2. All referenced parents are source-domain rows (domain = 0).
3. Parent and target dataset IDs match.
4. Parent and target group IDs match.
5. Parent and target split assignments match.

## Field semantics

| Field | Meaning | Notes |
|---|---|---|
| `base` | Parent source-row index | Integer index into the corpus. Source rows use sentinel `-1`. Target rows store the index of the clean source window from which they were derived. Multiple target rows may reference different source rows that share the same `group`. |
| `group` | Asset / engine / well identifier | Preserves the physical (or artificial) grouping unit used for train/val/test assignment. Never split across folds. |

## Interpretation

Target-domain observations are **simulated, source-derived augmented views** produced by applying NigerianAugmentor stressors to public-benchmark windows. They are **not** independent Nigerian field measurements and **not** authentic Nigerian operational telemetry.

This audit confirms internal consistency of the parent linkage and group/split alignment. It does **not** constitute evidence of Nigerian field generalisation.

No corpus files, evaluation metrics, or checkpoints were modified as a result of this audit.

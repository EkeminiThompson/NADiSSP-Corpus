# Objective 3 — Evidence Extraction and Archival Report

- Generated (UTC): 2026-12-07T11:37:48.405915+00:00
- Evidence checks passed: 11/11
- Evidence checks not passed: 0

## 1. Extraction status

The existing Objective 3 evidence sources were successfully extracted,
checked and assembled into a structured evidence package.

This report records evidence extraction and archival readiness.
It does not claim that the full-scale confirmatory evaluation or
Nigerian operator-data validation has been completed.

## 2. Validation checks

| Check | Status | Detail |
|---|---|---|
| All expected source files readable | PASS | 13/13 read; missing=[] |
| Reduced-scale ablation contains 14 variants | PASS | aggregate variants=14; manifest variants=14 |
| Reduced-scale ablation records ten seeds | PASS | seeds_requested=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51] |
| Checkpoint reload reproduced 140 runs | PASS | reproduced=140; rows=140 |
| Checkpoint reload metric differences are all zero | PASS | compared differences=560; nonzero=0 |
| AI4I static benchmark has ten seeds | PASS | rows=10000; seeds=10 |
| Group-bootstrap output records 1,000 replicates | PASS | replicates=1000; groups=307; rows=2859 |
| Window variability diagnostic has 56 channel/domain rows | PASS | rows=56 |
| Training dynamics covers 14 variants | PASS | variants=14 |
| AI4I provenance limitation recorded | PASS | third-party mirror; UCI was unreachable, so bytes are not verified against the publisher (10000 rows, 339 failures match) |
| Full-scale CPU estimate explicitly labelled as planning | PASS | kind=planning_estimate_not_a_result |

## 3. Evidence included

- Reduced-scale ablation: 14 variants across ten seeds (42–51).
- Checkpoint reload reproducibility: 140 runs; 560 compared metric
  differences, all zero.
- AI4I static tabular benchmark: 10,000 rows and ten seeds.
- Group-bootstrap analysis: 1,000 replicates.
- Window variability diagnostic: 56 channel/domain rows.
- Training dynamics: 14 variants.
- Objective 1 input-space and representation diagnostics.
- Objective 2 readiness evidence.

## 4. Interpretation and limitations

### Reduced-scale evaluation

The 140-run ablation and checkpoint reload results establish
reproducibility for the recorded reduced-scale experiments.
They must not be represented as full-scale confirmatory results.

### AI4I benchmark

The AI4I benchmark is a separate static tabular experiment.
Its source was a third-party mirror because UCI was unreachable;
the downloaded bytes were not verified against the publisher.
It must remain separate from temporal RUL results.

### Bootstrap and diagnostics

The group-bootstrap output provides uncertainty estimates for the
recorded contrasts. Interpret each contrast using its documented
subtraction direction. Input-space and representation diagnostics
are descriptive and should not be treated as independent-seed
uncertainty estimates where fixed subsampling was used.

### Full-scale and field validation

The full-scale CPU runtime estimate is a planning estimate, not
an empirical result. Full-scale confirmatory evaluation and
validation using Nigerian operator data remain outstanding.

## 5. Completion decision

**Complete:** existing evidence extraction, validation checks and
evidence-package preparation.

**Not established by this package:** full-scale confirmatory
performance, empirical superiority at full scale, or Nigerian
field/operator-data validation.

## 6. Package files

- `objective3_evidence_summary.json`
- `objective3_file_manifest.csv`
- `objective3_metrics.csv`
- `OBJECTIVE3_EVIDENCE_EXTRACTION.md`
- `SHA256SUMS.txt`

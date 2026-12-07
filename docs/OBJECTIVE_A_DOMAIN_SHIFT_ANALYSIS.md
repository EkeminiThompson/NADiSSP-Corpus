# Objective A: reproducible domain-shift analysis

Run this after building or restoring the corrected v7 corpus. The analysis is limited to source-training and target-training partitions and compares source and target separately within each dataset.

## Reproduction commands

```bash
python scripts/analyse_domain_shift.py \
  --processed-dir data/processed_v7 \
  --output-dir results/objective_a_domain_shift_v7 \
  --datasets cmapss w3 --permutations 1999 \
  --mmd-max-groups 0 --seed 42

python scripts/analyse_domain_shift.py \
  --processed-dir data/processed_v7c \
  --output-dir results/objective_a_domain_shift_v7c \
  --datasets cmapss w3 --permutations 1999 \
  --mmd-max-groups 0 --seed 42
```

## Outputs

- `feature_shift.csv`: per-channel window-mean KS statistic and unadjusted p-value, Benjamini-Hochberg q-value, Wasserstein-1 distance, and source-quantile PSI.
- `multivariate_domain_shift.json`: group-level multivariate representation comparison using paired RBF-MMD permutation testing and group-disjoint domain-classifier AUC.
- `raw_missingness.csv`: raw 3W missingness recorded by the loader before imputation.
- `domain_shift_report.md`: corpus fingerprint, analysis population, outputs and interpretation safeguards.

The multivariate representation contains per-channel window mean, standard deviation, 10th percentile, 90th percentile and linear trend. Source and target windows are averaged within physical group before multivariate inference. MMD permutations swap source/target labels within each matched group. All matched groups are used when `--mmd-max-groups 0`; any capped run must be explicitly labelled as a resource-constrained sensitivity analysis. The domain classifier uses GroupShuffleSplit so windows from a physical group cannot appear in both training and test folds.

## Validated results — 7 December 2026

The v7 primary and v7c sensitivity analyses completed successfully. Each dataset/representation analysis used all matched groups and 1,999 paired group-label permutations.

| Corpus | Dataset | Matched groups | MMD² | p-value | Classifier AUC mean | AUC SD |
|---|---|---:|---:|---:|---:|---:|
| v7 | CMAPSS | 873 | 0.2494066276063081 | 0.0005 | 1.000000 | 0.000000 |
| v7 | 3W | 151 | 0.011930375270203904 | 0.0005 | 0.9965373961 | 0.0047476832 |
| v7c | CMAPSS | 873 | 0.2494066276063081 | 0.0005 | 1.000000 | 0.000000 |
| v7c | 3W | 151 | 0.7633234891711993 | 0.0005 | 0.9942520776 | 0.0120933640 |

Each classifier used five valid group-disjoint splits. The audit independently counted 899 source and 873 target CMAPSS groups (873 matched), and 159 source and 151 target 3W groups (151 matched), in both corpora.

## Reproducibility validation

The complete validation and deterministic replay audit passed on 7 December 2026:
- Both original output directories contained the expected four output files.
- Both corpora contained the expected arrays and recorded fingerprints: v7 `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`; v7c `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb`.
- The replay used the same script, seed 42, datasets, 1,999 permutations and no group cap, writing to separate timestamped output directories.
- All four JSON metric summaries reproduced exactly.
- Both `feature_shift.csv` and `raw_missingness.csv` reproduced for each corpus.
- CMAPSS v7/v7c MMD² and p-values agreed, and CMAPSS feature-level outputs were identical.
- The 3W raw MMD² values were deliberately not compared across v7/v7c because the feature representations differ.

Audit provenance recorded the Colab checkout commit `f822a16fa1fb377ca757a72079132b85eeb2350e` and analysis-script SHA-256 `79b6f29caf3c2c835010f2457d16726034b01f7ee9b2855286cdaf9163fe4f41`. The report was written to `results/objective_a_validation_report_20261207_082935.txt`; replay directories were `results/objective_a_validation_replay_v7_20261207_082935/` and `results/objective_a_validation_replay_v7c_20261207_082935/`.

**Archival status:** complete. Original outputs, replay outputs, validation report, analysis script, corpus metadata, provenance and SHA-256 checksums are committed under `results/objective_a_archive_20261207/`. The archive commit was pushed to this branch as `a9ff76d394ac03404db88fdb0d3a613efae891b7`. The full processed corpus arrays are intentionally excluded.

## Statistical interpretation

The plus-one permutation p-value has minimum resolution `1/(B+1)`. With 1,999 permutations, the minimum reportable value is 0.0005. Thus p=0.0005 is the permutation resolution floor, not p=0 and not evidence that the true probability is exactly zero.

A high domain-classifier AUC indicates source/target separability. It does not by itself establish predictive degradation, successful adaptation, or predictive-maintenance accuracy. The raw MMD² values for 3W v7 and v7c are not directly comparable because their feature representations differ.

## Scientific boundaries

1. The corpus target domain is generated by stressor augmentation of benchmark source windows. It is not operator telemetry from Nigeria.
2. Results are calculated separately for CMAPSS and 3W. Sensor columns from unrelated datasets are not pooled.
3. AI4I is a static product-instance table and ESPset is frequency-domain data. They require modality-specific analyses and are not treated as time series here.
4. KS tests operate on window-level summaries; windows within a physical group are dependent. Treat their p-values as descriptive, even after feature-family BH adjustment.
5. A high domain-classifier AUC means the sampled domains are distinguishable. It does not demonstrate adaptation benefit.
6. These analyses quantify benchmark and simulated-domain differences; they do not establish Nigerian field generalisability.
7. Run v7 and v7c separately. Do not pool their outputs.

## MMD sampling and permutation settings

The MMD statistic uses all matched equipment groups by default; it does not silently subsample at 300 groups. The result records available and sampled group counts. For an explicitly capped sensitivity run, pass `--mmd-max-groups 300` and report that cap. The paired label-swap test assumes source and target group summaries are valid matched pairs and exchangeable under the null.

## Focused tests

```bash
python -m pytest -q tests/test_domain_shift_analysis.py
```

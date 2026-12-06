# 3W preprocessing: diagnosis, correction and decision rules

Written and committed **before** any model was trained on the corpora below.

## Diagnosis (corpus `b1ee341a…`, raw 3W series)

| Cause | Evidence | Classification |
|---|---|---|
| Never-observed samples were stored as raw 0 and fitted/z-scored like measurements | P-JUS-CKGL never observed in 63% of windows, QGL in 72% | **Defect** |
| Between-well level dominates | median within-window SD of observed, varying windows is about 1e-5 to 4e-4 of the global SD | Data property |
| Frozen readings in the source data | 2–52% of observed windows exactly constant, by channel | Data property |
| IQR clipping flattens some windows | P-MON-CKP 10%, QGL 5% | Minor |
| Stressors scale with the absolute level (±5–8% of baseline, as configured) | simulated-target within-window variation exceeds clean variation by orders of magnitude | **Design property of the simulation**, not changed |

CMAPSS is unaffected: it has no missing values and its arrays are bit-identical in all three corpora.

## Corpora

| Id | Config | Fingerprint | Role |
|---|---|---|---|
| v6 | `reduced_cpu_ablation.yaml` | `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` | legacy; existing results preserved |
| v7 | `corpus_v7_missing_aware.yaml` | `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | **corrected primary** |
| v7c | `corpus_v7_window_centred.yaml` | `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | sensitivity only |

All non-feature arrays (windows, labels, groups, splits, stressor flags) are identical across the three.

## Decision rules (fixed in advance)

1. v7 replaces v6 as the primary corpus because it fixes a defect, **whatever the results are**.
2. v7c is never promoted on the basis of its scores. It tests whether conclusions depend on the representation.
3. All 14 variants, seeds 42–51, same reduced model and schedules as the v6 run.
4. The 3W claim "full NADIP beats the source-only Transformer on target AUPRC" survives only if, on v7, both the
   across-seed 95% interval and the test-group bootstrap interval exclude zero. It is also reported whether the
   source-only model is above the failure prevalence.
5. The test split has been used before; every number remains exploratory.

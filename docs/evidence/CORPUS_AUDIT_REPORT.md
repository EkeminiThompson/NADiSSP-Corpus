# Corpus audit: legacy, corrected (v7) and window-centred (v7c)

Recomputed by `python scripts/audit_corpora_v7.py --corpus legacy=… --corpus v7=… --corpus v7c=… --out experiments/20261206_corpus_audit_v1`
(machine-readable: `experiments/20261206_corpus_audit_v1/corpus_audit.json`, checksummed). Decision rules were fixed before any model
trained on v7/v7c: `docs/PREPROCESSING_CORRECTION_20261206.md`.

## Identities

| Corpus | Config | Fingerprint (recomputed = recorded) | Role |
|---|---|---|---|
| legacy | `configs/reduced_cpu_ablation.yaml` | `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d` | earlier results |
| v7 | `configs/corpus_v7_missing_aware.yaml` | `d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f` | corrected primary |
| v7c | `configs/corpus_v7_window_centred.yaml` | `1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb` | sensitivity only |

The legacy corpus was **rebuilt from the raw data with the new code** and reproduced `b1ee341a…` exactly (new options default to the legacy behaviour).
Raw data: Petrobras 3W 2.0.0 (git `bfa7a648…`), NASA C-MAPSS mirror (git `ed40e40e…`).

## What differs

| | legacy | v7 | v7c |
|---|---|---|---|
| 3W never-observed samples | raw 0, fitted and z-scored as measurements | excluded from fitted statistics; stored as 0 in normalised units (the source-train mean) | same as v7 |
| 3W scaling | per-channel z-score, IQR clip | same, fitted on observed samples only | per-window mean removed; scaled by pooled within-window residual RMS; clipped at ±10 |
| C-MAPSS | unchanged | **bit-identical** | **bit-identical** |
| Labels, groups, splits, target parent links, stressor flags | | **identical** (13 of 13 non-feature arrays) | identical, plus extra array `w3_level` |

"Never observed" means a channel absent from the series, or before its first valid reading. Later gaps are forward-filled from real readings (unchanged).

## Isolation and leakage checks (all three corpora)

| Check | Result |
|---|---|
| Fitted statistics use source-domain **training** rows only | by construction; 5,532 C-MAPSS and 1,409 3W rows fit, 12,068 and 4,991 rows excluded |
| Any group (engine/well/simulation) in more than one split | 0 of 1,285 C-MAPSS groups; 0 of 242 3W groups |
| Target view in a different split or group from its source parent | 0 of 9,600 (C-MAPSS) and 0 of 4,400 (3W) |
| Splits | 16,723 train / 2,379 validation / 4,898 test windows |
| 3W provenance by split (groups real/simulated) | train 20/139, validation 7/21, test 12/43 |
| Source-train failure prevalence | C-MAPSS 12.3%, 3W 18.5% |

The evaluation test split was used in earlier work, so all test-split numbers remain exploratory.

## 3W missingness (the defect)

Fraction of raw samples missing / series where the channel is never observed (of 2,208 series): P-PDG 12% / 295, P-TPT 6% / 159, T-TPT 15% / 299,
P-MON-CKP 17% / 397, T-JUS-CKP 23% / 557, **P-JUS-CKGL 63% / 1,369, QGL 73% / 1,613**.
Legacy stored all of those as raw 0 and let them shape the mean and scale.

## What the corrected corpus does and does not fix

Median within-window SD in normalised units, 3W channels in the order P-PDG, P-TPT, T-TPT, P-MON-CKP, T-JUS-CKP, P-JUS-CKGL, QGL:

| Corpus | Source (clean) | Target (simulated stressors) |
|---|---|---|
| legacy | 0, 0.0002, 0.0001, 0.0003, 0.00001, 0, 0 | 0.080, 0.130, 0.031, 0.050, 0.016, 0.002, 0 |
| v7 | 0, 0.0002, 0.0001, 0.0002, 0.00001, 0, 0 | 0.081, 0.148, 0.037, 0.053, 0.024, 0, 0 |
| v7c | 0.00003, 0.011, 0.003, 0.016, 0.002, 0, 0 | 4.18, 6.57, 1.50, 1.60, 5.31, 0.34, 0 |

* The missing-value defect is fixed in v7, but the "near-constant windows" symptom is **not caused by it**. It comes from the data:
  between-well level differences are orders of magnitude larger than within-window variation, and 14–70% of observed windows per channel are exactly constant (frozen readings).
* Centring on each window (v7c) removes the level but clean windows are still almost flat, while stressors add variation proportional to the absolute level.
  **The simulated 3W target is therefore trivially separable from clean 3W windows by within-window variability alone.** This is a property of the
  simulation (Table 3.9a magnitudes applied to flat signals), not of real operations, and it limits what any 3W adaptation result can mean.
  The stressor magnitudes were not changed here: that would change the research protocol and needs your decision.
* QGL and P-JUS-CKGL are zero or constant in most windows under every representation, so the 3W models effectively see 4–5 informative channels.

## Not verified

* The raw 3W/C-MAPSS bytes were verified by git commit only. The AI4I mirror's bytes are unverified, and ESPset was not obtained.
* v7/v7c fitted statistics were checked by construction and unit tests (`tests/test_representation.py`), not by an independent refit from raw data.

# Candidate v5 split review

**Corpus:** `data/processed_candidate_v5`  
**Protocol branch:** `work/nadip-group-balanced-splits`  
**Decision:** retain v5 as the provisional temporal benchmark split; do not train or report final results until the evaluation protocol and compute environment are verified.

## 1. Structural audit

The local real-data build and audit completed successfully:

- 24,000 windows: 10,000 source and 14,000 target.
- Tensor shape: 24,000 × 50 × 41; float32.
- Target-label fraction: 0.2995 (configured 0.30).
- Group leakage: zero.
- Missing datasets, shortfalls, audit errors and audit warnings: none.
- 3W: 6,400 total windows, 242 groups; 159/28/55 groups in train/validation/test.
- CMAPSS: 17,600 windows, 1,285 groups; 899/128/258 groups in train/validation/test.

Target views are sampled with replacement and inherit their source parent's group and split. They are correlated augmented views, not independent assets. All uncertainty calculations must therefore resample at the group level, not the window level.

## 2. 3W source-only split

| Split | Source windows | Failures | Failure prevalence | Groups | Real groups | Simulated groups |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,409 | 260 | 18.45% | 159 | 20 | 139 |
| Validation | 197 | 32 | 16.24% | 28 | 7 | 21 |
| Test | 394 | 73 | 18.53% | 55 | 12 | 43 |

Failure-positive real wells are unevenly distributed:

| Split | Real failure-positive wells | Real failures | Concentration |
|---|---:|---:|---|
| Train | 4 | 244 | WELL-00014 contributes 151/244 (61.9%) |
| Validation | 1 | 18 | WELL-00001 contributes 18/18 (100%) |
| Test | 2 | 43 | WELL-00010 contributes 29/43 (67.4%); WELL-00005 contributes 14/43 |

Simulated groups contain additional failures, but they do not replace independent real wells. In particular, validation evidence for real-well failures rests on one well and test evidence rests on two wells. The split cannot support a claim of broad real-well generalisation.

## 3. Comparison with earlier candidates

| Candidate | Train source rows | Validation source rows | Test source rows | Source failure prevalence (train / val / test) |
|---|---:|---:|---:|---|
| v3 | 1,253 | 316 | 431 | 11.01% / 19.94% / 38.05% |
| v4 | 1,597 | 72 | 331 | 17.97% / 15.28% / 20.24% |
| v5 | 1,409 | 197 | 394 | 18.45% / 16.24% / 18.53% |

v5 offers a substantially more balanced source failure prevalence than v3 and avoids v4's very small source validation fold. Group indivisibility is preserved. Do not keep reshuffling groups merely to improve apparent balance: only four real failure-positive wells are available in this sampled 3W source cohort.

## 4. Required interpretation and evaluation controls

1. Keep v5 unchanged as the provisional split. Preserve v3 and v4 as historical candidates.
2. Keep the test partition untouched for final evaluation. Do not use test results for model selection, threshold calibration, hyperparameter selection or early stopping.
3. Report 3W real and simulated results separately, as well as combined results. Always include independent group counts.
4. Use group-clustered uncertainty intervals for window-level metrics. Resample whole groups, not individual windows, so repeated windows and augmented target views do not masquerade as independent observations.
5. Treat the source-validation threshold as the primary threshold protocol. State that 3W real failure calibration has only one failure-positive validation well; do not overstate its reliability.
6. Use training-only grouped cross-validation for any additional model-selection analysis. Do not move test groups into training or validation after looking at their outcomes.
7. Report 3W missingness and the current causal forward-fill/zero-initialisation policy. P-JUS-CKGL and QGL have high raw missingness; the current model does not receive a separate raw-missingness mask channel.
8. The 3W data are Petrobras benchmark data, not Nigerian facility telemetry. Simulated Nigerian-relevant stressors are controlled robustness scenarios, not field validation.

## 5. Release status

The corpus integrity audit passed. This is not a model-performance result and does not complete any research objective. Full training, multi-seed ablations, final test evaluation, group-clustered uncertainty, deployment experiments and thesis-table reconciliation remain outstanding. Full-scale training should run on suitable compute; the user's 8 GB Intel Mac is reserved for data preparation and lightweight audits.


## 6. CPU-only training plan

The full reference configuration (12 Transformer layers, width 192, 100 SimCLR epochs, 50 joint epochs, 20 survival-head epochs, 10 seeds and multiple ablations) is not a realistic workload for an 8 GB Intel laptop CPU. Do not silently shrink that configuration and call it the same experiment.

Use `configs/cpu_smoke.yaml` for one end-to-end plumbing run against the real v5 corpus. It uses a small 2-layer, width-32 model and one epoch per stage. Its purpose is to verify data loading, forward/backward passes, checkpointing, XGBoost integration, evaluation and artifact writing—not to estimate research performance.

From the repository root, with the project virtual environment active:

```bash
python scripts/train.py --config configs/cpu_smoke.yaml --variant full_nadip --seeds 1 \
  --set paths.processed_dir=data/processed_candidate_v5 \
       paths.results_dir=results/cpu_smoke \
       paths.checkpoint_dir=checkpoints/cpu_smoke
```

Keep the output separate from the reference results. If the smoke run succeeds, run the same CPU profile for the source-only Transformer and XGBoost baselines, then inspect memory use and wall time before considering a larger CPU-only experiment. Any reduced-width or reduced-epoch experiment must be labelled exploratory and cannot be substituted for the reference 10-seed protocol.

The reference protocol remains the stated 12-layer, width-192 model and full epoch schedule. Completing it requires substantially more compute than this laptop can provide; a successful CPU smoke test is not evidence that the reference protocol has been completed.

> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](EVIDENCE_20261205.md).

# Ten-seed paired evaluation: reduced CPU-profile pilot

**Evaluation date:** 5 December 2026  
**Status:** completed ten-seed paired pilot; exploratory under the reduced Mac CPU configuration  
**Models:** full NADIP versus source-only Transformer  
**Seeds:** 42–51 (10 matched pairs)

## Scope and provenance

The completed run used `configs/mac_cpu_experiment.yaml`, not the dissertation-scale configuration. This profile uses a 2-layer Transformer with (d_model=64), two industrial-pretraining epochs, one SimCLR epoch, two joint-training epochs, two Weibull epochs, and a 50-tree XGBoost component. The configuration itself explicitly states that results must be labelled exploratory and are not thesis headline results.

The verified corpus contained 24,000 windows (10,000 source; 14,000 target), with 50-step windows and 41 input slots. Its content-addressed SHA-256 fingerprint was:

```text
b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d
```

The evaluation configuration fingerprint recorded in all 20 per-seed records was `8feca1f4694f1847`. All 20 records reported `status=ok`, the same corpus and configuration fingerprints, and the same threshold protocol. Ten matched pairs were complete.

The output directory on the research workstation was:

```text
results/nadip_mac_cpu_multiseed/ten_seed_confirmatory_20261205
```

The run evaluated 4,898 test observations overall, including 2,859 target-domain test observations across 307 target groups. Both variants were evaluated on the same held-out test population. The primary classification threshold was selected using source-validation data and frozen before test evaluation; target-test labels were not used for threshold selection.

## Paired across-seed results

Positive differences favour full NADIP. For AUPRC and F1, the effect is full NADIP minus source-only. For RUL RMSE, the reported benefit is source-only RMSE minus full NADIP RMSE, so positive values also favour full NADIP.

### Overall held-out test set

| Metric | Full NADIP mean | Source-only mean | Paired benefit | 95% CI | p-value | Cohen's dz |
|---|---:|---:|---:|---:|---:|---:|
| AUPRC | 0.5656 | 0.4388 | +0.1268 | [0.0828, 0.1707] | 0.000109 | 2.063 |
| F1 | 0.5464 | 0.4550 | +0.0914 | [0.0512, 0.1316] | 0.000608 | 1.627 |
| RUL RMSE | 34.9313 | 39.4034 | +4.4721 | [1.2089, 7.7352] | 0.012717 | 0.980 |

### Target-domain held-out test set

| Metric | Full NADIP mean | Source-only mean | Paired benefit | 95% CI | p-value | Cohen's dz |
|---|---:|---:|---:|---:|---:|---:|
| AUPRC | 0.4657 | 0.4028 | +0.0629 | [0.0308, 0.0949] | 0.001628 | 1.403 |
| F1 | 0.4732 | 0.4003 | +0.0730 | [0.0276, 0.1183] | 0.005430 | 1.150 |
| RUL RMSE | 40.8958 | 46.9862 | +6.0904 | [1.0661, 11.1147] | 0.022768 | 0.867 |

All six nominal paired 95% confidence intervals exclude zero. The six p-values also remain below 0.05 after Holm correction across the six reported overall/target metric comparisons. Holm-adjusted p-values, in the same metric order as the tables, are:

| Scope | Metric | Holm-adjusted p |
|---|---|---:|
| Overall | AUPRC | 0.000652 |
| Overall | F1 | 0.003042 |
| Overall | RUL RMSE | 0.025435 |
| Target | AUPRC | 0.006514 |
| Target | F1 | 0.016291 |
| Target | RUL RMSE | 0.025435 |

These tests quantify differences across ten matched training seeds. They are not the same inferential quantity as within-seed group-cluster bootstrap intervals. They do not establish performance on independent Nigerian facilities, and the target set is a benchmark-derived simulated domain.

## Training-data and leakage audit

The committed training implementation uses source-domain TRAIN rows for the supervised task losses. The reduced-profile configuration sets `target_label_in_task_loss: false`. Target-training rows are used as unlabelled data for contrastive adaptation and domain alignment; the target-label retention mechanism does not add target labels to the supervised loss under this setting. Industrial self-supervised pretraining explicitly rejects rows that are not source-domain TRAIN rows.

The per-seed metadata reported 9,782 target-training windows for full NADIP and zero for the source-only Transformer. This count represents the unlabelled target adaptation pool, not 9,782 supervised target examples.

## Interpretation

This is substantially stronger repeatability evidence than the earlier three-seed pilot: the mean target-domain benefit favours full NADIP on all three reported metrics, and the paired across-seed intervals exclude zero. The effect should nevertheless be described narrowly:

- It is evidence for the tested reduced CPU configuration and this fixed benchmark-derived corpus.
- It is a comparison of the full framework against a source-only Transformer; it does not isolate the causal contribution of GRL, SimCLR, Weibull, pretraining, or XGBoost.
- The architecture and training schedule are materially smaller than the dissertation-scale configuration.
- The 14,000 target windows are augmented benchmark-derived views, with 7,351 unique source-parent rows recorded in the corpus parent audit. They are not 14,000 independent Nigerian field observations.
- The RUL result applies to rows with valid RUL labels; the dissertation must state the valid RUL evaluation population and must not imply that 3W supplies RUL ground truth.
- The completed result records and aggregate JSON were generated locally. The raw per-seed JSON files and aggregate have not yet been committed to this repository. The local output should be preserved and its checksums, exact Git revision, Python/PyTorch versions, and checkpoint provenance sidecars archived before final publication.

## What this does not close

1. Full dissertation-scale training and evaluation.
2. Component-isolating multi-seed ablations.
3. Objective 1 full diagnostic completion and any missing stressor/channel shortfall analysis.
4. Objective 4 deployment evidence: packet-loss and outage simulations under the corrected protocol, measured host CPU latency/throughput/memory, and ONNX export/parity on the actual target environment.
5. Full model/ensemble serving validation; ONNX covers only the neural component unless the XGBoost path is separately handled.
6. Authentic, ethics-approved Nigerian operator telemetry and external field validation.
7. Operator-calibrated economics; current financial outputs remain scenario analyses.

**Permitted dissertation wording:** “Across ten matched random seeds under a reduced CPU-profile experiment, the full NADIP configuration achieved higher mean target-domain AUPRC and F1 and lower mean target-domain RUL RMSE than the source-only Transformer. Paired across-seed confidence intervals excluded zero for all three target metrics. These results are exploratory and do not constitute validation on Nigerian field telemetry or confirmation under the full dissertation-scale training configuration.”


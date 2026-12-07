# Ablation study report

## Completed study: legacy reduced-scale profile

The repository records 14 variants × 10 matched seeds (42–51), 140/140 successful runs, using the legacy corpus fingerprint `b1ee341a42a6c65cc3aa105459684becd2ce2e7d36ac6b36cdfe5c5498936b9d`. The profile is a 2-layer Transformer with d_model 64 and short schedules; it is not the dissertation-scale model.

The headline simulated-target result is AUPRC 0.462 for full NADIP versus 0.397 for source-only Transformer (paired difference +0.065, 95% CI +0.015 to +0.115). F1 and RUL benefits have across-seed intervals that include zero. The pooled classification gain depends materially on 3W; CMAPSS-only AUPRC difference is +0.027 with a confidence interval crossing zero.

## Component interpretation

- **Weibull head:** strongest legacy evidence for an independent AUPRC contribution; single-factor contrasts support improvement in the reduced setting. RUL benefit is less consistent across seed-level and group-level analyses.
- **XGBoost:** can improve RUL in the legacy profile; its classification gain is not robust to test-group resampling.
- **GRL:** no robust independent AUPRC benefit is demonstrated by the legacy contrasts.
- **SimCLR:** no robust independent AUPRC benefit is demonstrated by the legacy contrasts.
- **Source self-supervised pretraining:** improves the legacy RUL comparison against source-only Transformer but does not demonstrate a robust AUPRC gain.
- **3W contribution:** pooled results depend on the 3W simulated target. The corpus audit shows a shortcut in which simulated stressor variation separates target from clean windows; interpret 3W effects as simulation-specific.

## Corrected v7/v7c programme

The v7 missing-aware corpus is the corrected primary representation; v7c is a window-centred sensitivity analysis. They have separate fingerprints and fixed decision rules. The repository does not contain a completed corrected-v7/v7c 14×10 run package. The execution ledger reports 0/140 for each profile. Therefore this document does not transfer legacy findings to v7/v7c.

## Reproduction

See `docs/EVIDENCE_20261205.md`, `experiments/20261205_reduced_cpu_ablation_v1/`, `experiments/20261205_reduced_report_v1/tables.md`, and the checksummed group-bootstrap outputs under `experiments/20261206_legacy_group_bootstrap_*`.

## Limitations

Fixed test split reused; reduced architecture/schedule; benchmark-derived simulated target; 3W shortcut; no external Nigerian facility cohort; and checkpoint archive not yet available at a durable public URL. No causal attribution should be made from the full-vs-source-only comparison alone.

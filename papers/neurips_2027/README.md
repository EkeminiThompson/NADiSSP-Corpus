# NeurIPS paper suite (research drafts)

**Status: research drafts, not submission-ready manuscripts (updated 8 December 2026).** This branch separates three scientifically distinct paper hypotheses from the dissertation narrative. It incorporates the completed corrected-v7/v7c corpus/domain-shift audits and the audited reduced-scale Objective 2 evidence, while explicitly preserving the deferred full-scale model-evaluation and external-validation boundaries.

## Papers

1. **Missingness-aware domain adaptation for heterogeneous industrial time series** — methodological paper. The proposed method is a research hypothesis; the current repository has missing-aware corpus handling and masked reconstruction, but does not yet establish the complete proposed method or its novelty.
2. **NADiP: a reproducible benchmark for industrial domain adaptation under heterogeneous shift** — benchmark/evaluation paper. Requires final v7 corpus audit, data licensing/provenance review, complete benchmark protocol and independent baseline reruns.
3. **Beyond marginal alignment: when domain adaptation fails under compound industrial shifts** — empirical/analytical paper. Uses the December 5 reduced-scale evidence as historical pilot evidence and adds the completed v7/v7c domain-separability results. It does not claim full-scale v7/v7c predictive-model superiority because the 280-run confirmatory programme was not completed.

## Evidence boundary

- The December 5, 2026 experiment was reduced scale: 2-layer Transformer, d_model=64, 2/1/2/2 training schedule, 14 variants × 10 seeds, fixed group-disjoint split, corpus fingerprint `b1ee341a...`. It is not dissertation-scale evidence.
- That evidence found a pooled simulated-target AUPRC difference of +0.065 [95% CI +0.015, +0.115], but the gain depended on 3W; CMAPSS-only difference was +0.027 [-0.025, +0.079]. GRL and SimCLR had no demonstrated benefit at this scale. Full evidence: `docs/EVIDENCE_20261205.md`.
- The December 5 report identifies an unresolved 3W window-scale issue. Do not generalise its pooled shift results as stable evidence.
- The v7 corpus prepared on 6 December has 24,000 windows (10,000 source; 14,000 target), shape [24000, 50, 41], and fingerprint `d32870e90d7197238e7b028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f`. The corpus audit passed. This is a different corpus from the December 5 pilot.
- Objective 2's reduced-scale 140-run evaluation is complete and audited across 14 variants and ten common seeds; it uses a distinct corpus/experiment fingerprint and is not a full-scale corrected-v7/v7c model evaluation. The two full-scale v7/v7c matrices (280 runs total) were deferred because of funding and compute/storage constraints.
- Target conditions are benchmark-derived and simulated. There is no Nigerian operator telemetry, no Nigerian field validation, and no measured operator cost benefit.
- CMAPSS supplies RUL; 3W is event classification and has no RUL ground truth. AI4I is a separate static benchmark. ESPset is frequency-domain data, not a temporal sensor series.

## Reproducibility rules

1. Every reported number must link to a committed machine-readable result, config, corpus fingerprint, code commit and seed list.
2. Report dataset-specific performance, group counts and uncertainty; do not use windows as independent physical assets.
3. Separate seed uncertainty from asset/group sampling uncertainty.
4. Do not use held-out test labels for threshold selection, early stopping, hyperparameter tuning or method design.
5. Mark historical, reduced-scale and v7 results separately.
6. Keep all simulated variants traceable to their original source parent; never call them field observations.
7. A paper is not ready for submission until the novelty/literature review, reference verification, final statistical audit, ethics/licensing checks and author approval are complete.

## Build

Each paper currently has a Markdown research draft. Three source-controlled Mermaid diagrams specify the proposed architecture, benchmark pipeline and alignment-risk analysis. The manuscript tables are in Markdown. A submission-format LaTeX conversion, final vector artwork and official NeurIPS style integration remain outstanding.

## Immediate scientific gates

- If resources become available, execute the separate corrected-v7 and v7c full-scale predictive-model matrices; they were not completed in this research close-out.
- Resolve or transparently quantify the 3W scaling/window-construction issue before making dataset-level predictive-transfer claims.
- Add explicit missingness mechanism experiments (MCAR/MAR/MNAR-style controlled masks) and compare mask-aware vs imputation-only baselines before claiming a missingness-aware method.
- Benchmark at least ERM/source-only, CORAL, DANN/GRL, MMD, contrastive adaptation and suitable time-series baselines under identical splits and compute budgets.
- Re-run multiple independent group splits or use a defensible nested group-resampling design.
- Verify source dataset licences and publisher provenance, especially mirrored CMAPSS/AI4I assets.

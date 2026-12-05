# Remediation Log — Comprehensive PhD Completion Audit

**Branch**: research/comprehensive-phd-completion-audit  
**Date**: 2026-12-05 (updated)

## Safe fixes completed

1. **Audit script accepts `--root` and `--out`**  
   - Defect: tests ran against the real repository and could overwrite committed reports.  
   - Change: `collect(root)` and `write_reports(checks, out_dir, root)` are pure with respect to the caller-supplied paths. CLI defaults remain the real repo and `reports/`.

2. **Deeper checks**  
   - Inspect actual config values (`d_model`, `num_layers`, `n_seeds`, `deployment_capex`).  
   - Inspect stage entry points (`train_variant`, `best_f1_threshold` on val, estimator definitions).  
   - Distinguish missing artifacts (`NOT VERIFIABLE`) from defects (`FAIL`).  
   - Record git branch, commit and porcelain status.  
   - Do not mark preservation PASS without the directory being present.

3. **Complete, consistent reports**  
   - JSON contains the full `checks` array plus `counts` and `n_checks`.  
   - CSV contains every check.  
   - Markdown, JSON and CSV are regenerated from the same execution.

4. **Isolated unit tests**  
   - Temporary fixtures only.  
   - Assert exit status, report consistency, missing bootstrap, missing files, unavailable corpus, and that committed reports are not modified.

## Correction (final)

- **O3-02**: `cluster_bootstrap_ci` is absent from `main` / this assessed ref, but present on `feat/industrial-self-supervised-pretraining` (`src/evaluation/metrics.py`). It resamples whole dataset/group clusters and produces marginal intervals. It does **not** provide paired group-bootstrap intervals for NADIP-minus-comparator differences or joint source/target paired resampling. Recorded as WARNING (not integrated), not as a claim that the research implementation lacks group bootstrap code.
- Audit scope is explicit: assessed ref is recorded; absence on main is not treated as absence on other branches.
- Reports regenerated from a clean working tree after the correction commit.

## Cross-PR remediation recorded after this audit snapshot

The following fixes are committed on their existing branches; they are not yet on `main` and have not been merged:

- **PR #3 / Objective 2** — new runs write an atomic, immutable `run_metadata.json` containing protocol version, configuration fingerprint and content, corpus metadata, seed, variant, source Git revision when available, and software versions. Existing checkpoints without metadata are marked retroactive/unverified rather than attributed to the current revision. Latest feature-branch CI passed on `999b8a7d587f1ec24ee8974fd38a3f09e7c73c37` (run 47487884049).
- **PR #5 / Objective 4** — inference checkpoint lookup now uses the same config/corpus fingerprint as training; the full NADiP path loads the final Weibull checkpoint and XGBoost artifact. The CPU benchmark measures end-to-end `Trained.predict`, while the outage/EWC path remains explicitly transformer-only and ONNX export is labelled neural-component-only. The legacy exporter compatibility path passed the full test suite on `adac0483c2af8ab5e0de40178d821e9ec7afc0e3` (run 47488141188). Corpus/checkpoint-dependent deployment outputs remain unrun.
- **PR #6 / Objective 1** — input-space reports are restricted to held-out test rows; a regression test records that split choice. Multi-seed input-space JSON remains unrun because the processed corpus is not available in the audit environment.
- **PR #7 / Objectives 2–3** — methodology and held-out evaluation limitations are documented; the branch has been synchronized with the latest PR #3 feature head.

## CI verification

The latest full GitHub Actions test workflows completed successfully on these PR heads:
- PR #2: `f03d71374d2670cb677c6c2b0b7c0df5693a094f` — run 47315888967.
- PR #3: `999b8a7d587f1ec24ee8974fd38a3f09e7c73c37` — run 47487884049.
- PR #5: `adac0483c2af8ab5e0de40178d821e9ec7afc0e3` — run 47488141188.
- PR #6: `108c60d31882c9c97557595006f06ca185ac9ecd` — run 47488144309.
- PR #7: `aa838b298664459b0d36e3c8d98cd7468f6b5d54` — run 47487917448.
- PR #8: `52ceb58787203fe8e00537596f1ef7df4994f8b8` — run 47488148968.

All remain open and unmerged. PR #5 has a subsequent documentation-only ONNX status update; the code-tested commit is unchanged.

## Still outstanding before dissertation completion

- Resolve the integration sequence. PR #2's head is an ancestor of the work branch underlying PR #3; do not merge PR #2 and PR #3 as independent unrelated changes. PR #3 currently targets `work/nadip-group-balanced-splits`; PR #7 targets PR #3's feature branch.
- Archive and verify historical multi-seed evaluation/checkpoint provenance. New metadata cannot reconstruct missing historical provenance.
- Run multi-seed held-out input-space and deployment evaluations against the user's existing processed corpus and checkpoints; do not retrain unless explicitly approved.
- If paired model-difference uncertainty is required, implement a paired group bootstrap using identical sampled groups for both models and validate its pairing/stratification; the current intervals are marginal.
- Fix or retain a documented fallback for ONNX; even successful current ONNX export excludes XGBoost and is not full-ensemble parity.
- Obtain Nigerian operator cost data and Nigerian field telemetry before making operator-economics or field-generalisation claims.
- Complete dissertation-scale evaluation on suitable compute, or formally scope the thesis around exploratory reduced-scale results.

No raw data, processed corpora, checkpoints or existing evaluation outputs were modified by these cross-PR fixes.

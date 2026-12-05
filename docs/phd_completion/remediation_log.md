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

- **O3-02**: `cluster_bootstrap_ci` is absent from `main` / this assessed ref, but present on `feat/industrial-self-supervised-pretraining` (`src/evaluation/metrics.py`). It resamples whole groups and receives aligned metric inputs via `score_rows`. Recorded as WARNING (not integrated), not as a claim that the research implementation lacks a group bootstrap.
- Audit scope is explicit: assessed ref is recorded; absence on main is not treated as absence on other branches.
- Reports regenerated from a clean working tree after the correction commit.

- Merge of open PRs #5, #6, #7.
- Implementation of a true cluster bootstrap.
- Archival of multi-seed evaluation and deployment artifacts.
- ONNX export fix or permanent fallback.
- Nigerian operator cost data or field telemetry.
- Full dissertation-scale training if reduced Mac CPU results are not sole evidence.

No raw data, processed corpora, checkpoints or existing evaluation outputs were modified.

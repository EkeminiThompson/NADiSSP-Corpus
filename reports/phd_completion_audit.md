# PhD Completion Audit

**Assessed ref**: `research/comprehensive-phd-completion-audit` @ `34bfa5dec6a28dc7bbca882241d06d7b0f5aab87`  
**Scope**: This audit inspects the working tree of the assessed ref. Absence on this ref is not treated as absence on other research branches.  
**Checks**: 22  

## Summary counts

| Result | Count |
|---|---|
| PASS | 11 |
| FAIL | 0 |
| WARNING | 4 |
| NOT RUN | 0 |
| NOT VERIFIABLE | 7 |

**Overall**: Implementation of the NADIP pipeline, group-wise splits, domain-shift diagnostics, robustness simulations and economic scenario model is present on the assessed ref. Archived multi-seed held-out artifacts, a verified ONNX path, and Nigerian field/operator data are not evidenced here. Group-level cluster bootstrap exists on `feat/industrial-self-supervised-pretraining` and is not yet on main. Research is **not** ready for final thesis writing.

## Checks

### X-00 — Git working-tree status recorded
- **Objective**: all
- **Result**: PASS
- **Evidence**: branch=research/comprehensive-phd-completion-audit commit=34bfa5dec6a2 porcelain_lines=4
- **Paths**: .git
- **Explanation**: Status is recorded for reproducibility. Untracked user files (e.g. results_economic_verify/) are left untouched.
- **Recommendation**: None
- **Safe to remediate automatically**: False

### O1-01 — Corpus builder and unified schema present and consistent
- **Objective**: 1
- **Result**: PASS
- **Evidence**: schema defines N_CHANNELS; corpus defines build_corpus
- **Paths**: src/data/corpus.py, src/data/schema.py
- **Explanation**: Both files exist and contain the expected entry points.
- **Recommendation**: None
- **Safe to remediate automatically**: False

### O1-02 — Target domain is stressor-augmented source windows (not field telemetry)
- **Objective**: 1
- **Result**: PASS
- **Evidence**: NigerianAugmentor applied to source windows; domain flag set
- **Paths**: src/data/corpus.py
- **Explanation**: Target rows are derived from source windows. This is simulated, not Nigerian field data.
- **Recommendation**: Preserve this distinction in all thesis text.
- **Safe to remediate automatically**: False

### O1-03 — Splits assigned by unique group (implementation)
- **Objective**: 1
- **Result**: PASS
- **Evidence**: assign_splits shuffles unique groups and maps whole groups to train/val/test
- **Paths**: src/data/sampling.py
- **Explanation**: Implementation assigns by unique group. Actual 0-leakage on a corpus requires the .npz file.
- **Recommendation**: Re-run integrity script when corpus is present.
- **Safe to remediate automatically**: False

### O1-04 — Domain-shift estimators (MMD, Sinkhorn, 1-D W1) implemented
- **Objective**: 1
- **Result**: PASS
- **Evidence**: function definitions present
- **Paths**: src/evaluation/diagnostics.py
- **Explanation**: Estimators exist. Absolute values depend on feature space; reductions are interpretable.
- **Recommendation**: Archive multi-seed diagnostic JSON.
- **Safe to remediate automatically**: False

### O1-05 — Processed corpus available for integrity / split verification
- **Objective**: 1
- **Result**: NOT VERIFIABLE
- **Evidence**: corpus.npz not found under data/processed* in this environment
- **Paths**: data/
- **Explanation**: Without the corpus, group-leakage and target-parent checks cannot be re-executed here. Prior user audit reported PASS (14k targets, 7351 parents).
- **Recommendation**: Run scripts/verify_target_parent_integrity.py against the corpus when available.
- **Safe to remediate automatically**: False

### O1-06 — Held-out embedding-shift artifacts archived
- **Objective**: 1
- **Result**: NOT VERIFIABLE
- **Evidence**: no evaluation.json found under results/
- **Paths**: results/
- **Explanation**: User-reported held-out figures are not committed artifacts in this checkout. Absence does not prove the experiment never ran; it means the artifact is not here.
- **Recommendation**: Archive the evaluation JSON that produced the reported numbers.
- **Safe to remediate automatically**: False

### O2-01 — NADIP model and staged training runner present
- **Objective**: 2
- **Result**: PASS
- **Evidence**: NADIP class and train_variant function
- **Paths**: src/models/nadip.py, src/training/runner.py
- **Explanation**: Architecture and stage orchestration exist.
- **Recommendation**: None
- **Safe to remediate automatically**: False

### O2-02 — Stage 1 is industrial self-supervised (not Kinetics-400)
- **Objective**: 2
- **Result**: PASS
- **Evidence**: stage1/pretrain present; Kinetics-400 not asserted as used
- **Paths**: src/training/runner.py, README.md
- **Explanation**: Stage 1 path exists. README states Kinetics-400 is not applicable.
- **Recommendation**: Confirm pretrained_init is unset or points to a compatible industrial checkpoint.
- **Safe to remediate automatically**: False

### O2-03 — Checkpoint provenance (commit, config hash, corpus fingerprint) inspectable
- **Objective**: 2
- **Result**: NOT VERIFIABLE
- **Evidence**: no .pt checkpoints under checkpoints/ in this environment
- **Paths**: checkpoints/
- **Explanation**: Without checkpoint files, provenance cannot be inspected. Code does not currently write a complete metadata sidecar on every save.
- **Recommendation**: Add a metadata sidecar on future saves. Do not rewrite existing checkpoints.
- **Safe to remediate automatically**: True

### O2-04 — Dissertation-scale model config present (d_model=192, 12 layers)
- **Objective**: 2
- **Result**: PASS
- **Evidence**: configs/nadip.yaml values
- **Paths**: configs/nadip.yaml
- **Explanation**: Full-scale config exists. Whether a checkpoint from this config exists is separate (O2-03).
- **Recommendation**: Label any Mac CPU reduced-profile results as exploratory.
- **Safe to remediate automatically**: False

### O3-01 — F1 threshold chosen on validation, never on test
- **Objective**: 3
- **Result**: PASS
- **Evidence**: evaluate() calls best_f1_threshold on validation rows
- **Paths**: src/evaluation/metrics.py
- **Explanation**: Implementation selects threshold on val.
- **Recommendation**: None
- **Safe to remediate automatically**: False

### O3-02 — Group-level cluster bootstrap: assessed ref vs feature branch
- **Objective**: 3
- **Result**: WARNING
- **Evidence**: assessed_ref_has_bootstrap=False; feature_branch_has_cluster_bootstrap_ci=True
- **Paths**: src/evaluation/metrics.py (assessed); feat/industrial-self-supervised-pretraining:src/evaluation/metrics.py
- **Explanation**: Absent from the assessed ref (main-based). Present on feat/industrial-self-supervised-pretraining in src/evaluation/metrics.py: cluster_bootstrap_ci resamples whole groups (never individual windows) and score_rows passes aligned y, fail_prob, rul, rul_pred, has_rul and groups. Not yet integrated into main. Do not claim the research implementation lacks a group bootstrap.
- **Recommendation**: Integrate the feature-branch bootstrap into main via its PR after review. Do not claim it is absent from the research implementation.
- **Safe to remediate automatically**: False

### O3-03 — Configured seed count supports statistical claims
- **Objective**: 3
- **Result**: WARNING
- **Evidence**: nadip.yaml sets n_seeds: 10; reported Mac runs used 3 seeds
- **Paths**: configs/nadip.yaml
- **Explanation**: Config requests 10 seeds. Published intervals from n=3 are wide. Do not claim significance from n=3.
- **Recommendation**: Prefer reporting intervals; larger seed budget if significance is required.
- **Safe to remediate automatically**: False

### O3-04 — Held-out multi-seed evaluation artifacts present and consistent
- **Objective**: 3
- **Result**: NOT VERIFIABLE
- **Evidence**: no evaluation.json under results/ in this checkout
- **Paths**: results/
- **Explanation**: Artifact absence means the result is not archived here, not that the experiment never ran.
- **Recommendation**: Archive evaluation.json with config fingerprint and seed list.
- **Safe to remediate automatically**: False

### O4-01 — Packet-loss, outage and EWC simulation paths implemented
- **Objective**: 4
- **Result**: PASS
- **Evidence**: packet_loss_curve, simulate_outage, ewc present
- **Paths**: src/evaluation/deployment.py
- **Explanation**: Simulations are synthetic stress on benchmark windows, not field outages.
- **Recommendation**: Archive multi-seed deployment.json from final checkpoints.
- **Safe to remediate automatically**: False

### O4-02 — ONNX export path present (success is environment-dependent)
- **Objective**: 4
- **Result**: WARNING
- **Evidence**: export_onnx defined; prior run in this environment raised ConversionError on aten::clamp
- **Paths**: src/evaluation/deployment.py
- **Explanation**: Code exists. Export did not succeed in the audit environment. Do not treat as a completed deployment.
- **Recommendation**: Fix export or document permanent PyTorch CPU fallback.
- **Safe to remediate automatically**: True

### O4-03 — Economic model defaults to zero deployment capex/opex
- **Objective**: 4
- **Result**: PASS
- **Evidence**: deployment_capex default 0 in config or economic.py
- **Paths**: configs/nadip.yaml, src/evaluation/economic.py
- **Explanation**: NPV is gross unless overridden. Table 4.9b figures are not reproduced by the 4.9a model.
- **Recommendation**: Label all NPV as illustrative. Do not claim operator savings.
- **Safe to remediate automatically**: False

### O4-04 — Held-out deployment / robustness artifacts archived
- **Objective**: 4
- **Result**: NOT VERIFIABLE
- **Evidence**: no deployment.json under results/
- **Paths**: results/
- **Explanation**: Absence means not archived here, not that the experiment never ran.
- **Recommendation**: Run deployment_sim.py on existing checkpoints (no retrain) and archive output.
- **Safe to remediate automatically**: False

### O4-05 — PyTorch CPU benchmark script available on this branch
- **Objective**: 4
- **Result**: NOT VERIFIABLE
- **Evidence**: script not on main; lives on open PR #5
- **Paths**: scripts/benchmark_cpu_deployment.py
- **Explanation**: Host-only latency measurement requires the user's machine and checkpoints.
- **Recommendation**: Merge PR #5 after review and run the script locally.
- **Safe to remediate automatically**: False

### X-01 — results_pump_only/ not modified by this audit
- **Objective**: all
- **Result**: NOT VERIFIABLE
- **Evidence**: directory absent in this checkout
- **Paths**: results_pump_only/
- **Explanation**: Audit does not touch the directory. Preservation cannot be confirmed if the directory is absent here.
- **Recommendation**: None
- **Safe to remediate automatically**: False

### X-02 — Open PRs #5 #6 #7 status (external)
- **Objective**: all
- **Result**: WARNING
- **Evidence**: PR #5 and #6 open against main; PR #7 open against unmerged feature branch; PR #4 merged
- **Paths**: GitHub
- **Explanation**: Final-evidence docs for Objectives 1 and 4 are not yet on main. Objective 2/3 audit depends on an unmerged branch.
- **Recommendation**: Review and merge only after user approval.
- **Safe to remediate automatically**: False

> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Objective 1 Technical Audit — Quantification of Domain Shifts

**Repository**: EkeminiThompson/NADiSSP-Corpus  
**Branch**: research/objective-1-domain-shift-audit  
**Date**: 2026-12-05  
**Scope**: Corpus construction, source/target definitions, group-based splits, input-space and embedding-space domain-shift diagnostics, evidence for adaptation effectiveness.

## 1. Corpus construction and data loading

### 1.1 Source datasets

| Dataset | Loader | Temporal? | RUL? | Notes |
|---|---|---|---|---|
| CMAPSS (FD001–FD004) | `load_cmapss` | Yes | Yes (capped) | NASA turbofan run-to-failure; primary RUL source |
| Petrobras 3W | `load_w3` | Yes | No | Well-event windows; provenance real/simulated tracked |
| AI4I 2020 | `load_ai4i` | No (static) | No | Consecutive instances artificially blocked for grouping |
| ESPset | `load_espset` | Frequency spectra | No (separate pathway) | Not treated as temporal RUL |

Unified channel schema (`src/data/schema.py`): each dataset occupies a contiguous block in a 41-channel vector; out-of-block channels are zero. Roles drive stressor application.

### 1.2 Source vs target domain definition

From `src/data/corpus.py`:

- **Source (domain = 0)**: clean windows after stratified sampling of the public datasets.
- **Target (domain = 1)**: the same windows after `NigerianAugmentor` applies one or more stressors (humidity, dropout, sabotage, corrosion, sampling, wave) to role-matched channels only.

Target windows inherit the source window’s group and therefore its train/val/test assignment. A `base` index links each target row back to its source row.

**`base` vs `group`**:
- `base` is a **source-row index** (integer into the corpus). Source rows store the sentinel `-1`. Target rows store the index of the clean parent window from which the augmented view was derived. Multiple target rows may point to different source rows that share the same group.
- `group` is the **asset / engine / well identifier** used for split assignment. It is preserved from parent to target.

**Verified target-parent integrity** (independent audit of `data/processed_candidate_v5/corpus.npz`, 2026-12-05):

| Check | Result |
|---|---|
| Target rows | 14 000 |
| Unique parent source rows | 7 351 |
| All target `base` indices within bounds | PASS |
| All parents are source-domain rows | PASS |
| Parent and target dataset IDs match | PASS |
| Parent and target group IDs match | PASS |
| Parent and target split assignments match | PASS |
| Overall | PASS |

Target-domain observations are simulated, source-derived augmented views. This audit confirms internal linkage consistency only; it is **not** evidence of Nigerian field generalisation. See `docs/objective1/target_parent_integrity.md`.

**Critical distinction**: the target domain is a **simulated stress condition applied to public benchmark windows**. It is **not** live Nigerian oil-and-gas facility telemetry. All thesis text must preserve this distinction (Limitation 6).

### 1.3 Group-based splits and leakage

`assign_splits` (`src/data/sampling.py`) assigns each unique group (engine, well, artificial block) wholly to train (0), val (1) or test (2). It never splits a group across folds.

From the user’s inventory of `data/processed_candidate_v5`:

- Unique groups: 1 527
- Groups appearing in multiple splits: **0**

Normalizers are fit exclusively on source-domain training windows. Target labels are retained at the configured fraction (default 30 %) for optional supervised use; the primary threshold protocol is source-validation-only.

### 1.4 Provenance

3W windows carry a real/simulated provenance flag. Sampling enforces a minimum real fraction. CMAPSS, AI4I and ESPset are treated as benchmark sources.

### 1.5 Kinetics-400

README and code explicitly state that Kinetics-400 initialisation is **not applicable**. Stage 1 is source-domain industrial self-supervised pretraining when enabled. No claim of Kinetics-400 transfer is supported.

## 2. Domain-shift diagnostics

Implemented in `src/evaluation/diagnostics.py`.

### 2.1 Input-space metrics

- **MMD**: biased RBF (σ = 1.0), square-rooted, dimension-normalised so that σ has the same meaning across feature widths. Features standardised with source statistics.
- **W1 (Sinkhorn)**: log-domain Sinkhorn, ε = 0.01, Euclidean cost / √d.
- **w1_1d_mean**: exact per-channel 1-D Wasserstein (scipy).
- Optional permutation p-value on MMD.

`input_space_report` computes these per dataset, per channel, per stressor (via single-stressor counterfactuals), and as a composite. Its function default pools train+val+test; however, `scripts/report_input_space_shift.py` explicitly calls `splits=("test",)`, so the archived multi-seed report is restricted to held-out test rows. These are descriptive diagnostics, not model fitting.

### 2.2 Embedding-space metrics

Same estimators applied to the latent `z` of:

- pre-adaptation = source-only transformer
- post-adaptation = full NADIP (GRL + other stages)

Standardisation uses source statistics so pre and post are comparable. Additional diagnostics:

- Cross-validated balanced accuracy of a fresh logistic domain classifier on `z` (~0.5 = aligned).
- Optional t-SNE silhouette.
- Model’s own domain-head accuracy only when GRL was used.

### 2.3 Statistical caveats

- Absolute MMD/W1 values are not comparable to dissertation tables unless the exact feature space and normalisation are reproduced; reductions are the meaningful quantity.
- Small numbers of seeds produce wide intervals.
- Pooling splits for input-space reports is descriptive, not a training leakage path, but should be labelled as such.

## 3. Verified held-out embedding-shift numbers (Objective 3, seeds 42–44)

From the completed Mac CPU evaluation (source-validation threshold, held-out test):

| Quantity | Value |
|---|---|
| Pre-adaptation MMD | 0.3123 |
| Post-adaptation MMD | 0.2538 |
| Relative MMD reduction of reported means | 18.7 % (interval crosses zero) |
| Sinkhorn Wasserstein reduction | 20.7 % (interval crosses zero) |

**Do not reuse earlier claims of 60–68 % reduction.** The final multi-seed evidence shows a modest mean reduction whose confidence interval includes zero.

## 4. Effectiveness of adaptation

The implementation correctly measures pre- vs post-adaptation discrepancy on held-out data. The reported mean reductions are positive but statistically inconclusive at n = 3 seeds. Adaptation cannot yet be claimed to produce a reliable, significant reduction in domain discrepancy on the basis of the archived numbers.

## 5. ESPset

ESPset is loaded as frequency-domain spectra and is handled by a separate fault-classification pathway (`scripts/espset_experiment.py`). It must not be treated as ordinary temporal RUL data. The temporal NADIP domain-shift audit does not cover the spectral pathway.

## 6. Limitations

1. Target domain = simulated stressors on public benchmarks, not Nigerian field telemetry.
2. Final embedding-shift intervals cross zero; earlier large-reduction claims are unsupported.
3. Input-space absolute numbers are configuration-dependent.
4. Only CMAPSS currently supplies valid RUL.
5. AI4I grouping is artificial.
6. No Kinetics-400 weights are used.

## 7. Recommended corrections / additional experiments

1. Report input-space and embedding-space metrics with seed-wise means, SDs and permutation p-values.
2. Restrict input-space descriptive reports to training data when the goal is to characterise the training distribution; keep a separate held-out report.
3. Explicitly label every table that uses the simulated target as “benchmark-derived simulated stressor domain”.
4. Archive the full `input_space_report` and `domain_report` JSON from the three-seed evaluation so thesis tables can be regenerated without re-running.
5. Do not claim significant domain-discrepancy reduction until a larger seed budget or a tighter interval is obtained.


---

## 8. Current Objective A implementation update — 7 December 2026

The current reproducible analysis protocol is maintained in [`docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md`](../OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md). The implementation now:

- Computes paired RBF-MMD over all matched equipment groups by default; the previous implicit 300-group cap has been removed.
- Allows an explicit `--mmd-max-groups N` cap for a separately identified sensitivity run.
- Uses 1,999 paired group-swap permutations by default, with plus-one p-value resolution of 0.0005.
- Records available and sampled group counts in the machine-readable output.
- Validates matched source/target matrix shapes and rejects invalid group-cap settings.

The full-group behavior and explicit-cap behavior have regression tests. The repository CI run associated with this analysis update passed the whitespace, compile/smoke, full-test-suite, completion-audit and evidence-upload jobs.

**Execution status:** the corrected v7 primary and v7c sensitivity analyses at 1,999 permutations have not yet been rerun against the restored processed corpora. No new MMD² values or permutation p-values are claimed in this update. The expected matched analysis groups are 873 for CMAPSS and 151 for 3W; the actual counts must be confirmed from each run's output. The v7c W3 representation is window-centred and remains a sensitivity representation; raw W3 MMD² values must not be treated as directly comparable with v7 values across different feature spaces.

**Superseded execution-status note (7 December 2026):** the corrected v7 primary and v7c sensitivity analyses have now been executed using all matched groups and 1,999 paired permutations. Independent deterministic replay validation passed for all four dataset/representation summaries and their feature/missingness CSVs. The results, validation report, provenance manifest and checksums are archived in `results/objective_a_archive_20261207/`; archive commit `a9ff76d394ac03404db88fdb0d3a613efae891b7` is pushed to the Objective A feature branch. See [`docs/OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md`](../OBJECTIVE_A_DOMAIN_SHIFT_ANALYSIS.md) and [`docs/OBJECTIVE_COMPLETION_MATRIX.md`](../OBJECTIVE_COMPLETION_MATRIX.md) for current evidence. This archive does not establish model-performance benefit or Nigerian field generalisability.

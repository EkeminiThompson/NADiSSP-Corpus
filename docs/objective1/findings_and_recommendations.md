> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Findings on Adaptation Effectiveness, Limitations and Recommended Corrections

## Findings

1. **Domain definition is correctly implemented** as clean source vs stressor-augmented target, with group-wise splits that prevent leakage (0 multi-split groups in the examined corpus).
2. **Target-parent integrity verified** on `processed_candidate_v5`: 14 000 target rows, 7 351 unique parents; all five checks (bounds, parent domain, dataset, group, split) PASS. `base` is a source-row index; `group` is the asset identifier. Target rows are simulated augmented views, not Nigerian field measurements.
3. **Diagnostics are valid** for the quantities they claim to measure (MMD, Sinkhorn W1, 1-D Wasserstein, domain-classifier accuracy). Absolute values require matching feature space and normalisation to be compared with dissertation tables; reductions are the interpretable quantity.
4. **Held-out embedding shift** (seeds 42–44) shows a relative MMD reduction of 18.7 % and a Sinkhorn reduction of 20.7 %. Both confidence intervals cross zero. The evidence does **not** currently support a claim of reliable, statistically significant domain-discrepancy reduction.
5. **No Kinetics-400 transfer** is used or claimable.
6. **ESPset** remains a separate spectral pathway and is outside the temporal domain-shift results.

## Limitations

- Target domain is simulated, not Nigerian operational telemetry.
- Small seed budget produces wide intervals.
- Only CMAPSS supplies RUL.
- Input-space reports that pool splits are descriptive only.

## Recommended corrections

1. Withdraw or qualify any 60–68 % domain-shift reduction statements.
2. Label all target-domain results as “simulated stressor domain on public benchmarks”.
3. Archive full diagnostic JSON from the three-seed evaluation.
4. Consider a larger seed budget or a paired permutation test before claiming significance.
5. Keep ESPset results in their own section.

## Changed files (this audit)

- `docs/objective1/domain_shift_audit.md`
- `docs/objective1/verified_metrics.md`
- `docs/objective1/findings_and_recommendations.md` (this file)
- `docs/objective1/target_parent_integrity.md`
- `scripts/verify_target_parent_integrity.py`

No code, checkpoints, processed corpora or existing result files were modified.

## Reproducible commands

```bash
# Read-only integrity check (requires the corpus)
python scripts/verify_target_parent_integrity.py data/processed_candidate_v5/corpus.npz

# Regenerate full evaluation (including input-space and embedding-shift reports)
# on the machine that holds the corpus and checkpoints
python scripts/evaluate.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed

# Unit tests for diagnostics and metrics
python -m pytest -q tests/test_evaluation.py
```

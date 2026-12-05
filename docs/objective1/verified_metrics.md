> **Superseded (5 December 2026):** numbers below come from earlier 3-seed or pilot runs. Current evidence: [EVIDENCE_20261205.md](../EVIDENCE_20261205.md).

# Verified Domain-Shift Metrics and Thesis-Ready Tables

**Source of numbers**: completed Objective 3 Mac CPU evaluation (seeds 42, 43, 44) plus code inspection.  
**No new experimental numbers were generated for this audit.**

## Embedding-space shift (held-out test)

| Metric | Pre (source-only) | Post (full NADIP) | Reduction |
|---|---|---|---|
| MMD | 0.3123 | 0.2538 | 18.7 % (CI crosses 0) |
| Sinkhorn W1 | — | — | 20.7 % (CI crosses 0) |

These are the only multi-seed embedding-shift numbers currently available. Earlier claims of 60–68 % reduction are not supported by this evaluation and must not be reused.

## MMD reduction: corrected arithmetic

The reported means are pre = 0.3123 and post = 0.2538.

Relative reduction used by the code (`diagnostics.reduction`):

\[
\frac{\text{pre} - \text{post}}{\text{pre}} = \frac{0.3123 - 0.2538}{0.3123} = 0.18732 = 18.7\%
\]

**18.7 % is the correct relative reduction of those two means.**  
The previously stated 19.1 % is not reproduced by this arithmetic. It must not be used unless a different, explicitly documented calculation (for example the mean of per-seed reductions, with the seed values shown) is provided. No such seed-wise reduction table is archived here.

Until per-seed embedding MMDs are archived, report:

- pre MMD 0.3123, post MMD 0.2538
- relative reduction of the means: **18.7 %**
- interval still crosses zero (from the Objective 3 seed summary)

## Input-space diagnostics (not yet archived)

No multi-seed input-space JSON is present in this environment (corpus not available).  
Do not invent per-dataset, per-channel or per-stressor numbers.

Read-only command (fails if the corpus is missing; does not train):

```bash
python scripts/report_input_space_shift.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed
```

Output: `results/nadip_mac_cpu_multiseed/input_space_shift.json`

Target domain remains simulated stressor data, not Nigerian field telemetry.

The estimators in `src/evaluation/diagnostics.py` are correctly coded:

- MMD: biased RBF, σ = 1, dimension-normalised, source-standardised.
- Sinkhorn W1: ε = 0.01, cost / √d.
- Per-channel 1-D Wasserstein: exact.
- Optional MMD permutation test.

No archived multi-seed input-space JSON was present in the inventory examined. Thesis tables that require per-dataset / per-channel / per-stressor numbers should be regenerated from the existing checkpoints with:

```bash
python scripts/evaluate.py \
  --config configs/mac_cpu_experiment.yaml \
  --seeds 42 43 44 \
  --set paths.processed_dir=data/processed_candidate_v5 \
  --set paths.results_dir=results/nadip_mac_cpu_multiseed \
  --set paths.checkpoint_dir=checkpoints/nadip_mac_cpu_multiseed
```

The resulting `evaluation.json` contains `input_space_shift` and `embedding_shift`.

## Group-split integrity (user inventory of processed_candidate_v5)

| Check | Result |
|---|---|
| Unique groups | 1 527 |
| Groups in >1 split | 0 |
| Source label coverage | 100 % |
| Target label coverage | ~30 % (configured fraction) |
| RUL availability | CMAPSS only |

## Provenance and domain labels

- Domain 0 = clean public-benchmark source.
- Domain 1 = same windows after NigerianAugmentor stressors.
- 3W provenance (real/simulated) is recorded and respected during sampling.

All tables that present domain-shift numbers must carry the caption:  
“Target domain = simulated stressor conditions applied to public benchmark windows; not Nigerian field telemetry.”

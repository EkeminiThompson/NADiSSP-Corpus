# Colab DANN and RL Local Integration Report

## Experiment scope

This experiment demonstrates a reproducible proof-of-concept predictive
maintenance pipeline using synthetic heterogeneous sensor time-series.

The Google Colab stage trained a domain-adversarial neural encoder (DANN)
and a tabular Q-learning policy operating on embeddings from that encoder.
The downloaded model and policy were subsequently loaded in the local
Python environment and applied to six demonstration sensor windows.

**Data provenance:** Synthetic demonstration data. No Nigerian operator
telemetry or verified industrial field data was used.

## Training configuration

- Sensor channels: vibration, motor current, pressure, temperature.
- Sequence length: 50 time steps.
- Source-domain examples: 1,200.
- Shifted-domain examples: 1,200.
- DANN training: 8 epochs.
- Q-learning training: 2,500 episodes.
- Saved Q-table states: 38.
- Evaluation: 100 episodes per policy and domain.
- Policies: rule-based baseline and DANN-embedding Q-learning.

## Simulated evaluation results

| Domain | Policy | Episodes | Mean cost | Mean downtime | Mean failures |
|---|---|---:|---:|---:|---:|
| Source | Rule-based | 100 | 125.95 | 27.31 | 0 |
| Source | Q-learning | 100 | 56.95 | 4.31 | 0 |
| Shifted | Rule-based | 100 | 141.40 | 31.43 | 0 |
| Shifted | Q-learning | 100 | 72.52 | 8.60 | 0 |

The Q-learning policy showed lower simulated cost and downtime than the
rule-based baseline in both domains. No failures occurred in these
evaluation episodes.

These results are specific to the simulator and do not establish
real-world cost savings, failure prevention, or operational safety.

## Local checkpoint integration

- DANN encoder checkpoint loaded successfully.
- Saved normalization parameters loaded successfully.
- Q-learning policy loaded successfully.
- Six local sensor windows processed.
- Six of six windows mapped to states present in the saved Q-table.
- Six recommendations generated.
- Recommendations were marked as synthetic demonstration outputs.
- Operational authorization remained false.

## Limitations

1. Sensor sequences and labels are synthetic.
2. The source and shifted domains are simulated distributions.
3. The evaluation does not establish generalization to real industrial assets.
4. The tabular Q-learning policy is a prototype, not an approved maintenance controller.
5. The zero observed failures do not demonstrate failure prevention.
6. No operational deployment or safety certification is claimed.

## Reproducibility artifacts

See `checkpoints/colab_dann/` for the downloaded model, policy,
metadata and training/evaluation CSVs.

See `results/colab_dann/` for local recommendations and the SHA-256
integration manifest.

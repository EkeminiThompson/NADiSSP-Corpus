# Domain-Adaptive Predictive Maintenance with RL

## Project goal

Develop a reproducible proof-of-concept pipeline combining domain-adaptive
sensor representations and reinforcement learning to recommend maintenance
actions for heterogeneous oil and gas assets.

## Implementation

The project is organized into the following components:

- `src/environment.py` — simulated maintenance environment and action metrics.
- `src/domain_adaptation.py` — local statistical domain-alignment baseline.
- `src/agent.py` — tabular Q-learning agent.
- `src/train.py` — local baseline training.
- `src/evaluate.py` — local policy evaluation.
- `src/time_series_pipeline.py` — CSV validation, asset grouping and sliding-window generation.
- `src/colab_inference.py` — local inference using the exported Colab DANN encoder and Q-learning policy.
- `src/generate_report.py` — technical report generation.
- `src/finalize_evidence.py` — integration checks, artifact hashes and evidence report.
- `notebooks/domain_adaptation_rl.ipynb` — Colab experiment using a domain-adversarial neural encoder and RL policy.
- `tests/` — automated pipeline tests.

## Demonstration data

The included sensor dataset is synthetic and is intended for pipeline
demonstration and reproducibility. It contains two simulated assets and four
sensor channels:

- Vibration
- Motor current
- Pressure
- Temperature

The generated dataset contains six sliding windows. It is not real operator
telemetry and has not been field-validated.

## Colab experiment

The Colab notebook trains a domain-adversarial feature encoder on synthetic
source and shifted sensor sequences, then trains a Q-learning policy using
the learned representations.

The regenerated policy contains 38 saved Q-table states. The local inference
run processed six demonstration windows, with all six matching known states
in the saved policy. These are synthetic demonstration recommendations,
not operational maintenance instructions.

This Colab DANN experiment is separate from the local statistical
moment-alignment baseline described in `reports/technical_report.md`.
Their training configurations and evaluation results must not be conflated.

Exported artifacts are stored under:

`checkpoints/colab_dann/`

These include the encoder checkpoint, training history, experiment metadata,
and Q-learning policy.

## Local integration evidence

The exported encoder and policy were loaded by the local inference module.
The six synthetic windows produced six recommendations, and all six mapped
to known policy states.

Evidence is recorded in:

- `results/colab_dann/local_recommendations.csv`
- `results/colab_dann/integration_manifest.json`
- `reports/colab_dann_integration.md`

The manifest records SHA-256 hashes for the integration artifacts.

## Evaluation

The Colab evaluation compares a rule-based policy with the learned
Q-learning policy across synthetic source and shifted domains.

Reported cost and downtime values are simulator units, not Nigerian naira,
real operating expenditure, or measured downtime hours. No failures occurred
in the reported evaluation episodes; therefore, the results do not establish
failure prevention.

## Reproducibility checks

From the repository root, run:

```bash
python -m unittest discover -s experiments/industrial_pdm_rl/tests -v
python experiments/industrial_pdm_rl/src/finalize_evidence.py
```

## Limitations and next validation steps

This is a research prototype, not a production maintenance or safety system.
The current experiments use synthetic sensor sequences and a simulated
environment. The next validation stage requires appropriately authorized
industrial telemetry, documented asset and sensor metadata, representative
failure or maintenance labels, and evaluation with domain experts.

No operational deployment, safety certification, or real-world cost savings
are claimed.

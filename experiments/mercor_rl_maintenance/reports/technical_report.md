# Reinforcement-Learning Predictive Maintenance: Experimental Report

Generated (UTC): 2026-12-09T22:52:20.182529+00:00

## 1. Objective

Evaluate a lightweight Q-learning maintenance policy under source-like and shifted simulated operating conditions, comparing it with a rule-based policy and a Q-learning ablation without domain adaptation.

## 2. Method

- Environment: explicitly simulated equipment degradation and maintenance.
- Actions: monitor, inspect, maintain.
- Learning: tabular Q-learning.
- Domain adaptation: diagonal moment alignment of three observed features (risk, trend and telemetry quality).
- Training: 600 episodes, alternating source and shifted domains.
- Evaluation: 100 independent episodes for each of three policies in each of two domains (600 evaluation episodes total).
- Evaluation seeds are separate from training seeds.

## 3. Evaluation results

| Domain | Policy | Cost | Downtime | Failures | Safety violations |
|---|---|---:|---:|---:|---:|
| source | rule_based | 98.04 | 29.93 | 0.00 | 0.00 |
| source | q_learning_domain_adapted | 24.00 | 6.00 | 0.00 | 0.00 |
| source | q_learning_without_adaptation | 24.00 | 6.00 | 0.00 | 0.00 |
| shifted | rule_based | 117.03 | 32.98 | 0.00 | 0.00 |
| shifted | q_learning_domain_adapted | 35.40 | 8.85 | 0.00 | 0.00 |
| shifted | q_learning_without_adaptation | 46.83 | 11.75 | 0.00 | 0.00 |

## 4. Comparative findings

- **Source domain:** adapted Q-learning cost was 75.5% lower than the rule-based baseline; downtime was 80.0% lower.
- **Shifted domain:** adapted Q-learning cost was 69.8% lower than the rule-based baseline; downtime was 73.2% lower.
- **Shifted-domain ablation:** domain-adapted Q-learning cost was 24.4% lower and downtime was 24.7% lower than Q-learning without adaptation.

## 5. Limitations and interpretation

1. These results come from a simulated environment, not operational oil-and-gas equipment or Nigerian operator telemetry.
2. The domain adapter performs diagonal moment alignment; it is not a deep domain-adversarial neural representation learner.
3. The tabular Q-learning policy is a prototype, not a certified maintenance or safety system.
4. No equipment failures were observed in the reported evaluation. Therefore, these runs do not establish failure prevention or reliability.
5. Safety violations are simulator-defined events, not a formal industrial process-safety assessment.
6. The evaluation uses 100 episodes per policy/domain. Broader seed sweeps, statistical testing and real-data validation remain future work.

## 6. Reproducibility

From the repository root, with Python 3.11:

```bash
python experiments/mercor_rl_maintenance/src/train.py
python experiments/mercor_rl_maintenance/src/evaluate.py
python experiments/mercor_rl_maintenance/src/generate_report.py
```

Training and evaluation metrics are stored under `results/`; policy and adapter checkpoints are stored under `checkpoints/`.

## 7. Conclusion

In this simulated experiment, the Q-learning policy recorded lower maintenance cost and downtime than the rule-based baseline. The shifted-domain ablation also indicates a benefit from the implemented moment-alignment adapter under the chosen simulator settings. These findings are preliminary and require validation using representative sensor data and more extensive experiments before operational use.

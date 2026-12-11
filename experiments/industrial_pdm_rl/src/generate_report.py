"""Generate a reproducible report from the evaluation CSV."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def load_summary():
    with open(RESULTS / "evaluation_summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        (r["domain"], r["policy"], r["metric"]): {
            "mean": float(r["mean"]),
            "std": float(r["std"]),
            "episodes": int(r["episodes"]),
        }
        for r in rows
    }


def metric(data, domain, policy, name):
    return data[(domain, policy, name)]["mean"]


def reduction(baseline, candidate):
    if baseline == 0:
        return None
    return 100 * (baseline - candidate) / baseline


def main():
    data = load_summary()
    policies = [
        "rule_based",
        "q_learning_domain_adapted",
        "q_learning_without_adaptation",
    ]
    metrics = [
        "maintenance_cost",
        "downtime",
        "failures",
        "safety_violations",
        "inspections",
        "maintenance_actions",
    ]

    lines = [
        "# Reinforcement-Learning Predictive Maintenance: Experimental Report",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Objective",
        "",
        "Evaluate a lightweight Q-learning maintenance policy under source-like "
        "and shifted simulated operating conditions, comparing it with a "
        "rule-based policy and a Q-learning ablation without domain adaptation.",
        "",
        "## 2. Method",
        "",
        "- Environment: explicitly simulated equipment degradation and maintenance.",
        "- Actions: monitor, inspect, maintain.",
        "- Learning: tabular Q-learning.",
        "- Domain adaptation: diagonal moment alignment of three observed features "
        "(risk, trend and telemetry quality).",
        "- Training: 600 episodes, alternating source and shifted domains.",
        "- Evaluation: 100 independent episodes for each of three policies in each "
        "of two domains (600 evaluation episodes total).",
        "- Evaluation seeds are separate from training seeds.",
        "",
        "## 3. Evaluation results",
        "",
        "| Domain | Policy | Cost | Downtime | Failures | Safety violations |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for domain in ("source", "shifted"):
        for policy in policies:
            values = [
                metric(data, domain, policy, m)
                for m in (
                    "maintenance_cost",
                    "downtime",
                    "failures",
                    "safety_violations",
                )
            ]
            lines.append(
                f"| {domain} | {policy} | {values[0]:.2f} | "
                f"{values[1]:.2f} | {values[2]:.2f} | {values[3]:.2f} |"
            )

    lines += [
        "",
        "## 4. Comparative findings",
        "",
    ]

    for domain in ("source", "shifted"):
        baseline_cost = metric(data, domain, "rule_based", "maintenance_cost")
        adapted_cost = metric(data, domain, "q_learning_domain_adapted", "maintenance_cost")
        baseline_down = metric(data, domain, "rule_based", "downtime")
        adapted_down = metric(data, domain, "q_learning_domain_adapted", "downtime")
        lines.append(
            f"- **{domain.capitalize()} domain:** adapted Q-learning cost "
            f"was {reduction(baseline_cost, adapted_cost):.1f}% lower than "
            f"the rule-based baseline; downtime was "
            f"{reduction(baseline_down, adapted_down):.1f}% lower."
        )

    raw_cost = metric(data, "shifted", "q_learning_without_adaptation", "maintenance_cost")
    adapted_cost = metric(data, "shifted", "q_learning_domain_adapted", "maintenance_cost")
    raw_down = metric(data, "shifted", "q_learning_without_adaptation", "downtime")
    adapted_down = metric(data, "shifted", "q_learning_domain_adapted", "downtime")
    lines.append(
        f"- **Shifted-domain ablation:** domain-adapted Q-learning cost was "
        f"{reduction(raw_cost, adapted_cost):.1f}% lower and downtime was "
        f"{reduction(raw_down, adapted_down):.1f}% lower than Q-learning "
        f"without adaptation."
    )

    lines += [
        "",
        "## 5. Limitations and interpretation",
        "",
        "1. These results come from a simulated environment, not operational "
        "oil-and-gas equipment or Nigerian operator telemetry.",
        "2. The domain adapter performs diagonal moment alignment; it is not a "
        "deep domain-adversarial neural representation learner.",
        "3. The tabular Q-learning policy is a prototype, not a certified "
        "maintenance or safety system.",
        "4. No equipment failures were observed in the reported evaluation. "
        "Therefore, these runs do not establish failure prevention or reliability.",
        "5. Safety violations are simulator-defined events, not a formal "
        "industrial process-safety assessment.",
        "6. The evaluation uses 100 episodes per policy/domain. Broader seed "
        "sweeps, statistical testing and real-data validation remain future work.",
        "",
        "## 6. Reproducibility",
        "",
        "From the repository root, with Python 3.11:",
        "",
        "```bash",
        "python experiments/industrial_pdm_rl/src/train.py",
        "python experiments/industrial_pdm_rl/src/evaluate.py",
        "python experiments/industrial_pdm_rl/src/generate_report.py",
        "```",
        "",
        "Training and evaluation metrics are stored under `results/`; policy "
        "and adapter checkpoints are stored under `checkpoints/`.",
        "",
        "## 7. Conclusion",
        "",
        "In this simulated experiment, the Q-learning policy recorded lower "
        "maintenance cost and downtime than the rule-based baseline. The "
        "shifted-domain ablation also indicates a benefit from the implemented "
        "moment-alignment adapter under the chosen simulator settings. These "
        "findings are preliminary and require validation using representative "
        "sensor data and more extensive experiments before operational use.",
        "",
    ]

    report_path = REPORTS / "technical_report.md"
    report_path.write_text("\n".join(lines))

    summary_path = REPORTS / "experiment_summary.json"
    summary_path.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "training_episodes": 600,
        "evaluation_episodes": 600,
        "policies": policies,
        "domains": ["source", "shifted"],
        "metrics": metrics,
        "report": report_path.relative_to(ROOT.parent.parent).as_posix(),
        "interpretation": "simulated prototype; not field validated",
    }, indent=2))

    print(f"Report: {report_path}")
    print(f"Summary: {summary_path}")
    print("Report generation completed.")


if __name__ == "__main__":
    main()

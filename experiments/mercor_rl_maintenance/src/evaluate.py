"""Repeated-seed evaluation of maintenance policies."""

import csv
from pathlib import Path
from statistics import mean, stdev

from environment import MaintenanceEnvironment
from domain_adaptation import DomainAdapter
from agent import QLearningAgent
from train import vector, ROOT


def rule_policy(obs):
    if obs["risk"] >= 0.30:
        return "maintain"
    if obs["risk"] >= 0.13:
        return "inspect"
    return "monitor"


def run_episode(policy, domain, seed):
    env = MaintenanceEnvironment(seed=seed, max_steps=40)
    obs = env.reset(domain)
    done = False

    while not done:
        if policy.__name__ == "adapted_policy":
            action = policy(obs, domain)
        else:
            action = policy(obs)
        obs, reward, done, info = env.step(action)

    return info["metrics"]


def main():
    adapter = DomainAdapter.load(ROOT / "checkpoints" / "domain_adapter.json")
    agent = QLearningAgent.load(ROOT / "checkpoints" / "q_learning_policy.json")

    def adapted_policy(obs, domain):
        features = adapter.transform(vector(obs), domain)
        return agent.act(features)

    def raw_policy(obs):
        return agent.act(vector(obs))

    policies = {
        "rule_based": rule_policy,
        "q_learning_domain_adapted": adapted_policy,
        "q_learning_without_adaptation": raw_policy,
    }

    episode_rows = []
    summary_rows = []

    for domain in ("source", "shifted"):
        for policy_name, policy in policies.items():
            results = [
                run_episode(policy, domain, seed=90000 + i)
                for i in range(100)
            ]

            for i, metrics in enumerate(results):
                episode_rows.append({
                    "domain": domain,
                    "policy": policy_name,
                    "seed": 90000 + i,
                    **metrics,
                })

            for metric in results[0]:
                values = [r[metric] for r in results]
                summary_rows.append({
                    "domain": domain,
                    "policy": policy_name,
                    "metric": metric,
                    "mean": round(mean(values), 4),
                    "std": round(stdev(values), 4),
                    "episodes": len(values),
                })

            print(
                f"{domain:8s} | {policy_name:32s} | "
                f"cost={mean(r['maintenance_cost'] for r in results):.2f} | "
                f"failures={mean(r['failures'] for r in results):.2f} | "
                f"downtime={mean(r['downtime'] for r in results):.2f}"
            )

    with open(ROOT / "results" / "evaluation_episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=episode_rows[0].keys())
        writer.writeheader()
        writer.writerows(episode_rows)

    with open(ROOT / "results" / "evaluation_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nEvaluation completed: 600 episodes.")
    print("Saved evaluation_episodes.csv and evaluation_summary.csv.")


if __name__ == "__main__":
    main()

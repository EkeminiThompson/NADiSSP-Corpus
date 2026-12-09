"""Fit domain alignment and train the maintenance Q-learning policy."""

import csv
import random
from pathlib import Path

from environment import MaintenanceEnvironment
from domain_adaptation import DomainAdapter
from agent import QLearningAgent

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "checkpoints").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)


def vector(obs):
    return [obs["risk"], obs["trend"], obs["telemetry"]]


def main():
    rng = random.Random(2026)
    source_calibration, target_calibration = [], []

    for i in range(300):
        for domain, destination in (
            ("source", source_calibration),
            ("shifted", target_calibration),
        ):
            env = MaintenanceEnvironment(seed=1000 + i)
            obs = env.reset(domain)
            destination.append(vector(obs))

    adapter = DomainAdapter().fit(source_calibration, target_calibration)
    adapter.save(ROOT / "checkpoints" / "domain_adapter.json")

    agent = QLearningAgent(seed=2026)
    rows = []

    for episode in range(600):
        domain = "source" if episode % 2 == 0 else "shifted"
        env = MaintenanceEnvironment(seed=episode + 5000)
        obs = env.reset(domain)
        done = False
        total_reward = 0.0

        while not done:
            raw = vector(obs)
            features = adapter.transform(raw, domain)
            action = agent.act(features, explore=True)
            next_obs, reward, done, info = env.step(action)
            next_features = adapter.transform(vector(next_obs), domain)
            agent.update(features, action, reward, next_features, done)
            obs = next_obs
            total_reward += reward

        rows.append({
            "episode": episode + 1,
            "domain": domain,
            "total_reward": round(total_reward, 3),
            **info["metrics"],
        })

    agent.save(ROOT / "checkpoints" / "q_learning_policy.json")
    with open(ROOT / "results" / "training_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Training complete.")
    print(f"Episodes: {len(rows)}")
    print("Saved domain adapter and Q-learning policy.")
    print(f"Checkpoint directory: {ROOT / 'checkpoints'}")


if __name__ == "__main__":
    main()

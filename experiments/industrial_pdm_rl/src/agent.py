"""Tabular Q-learning maintenance policy."""

import json
import random


def state_key(features):
    risk, trend, telemetry = features
    risk_bin = min(4, max(0, int(risk * 5)))
    trend_bin = 1 if trend > 0.015 else 0
    telemetry_bin = int(telemetry >= 0.5)
    return f"{risk_bin}:{trend_bin}:{telemetry_bin}"


class QLearningAgent:
    def __init__(self, alpha=0.15, gamma=0.95, epsilon=0.2, seed=42):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q = {}
        self.actions = ("monitor", "inspect", "maintain")

    def values(self, state):
        return self.q.setdefault(state, [0.0, 0.0, 0.0])

    def act(self, features, explore=False):
        state = state_key(features)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.actions[max(range(3), key=lambda i: self.values(state)[i])]

    def update(self, features, action, reward, next_features, done):
        state = state_key(features)
        next_state = state_key(next_features)
        index = self.actions.index(action)
        future = 0.0 if done else max(self.values(next_state))
        old = self.values(state)[index]
        self.values(state)[index] = old + self.alpha * (
            reward + self.gamma * future - old
        )

    def save(self, path):
        with open(path, "w") as f:
            json.dump({
                "q": self.q,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
            }, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        agent = cls(data["alpha"], data["gamma"], data["epsilon"])
        agent.q = data["q"]
        return agent

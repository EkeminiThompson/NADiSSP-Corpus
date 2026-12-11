"""Illustrative simulated predictive-maintenance environment."""

import random

ACTIONS = ("monitor", "inspect", "maintain")


class MaintenanceEnvironment:
    def __init__(self, seed=42, max_steps=40):
        self.rng = random.Random(seed)
        self.max_steps = max_steps

    def reset(self, domain="source"):
        if domain not in ("source", "shifted"):
            raise ValueError("domain must be source or shifted")
        self.domain = domain
        self.health = self.rng.uniform(75, 95)
        self.previous_risk = 0.0
        self.steps = 0
        self.metrics = {
            "maintenance_cost": 0.0,
            "downtime": 0,
            "failures": 0,
            "safety_violations": 0,
            "inspections": 0,
            "maintenance_actions": 0,
        }
        return self.observe()

    def observe(self):
        true_risk = max(0.0, min(1.0, (100 - self.health) / 100))
        noise = 0.035 if self.domain == "source" else 0.13
        measured = max(0.0, min(1.0, true_risk + self.rng.gauss(0, noise)))
        trend = measured - self.previous_risk
        telemetry = 1.0 if self.rng.random() > (
            0.05 if self.domain == "source" else 0.28
        ) else 0.0
        self.previous_risk = measured
        return {
            "risk": measured,
            "trend": trend,
            "telemetry": telemetry,
        }

    def step(self, action):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        cost = 0.0
        downtime = 0

        if action == "inspect":
            cost += 3.0
            downtime += 1
            self.metrics["inspections"] += 1
        elif action == "maintain":
            cost += 12.0
            downtime += 3
            self.health = min(100.0, self.health + 38.0)
            self.metrics["maintenance_actions"] += 1

        degradation = self.rng.uniform(1.0, 3.0)
        if self.domain == "shifted":
            degradation *= 1.6
        self.health -= degradation

        failed = self.health <= 0
        if failed:
            cost += 60.0
            downtime += 8
            self.metrics["failures"] += 1
            self.health = 5.0

        unsafe = self.health < 20 and action != "maintain"
        if unsafe:
            cost += 25.0
            self.metrics["safety_violations"] += 1

        self.metrics["maintenance_cost"] += cost
        self.metrics["downtime"] += downtime
        self.steps += 1
        done = failed or self.steps >= self.max_steps

        reward = -(cost + downtime * 1.5)
        if unsafe:
            reward -= 20.0

        return self.observe(), reward, done, {
            "cost": cost,
            "downtime": downtime,
            "failure": failed,
            "safety_violation": unsafe,
            "metrics": dict(self.metrics),
        }

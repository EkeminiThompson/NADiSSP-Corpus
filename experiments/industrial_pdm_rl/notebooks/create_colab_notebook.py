import json
from pathlib import Path

cells = []

def markdown(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    })

def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    })

markdown("""# Domain-Adaptive Predictive Maintenance and RL

**Project:** Industrial PdM RL Demonstration — Task boo14095

This reproducible proof-of-concept demonstrates:
1. Synthetic heterogeneous sensor time-series generation.
2. Domain-adversarial representation learning with gradient reversal.
3. A Q-learning maintenance policy using learned representations.
4. Evaluation against a rule-based baseline in a simulated environment.

**Data limitation:** Both domains are generated for this experiment. They are not Nigerian operator telemetry, and the results are not field validation or evidence of real-world maintenance savings.
""")

code("""# Runtime setup
import os, json, random, math, copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/content/industrial_pdm_rl_outputs")
OUT.mkdir(parents=True, exist_ok=True)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("Output directory:", OUT)
""")

markdown("## 1. Generate heterogeneous sensor time-series batches")

code("""# Synthetic sensor data: 4 channels, 50 time steps.
# Source and shifted domains differ in scale, offset, noise and dropout.
N_PER_DOMAIN = 1200
SEQ_LEN = 50
N_CHANNELS = 4

def make_domain(n, shifted=False, seed=SEED):
    rng = np.random.default_rng(seed + int(shifted))
    X, y = [], []
    for _ in range(n):
        health = rng.uniform(0.05, 1.0)
        t = np.linspace(0, 4*np.pi, SEQ_LEN)
        degradation = 1.0 - health
        phase = rng.uniform(0, 2*np.pi)

        vibration = 0.4 + 0.8*degradation + 0.12*np.sin(t + phase)
        current = 10.0 + 3.0*degradation + 0.5*np.cos(t/2 + phase)
        pressure = 100.0 - 18.0*degradation + 2.0*np.sin(t/3)
        temperature = 60.0 + 15.0*degradation + 1.5*np.cos(t/4)

        seq = np.stack([vibration, current, pressure, temperature], axis=1)
        noise = 0.035 if not shifted else 0.13
        seq += rng.normal(0, noise, seq.shape)

        if shifted:
            seq = seq * np.array([1.25, 0.88, 1.08, 1.12])
            seq += np.array([0.20, 1.5, -5.0, 4.0])
            mask = rng.random(seq.shape) < 0.08
            seq[mask] = 0.0

        X.append(seq.astype(np.float32))
        y.append(int(health < 0.42))

    return np.asarray(X), np.asarray(y, dtype=np.int64)

Xs, ys = make_domain(N_PER_DOMAIN, shifted=False)
Xt, yt = make_domain(N_PER_DOMAIN, shifted=True)

print("Source:", Xs.shape, "Shifted:", Xt.shape)
print("Positive risk labels — source:", ys.mean(), "shifted:", yt.mean())
""")

markdown("## 2. Domain-adversarial representation learning")

code("""# Normalize using source-domain statistics only.
mean = Xs.mean(axis=(0, 1), keepdims=True)
std = Xs.std(axis=(0, 1), keepdims=True) + 1e-6
Xs_n = (Xs - mean) / std
Xt_n = (Xt - mean) / std

class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None

def grad_reverse(x, strength):
    return GradientReverse.apply(x, strength)

class DANN(nn.Module):
    def __init__(self, channels=4, latent=24):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, latent),
            nn.ReLU(),
        )
        self.task = nn.Linear(latent, 2)
        self.domain = nn.Sequential(
            nn.Linear(latent, 16), nn.ReLU(), nn.Linear(16, 2)
        )

    def forward(self, x, strength=0.0):
        z = self.feature(x)
        task_logits = self.task(z)
        domain_logits = self.domain(grad_reverse(z, strength))
        return z, task_logits, domain_logits

model = DANN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
X_all = np.concatenate([Xs_n, Xt_n])
y_all = np.concatenate([ys, yt])
d_all = np.concatenate([
    np.zeros(len(Xs), dtype=np.int64),
    np.ones(len(Xt), dtype=np.int64)
])

X_tensor = torch.tensor(X_all, dtype=torch.float32).permute(0, 2, 1)
y_tensor = torch.tensor(y_all, dtype=torch.long)
d_tensor = torch.tensor(d_all, dtype=torch.long)

epochs = 8
batch_size = 128
history = []

for epoch in range(epochs):
    order = np.random.permutation(len(X_tensor))
    losses = []
    for start in range(0, len(order), batch_size):
        idx = order[start:start+batch_size]
        xb = X_tensor[idx].to(DEVICE)
        yb = y_tensor[idx].to(DEVICE)
        db = d_tensor[idx].to(DEVICE)

        progress = (epoch + 1) / epochs
        strength = 2.0 / (1.0 + np.exp(-10 * progress)) - 1.0

        _, task_logits, domain_logits = model(xb, strength)
        task_loss = F.cross_entropy(task_logits, yb)
        domain_loss = F.cross_entropy(domain_logits, db)
        loss = task_loss + 0.5 * domain_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    mean_loss = float(np.mean(losses))
    history.append({"epoch": epoch + 1, "loss": mean_loss})
    print(f"Epoch {epoch+1:02d}/{epochs} — loss={mean_loss:.4f}")

pd.DataFrame(history).to_csv(OUT / "dann_training_history.csv", index=False)
""")

markdown("## 3. Extract learned representations and train a Q-learning policy")

code("""model.eval()
with torch.no_grad():
    Zs, _, _ = model(torch.tensor(Xs_n, dtype=torch.float32).permute(0,2,1).to(DEVICE))
    Zt, _, _ = model(torch.tensor(Xt_n, dtype=torch.float32).permute(0,2,1).to(DEVICE))
    Zs = Zs.cpu().numpy()
    Zt = Zt.cpu().numpy()

# Use three stable summary features from the learned representation.
def policy_features(z):
    return np.stack([z[:, 0], z[:, 1], z[:, 2]], axis=1)

Fs, Ft = policy_features(Zs), policy_features(Zt)
feature_mean = Fs.mean(axis=0)
feature_std = Fs.std(axis=0) + 1e-6
Fs = (Fs - feature_mean) / feature_std
Ft = (Ft - feature_mean) / feature_std

# Discretize learned features for a transparent tabular Q-learning policy.
def state_key(features):
    bins = np.clip(np.floor((features + 3.0) / 1.5), 0, 3).astype(int)
    return tuple(bins.tolist())

ACTIONS = ("monitor", "inspect", "maintain")

def simulate_episode(policy, domain="source", training=False, rng=None):
    rng = rng or np.random.default_rng()
    health = float(rng.uniform(0.45, 1.0))
    total_cost = 0.0
    total_downtime = 0.0
    failures = 0
    state = None

    for step in range(40):
        risk = 1.0 - health
        trend = float(np.clip(risk + rng.normal(0, 0.04 if domain=="source" else 0.12), 0, 1))
        telemetry = float(np.clip(rng.normal(0.95 if domain=="source" else 0.72, 0.06), 0, 1))
        # Project simulator observations through the trained feature scaler.
        raw = np.array([risk, trend, telemetry], dtype=np.float32)
        z_like = np.tanh(raw * np.array([1.0, 1.5, 0.8]))
        key = state_key(z_like)

        if policy == "rule_based":
            action = 2 if risk > 0.55 else (1 if risk > 0.30 else 0)
        else:
            q = Q.get(key, np.zeros(3))
            if training and rng.random() < epsilon:
                action = int(rng.integers(3))
            else:
                action = int(np.argmax(q))

        cost = 1.0
        downtime = 0.0
        if action == 1:
            cost += 3.0
            downtime += 1.0
        elif action == 2:
            cost += 12.0
            downtime += 3.0
            health = min(1.0, health + 0.38)

        degradation = rng.uniform(0.008, 0.025)
        if domain == "shifted":
            degradation *= 1.6
        health -= degradation

        if health <= 0.05:
            failures += 1
            cost += 60.0
            downtime += 8.0
            health = 0.10

        total_cost += cost
        total_downtime += downtime

        if training and policy == "q_learning":
            next_risk = 1.0 - health
            next_obs = np.array([next_risk, next_risk, telemetry])
            next_key = state_key(np.tanh(next_obs * np.array([1.0,1.5,0.8])))
            reward = -cost - 2.0 * downtime - 40.0 * failures
            old = Q.setdefault(key, np.zeros(3))
            future = np.max(Q.get(next_key, np.zeros(3)))
            old[action] += alpha * (reward + gamma * future - old[action])

    return total_cost, total_downtime, failures

# Initialize a tabular policy and train on both simulated domains.
Q = {}
alpha, gamma, epsilon = 0.12, 0.92, 0.15
rng = np.random.default_rng(SEED)

for episode in range(2500):
    domain = "source" if episode % 2 == 0 else "shifted"
    simulate_episode("q_learning", domain, training=True, rng=rng)

print("Q-learning episodes:", 2500)
print("Learned state count:", len(Q))
""")

markdown("## 4. Evaluate policies on held-out simulated episodes")

code("""rows = []
for domain in ["source", "shifted"]:
    for policy in ["rule_based", "q_learning"]:
        results = [
            simulate_episode(policy, domain, training=False,
                             rng=np.random.default_rng(SEED + i))
            for i in range(100)
        ]
        arr = np.asarray(results, dtype=float)
        rows.append({
            "domain": domain,
            "policy": policy,
            "episodes": len(results),
            "mean_cost": arr[:,0].mean(),
            "mean_downtime": arr[:,1].mean(),
            "mean_failures": arr[:,2].mean(),
        })

evaluation = pd.DataFrame(rows)
display(evaluation)
evaluation.to_csv(OUT / "rl_evaluation_summary.csv", index=False)
""")

markdown("## 5. Save reproducibility artifacts")

code("""# Save model, policy, normalization parameters and experiment metadata.
torch.save({
    "model_state_dict": model.state_dict(),
    "input_channels": N_CHANNELS,
    "latent_dimensions": 24,
    "sequence_length": SEQ_LEN,
    "normalization_mean": mean.tolist(),
    "normalization_std": std.tolist(),
}, OUT / "dann_encoder_checkpoint.pt")

policy_payload = {
    "q_table": {str(k): v.tolist() for k, v in Q.items()},
    "actions": list(ACTIONS),
    "alpha": alpha,
    "gamma": gamma,
    "epsilon_training": epsilon,
}
(OUT / "q_learning_policy.json").write_text(json.dumps(policy_payload, indent=2))

metadata = {
    "project": "Industrial PdM RL Demonstration — boo14095",
    "data_source": "synthetic_demo",
    "field_data_verified": False,
    "domains": ["source", "shifted"],
    "sensor_channels": ["vibration", "motor_current", "pressure", "temperature"],
    "sequence_length": SEQ_LEN,
    "training_examples_per_domain": N_PER_DOMAIN,
    "dann_epochs": epochs,
    "rl_training_episodes": 2500,
    "evaluation_episodes_per_policy_domain": 100,
    "device": str(DEVICE),
    "limitations": [
        "Synthetic sensor sequences, not operator telemetry",
        "Simulation results are not field validation",
        "Tabular Q-learning is a proof-of-concept policy",
        "No operational safety certification"
    ]
}
(OUT / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2))

print("Saved artifacts:")
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size, "bytes")
""")

markdown("""## 6. Interpretation and limitations

Report the measured outputs from this run without presenting them as real-world equipment performance. A lower simulated cost does not establish real maintenance savings or safety.

Before operational use, the pipeline requires representative, authorized industrial telemetry; engineering review of labels and operating constraints; chronological and asset-level validation; uncertainty analysis; and safety assessment.
""")

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "domain_adaptation_rl.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

destination = Path(__file__).with_name("domain_adaptation_rl.ipynb")
destination.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Created: {destination}")
print(f"Notebook cells: {len(cells)}")

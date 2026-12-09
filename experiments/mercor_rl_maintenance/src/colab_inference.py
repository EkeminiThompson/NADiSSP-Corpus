"""Load the Colab DANN checkpoint and generate local demo recommendations."""

import argparse
import re
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


SENSORS = ["vibration", "motor_current", "pressure", "temperature"]
ACTIONS = ["monitor", "inspect", "maintain"]


class DANNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 24),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.feature(x)


def load_artifacts(checkpoint_path, policy_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    encoder = DANNEncoder()
    incompatible = encoder.load_state_dict(
        checkpoint["model_state_dict"],
        strict=False,
    )

    if incompatible.missing_keys:
        raise RuntimeError(
            f"Missing encoder weights: {incompatible.missing_keys}"
        )

    unexpected = set(incompatible.unexpected_keys)
    allowed = {
        "task.weight", "task.bias",
        "domain.0.weight", "domain.0.bias",
        "domain.2.weight", "domain.2.bias",
    }
    if unexpected != allowed:
        raise RuntimeError(
            f"Unexpected checkpoint keys: {sorted(unexpected)}"
        )

    print("Loaded trained DANN feature encoder successfully.")
    encoder.eval()

    policy_data = json.loads(Path(policy_path).read_text())
    q_table = {}
    for key, value in policy_data["q_table"].items():
        # Parse keys such as (5, 4, 3) and
        # (np.int64(5), np.int64(4), np.int64(3)).
        parts = key.strip().strip("()").split(",")

        if len(parts) != 3:
            raise ValueError(f"Invalid Q-table state key: {key!r}")

        state_values = []
        for part in parts:
            token = part.strip()
            if "(" in token:
                token = token.rsplit("(", 1)[-1]
            token = token.replace(")", "").strip()
            state_values.append(int(token))

        state = tuple(state_values)
        q_values = np.asarray(value, dtype=float)

        if q_values.shape != (3,):
            raise ValueError(f"Invalid Q-values for state {key!r}")

        q_table[state] = q_values

    mean = np.asarray(checkpoint["normalization_mean"]).reshape(1, 1, 4)
    std = np.asarray(checkpoint["normalization_std"]).reshape(1, 1, 4)

    return encoder, q_table, mean, std


def recommend(encoder, q_table, mean, std, windows_path, output_path):
    grouped = {}

    with Path(windows_path).open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"window_id", "asset_id", "step", *SENSORS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")

        for row in reader:
            grouped.setdefault(row["window_id"], []).append(row)

    results = []

    for window_id, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: int(r["step"]))

        if len(rows) != 50:
            raise ValueError(
                f"{window_id}: expected 50 rows, got {len(rows)}"
            )

        sequence = np.asarray(
            [[float(row[s]) for s in SENSORS] for row in rows],
            dtype=np.float32,
        )

        if not np.isfinite(sequence).all():
            raise ValueError(f"Non-finite sensor values in {window_id}")

        normalized = (sequence - mean.reshape(1, 4)) / std.reshape(1, 4)
        tensor = torch.tensor(
            normalized.T[None, :, :], dtype=torch.float32
        )

        with torch.no_grad():
            embedding = encoder(tensor).numpy()[0]

        state = tuple(
            np.clip(np.floor(embedding[:3] * 2), 0, 5).astype(int)
        )

        q_values = q_table.get(state, np.zeros(3))
        action_index = int(np.argmax(q_values))

        results.append({
            "window_id": window_id,
            "asset_id": rows[0]["asset_id"],
            "policy_state": str(state),
            "recommendation": ACTIONS[action_index],
            "q_value": float(q_values[action_index]),
            "known_policy_state": state in q_table,
            "data_source": "synthetic_demo",
            "operational_authorization": False,
        })

    if not results:
        raise ValueError("No sensor windows found")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"Windows processed: {len(results)}")
    print(f"Policy states found: {sum(r['known_policy_state'] for r in results)}")
    print(f"Recommendations saved: {output_path}")
    for row in results:
        print(
            row["window_id"],
            "->",
            row["recommendation"],
            "| known state:",
            row["known_policy_state"],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="experiments/mercor_rl_maintenance/checkpoints/colab_dann/dann_encoder_checkpoint.pt",
    )
    parser.add_argument(
        "--policy",
        default="experiments/mercor_rl_maintenance/checkpoints/colab_dann/q_learning_policy.json",
    )
    parser.add_argument(
        "--windows",
        default="experiments/mercor_rl_maintenance/data/demo/sensor_windows.csv",
    )
    parser.add_argument(
        "--output",
        default="experiments/mercor_rl_maintenance/results/colab_dann/local_recommendations.csv",
    )
    args = parser.parse_args()

    encoder, q_table, mean, std = load_artifacts(
        args.checkpoint, args.policy
    )
    recommend(
        encoder, q_table, mean, std, args.windows, args.output
    )


if __name__ == "__main__":
    main()

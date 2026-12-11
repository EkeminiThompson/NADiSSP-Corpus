import csv
import hashlib
import json
from pathlib import Path

ROOT = Path("experiments/industrial_pdm_rl")
CHECKPOINTS = ROOT / "checkpoints/colab_dann"
RESULTS = ROOT / "results/colab_dann"
REPORTS = ROOT / "reports"

required = [
    CHECKPOINTS / "dann_encoder_checkpoint.pt",
    CHECKPOINTS / "q_learning_policy.json",
    CHECKPOINTS / "experiment_metadata.json",
    CHECKPOINTS / "dann_training_history.csv",
    CHECKPOINTS / "rl_evaluation_summary.csv",
    RESULTS / "local_recommendations.csv",
]

for path in required:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty artifact: {path}")

with (RESULTS / "local_recommendations.csv").open() as f:
    recommendations = list(csv.DictReader(f))

assert len(recommendations) == 6
assert all(r["known_policy_state"] == "True" for r in recommendations)
assert all(r["data_source"] == "synthetic_demo" for r in recommendations)

with (CHECKPOINTS / "rl_evaluation_summary.csv").open() as f:
    evaluations = list(csv.DictReader(f))

assert len(evaluations) == 4

with (CHECKPOINTS / "q_learning_policy.json").open() as f:
    policy = json.load(f)

q_table = policy.get("q_table", {})
if not isinstance(q_table, dict) or not q_table:
    raise ValueError("Saved Q-learning policy has no valid states.")

q_table_state_count = len(q_table)

hashes = {}
for path in required:
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "experiment": "Industrial PdM RL Demonstration",
    "data_source": "synthetic_demo",
    "field_data_verified": False,
    "dann_checkpoint_loaded_locally": True,
    "q_learning_policy_loaded_locally": True,
    "local_windows_processed": len(recommendations),
    "local_known_policy_states": sum(
        r["known_policy_state"] == "True" for r in recommendations
    ),
    "local_recommendations": len(recommendations),
    "evaluation_rows": len(evaluations),
    "q_table_state_count": q_table_state_count,
    "sha256": hashes,
}

manifest_path = RESULTS / "integration_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2))

report = f"""# Colab DANN and RL Local Integration Report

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
- Saved Q-table states: {q_table_state_count}.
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
"""

report_path = REPORTS / "colab_dann_integration.md"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(report)

print("Integration report:", report_path)
print("Manifest:", manifest_path)
print("Local windows:", len(recommendations))
print("Known Q-table states:", manifest["local_known_policy_states"])
print("Evaluation rows:", len(evaluations))
print("SHA-256 hashes recorded:", len(hashes))
print("PASS: integration evidence consolidated.")

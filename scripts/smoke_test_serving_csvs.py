#!/usr/bin/env python3
"""Call the local full NADiP API with exported real benchmark sensor-window CSVs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def get_json(url: str) -> dict:
    with urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--csv-dir", type=Path, default=Path("/tmp/nadip_serving_windows"))
    args = parser.parse_args()
    base = args.api.rstrip("/")

    health = get_json(f"{base}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"API is not healthy: {health}")
    if health.get("runtime") != "full" or not health.get("xgboost_ensemble_included"):
        raise RuntimeError("This smoke test requires the full neural + XGBoost runtime.")
    schema = get_json(f"{base}/schema")
    datasets = {item["id"]: item for item in schema["datasets"]}
    files = sorted(args.csv_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No benchmark CSV windows found in {args.csv_dir}")

    results = []
    for path in files:
        dataset = path.name.split("_", 1)[0]
        if dataset not in datasets:
            raise ValueError(f"{path.name}: dataset prefix '{dataset}' is not served by this checkpoint.")
        spec = datasets[dataset]
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError(f"{path}: missing CSV header.")
            columns = {name.strip().lower(): name for name in reader.fieldnames}
            missing = [name for name in spec["channels"] if name.lower() not in columns]
            if missing:
                raise ValueError(f"{path}: missing required channels {missing}")
            rows = list(reader)
        window = int(schema["window"])
        if len(rows) < window:
            raise ValueError(f"{path}: needs {window} rows; found {len(rows)}")
        matrix = []
        for row in rows[-window:]:
            values = []
            for channel in spec["channels"]:
                raw = (row.get(columns[channel.lower()]) or "").strip()
                values.append(None if raw == "" else float(raw))
            matrix.append(values)
        payload = {
            "asset_id": f"local-smoke-{path.stem}"[:128],
            "dataset": dataset,
            "window": matrix,
            "offline": False,
        }
        result = post_json(f"{base}/predict", payload)
        if not result.get("xgboost_ensemble_included"):
            raise RuntimeError(f"{path}: prediction did not use the full XGBoost ensemble: {result}")
        probability = result.get("fault_probability")
        neural = result.get("neural_fault_probability")
        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise RuntimeError(f"{path}: invalid ensemble fault probability: {probability}")
        if not isinstance(neural, (int, float)) or not 0 <= neural <= 1:
            raise RuntimeError(f"{path}: invalid neural fault probability: {neural}")
        if result.get("source") != "cloud":
            raise RuntimeError(f"{path}: expected a fresh cloud inference, got {result.get('source')}")
        results.append({
            "file": str(path), "dataset": dataset, "rows_used": window,
            "channels": len(spec["channels"]), "model_scope": result.get("model_scope"),
            "xgboost_ensemble_included": result.get("xgboost_ensemble_included"),
            "fault_probability": probability, "neural_fault_probability": neural,
            "rul_cycles": result.get("rul_cycles"), "data_quality": result.get("data_quality"),
            "alert": result.get("alert"), "source": result.get("source"),
        })

    print(json.dumps({"health": health, "predictions": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

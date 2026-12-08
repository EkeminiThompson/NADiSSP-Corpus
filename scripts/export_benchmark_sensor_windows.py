#!/usr/bin/env python3
"""Export genuine benchmark sensor windows for local NADiP serving smoke tests.

No synthetic values or labels are generated. The script reads the local benchmark
files using the repository's canonical loaders and writes raw sensor channels only.
The seed-42 serving checkpoint currently supports CMAPSS and 3W.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.data.loaders import DatasetNotFound, load_cmapss, load_w3
from src.data.schema import channel_names


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unit"


def write_window(dataset: str, unit: str, source: str, provenance: str,
                 values, channels, output: Path, window: int) -> dict:
    frame = pd.DataFrame(values[-window:], columns=channels)
    if len(frame) != window:
        raise ValueError(f"{dataset}/{unit}: expected {window} rows, got {len(frame)}")
    path = output / f"{dataset}_{safe_name(unit)}.csv"
    frame.to_csv(path, index=False)
    return {
        "dataset": dataset, "unit": unit, "source": source,
        "provenance": provenance, "csv": str(path),
        "rows": len(frame), "channels": channels,
        "contains_labels": False,
        "selection": f"last {window} chronological sensor observations from one benchmark series",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/nadip_serving_windows"))
    args = parser.parse_args()

    metadata_path = args.model_dir / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"{metadata_path} is missing. Run scripts/export_serving_model.py first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta = metadata["corpus_meta"]
    window = int(meta["window"])
    supported = set(meta.get("normalizers", {}))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    if "cmapss" in supported:
        data_cfg = metadata["config"]["data"]
        try:
            series = load_cmapss(
                args.raw_dir,
                list(data_cfg.get("cmapss_subsets", ["FD001", "FD002", "FD003", "FD004"])),
                float(data_cfg.get("critical_rul", 30)),
                float(data_cfg.get("early_degradation_rul", 70)),
            )
            test_series = [s for s in series if s.meta.get("part") == "test" and len(s.X) >= window]
            candidates = test_series or [s for s in series if len(s.X) >= window]
            if not candidates:
                raise DatasetNotFound("CMAPSS files were found, but no series is long enough for the serving window.")
            selected = max(candidates, key=lambda s: len(s.X))
            manifest.append(write_window(
                "cmapss", selected.unit, f"NASA CMAPSS {selected.meta.get('subset', '')} {selected.meta.get('part', '')}",
                "benchmark", selected.X, channel_names("cmapss"), args.output_dir, window,
            ))
        except DatasetNotFound as exc:
            print(f"SKIP cmapss: {exc}")

    if "w3" in supported:
        data_cfg = metadata["config"]["data"]
        try:
            series = load_w3(
                args.raw_dir,
                half_width=int(data_cfg.get("w3_half_width", 200)),
                window=window,
                max_files=200,
            )
            candidates = [s for s in series if s.meta.get("provenance") == "real" and len(s.X) >= window]
            if not candidates:
                candidates = [s for s in series if s.meta.get("provenance") == "simulated" and len(s.X) >= window]
            if not candidates:
                raise DatasetNotFound("3W files were found, but no eligible real or simulated series has a usable window.")
            selected = max(candidates, key=lambda s: len(s.X))
            manifest.append(write_window(
                "w3", selected.unit, f"Petrobras 3W {selected.meta.get('source_file', '')}",
                str(selected.meta.get("provenance", "unknown")), selected.X,
                channel_names("w3"), args.output_dir, window,
            ))
        except DatasetNotFound as exc:
            print(f"SKIP w3: {exc}")

    if not manifest:
        raise RuntimeError(
            f"No supported datasets were exported. Check model metadata normalizers: {sorted(supported)}"
        )
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "model": metadata.get("variant", "full_nadip"),
        "seed": metadata.get("seed", 42),
        "window": window,
        "files": manifest,
        "note": "Benchmark sensor channels only; no labels or generated measurements. The canonical 3W loader causally forward-fills sensor gaps before export; CMAPSS values are read from the source histories.",
    }, indent=2) + "\n", encoding="utf-8")
    for item in manifest:
        print(f"CREATED {item['csv']} | {item['dataset']} | {item['rows']} rows | {len(item['channels'])} channels | {item['provenance']}")
    print(f"MANIFEST {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

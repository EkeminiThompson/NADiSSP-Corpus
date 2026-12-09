"""Validate industrial sensor CSV files and convert them into sliding windows."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def build_windows(
    input_path,
    output_path,
    manifest_path,
    sensor_columns,
    window_size=50,
    stride=10,
    asset_column="asset_id",
    timestamp_column="timestamp",
    data_source="user_supplied_csv",
):
    input_path = Path(input_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)

    if window_size < 2 or stride < 1:
        raise ValueError("window_size must be >= 2 and stride must be >= 1")

    required = [asset_column, timestamp_column] + sensor_columns
    grouped = defaultdict(list)

    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError("Input CSV has no header")

        missing = [c for c in required if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        for line_number, row in enumerate(reader, start=2):
            asset = (row.get(asset_column) or "").strip()
            timestamp = (row.get(timestamp_column) or "").strip()

            if not asset or not timestamp:
                raise ValueError(f"Missing asset or timestamp on line {line_number}")

            values = {}
            for column in sensor_columns:
                try:
                    value = float(row[column])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid numeric value in {column!r} on line {line_number}"
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite value in {column!r} on line {line_number}"
                    )
                values[column] = value

            grouped[asset].append((timestamp, values))

    if not grouped:
        raise ValueError("Input CSV contains no sensor records")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    window_count = 0
    record_count = 0

    with output_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["window_id", "asset_id", "step", "timestamp"] + sensor_columns
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for asset, records in sorted(grouped.items()):
            records.sort(key=lambda item: item[0])

            timestamps = [record[0] for record in records]
            if len(timestamps) != len(set(timestamps)):
                raise ValueError(f"Duplicate timestamps found for asset {asset!r}")

            for start in range(0, len(records) - window_size + 1, stride):
                window_id = f"{asset}_window_{window_count:06d}"

                for step, (timestamp, values) in enumerate(
                    records[start:start + window_size]
                ):
                    writer.writerow({
                        "window_id": window_id,
                        "asset_id": asset,
                        "step": step,
                        "timestamp": timestamp,
                        **values,
                    })
                    record_count += 1

                window_count += 1

    if window_count == 0:
        raise ValueError(
            f"No windows created. Each asset needs at least {window_size} records."
        )

    manifest = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "assets": len(grouped),
        "sensor_columns": sensor_columns,
        "window_size": window_size,
        "stride": stride,
        "windows_created": window_count,
        "window_records_written": record_count,
        "data_source": data_source,
        "field_data_verified": False,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sensors", required=True)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--asset-column", default="asset_id")
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--data-source", choices=["synthetic_demo", "user_supplied_csv", "external_dataset"], default="user_supplied_csv")
    args = parser.parse_args()

    manifest = build_windows(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest,
        sensor_columns=[c.strip() for c in args.sensors.split(",") if c.strip()],
        window_size=args.window_size,
        stride=args.stride,
        asset_column=args.asset_column,
        timestamp_column=args.timestamp_column,
        data_source=args.data_source,
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

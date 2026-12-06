#!/usr/bin/env python3
"""Reproducible acquisition of the NADiSSP-Corpus public datasets.

Downloads CMAPSS, AI4I and ESPset, pins Petrobras 3W to the recorded
acquisition commit, and verifies the resulting files.

Examples:
  python scripts/download_datasets.py --all
  python scripts/download_datasets.py --only cmapss ai4i
  python scripts/download_datasets.py --only espset
  python scripts/download_datasets.py --verify
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

CMAPSS_URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
CMAPSS_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
CMAPSS_FILES = [
    f"{kind}_{subset}.txt"
    for subset in ("FD001", "FD002", "FD003", "FD004")
    for kind in ("train", "test", "RUL")
]

AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
AI4I_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

THREEW_URL = "https://github.com/petrobras/3W.git"
THREEW_COMMIT = "bfa7a6480c16fc14c81e64a5139080a1c6b80980"
THREEW_VERSION = "2.0.0"

ESPSET_ID = "m268jsw339"
ESPSET_VERSION = 3
ESPSET_API = f"https://api.data.mendeley.com/datasets/{ESPSET_ID}"
ESPSET_FILES = {"spectrum.zip": "spectrum.csv", "features.zip": "features.csv"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def request(url: str):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "NADiSSP-Corpus-dataset-acquisition/1.0",
            "Accept": "application/json, */*",
        },
    )
    return urllib.request.urlopen(req, timeout=120)


def download(url: str, destination: Path, attempts: int = 4) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        print(f"Using existing download: {destination} ({destination.stat().st_size:,} bytes)")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            with request(url) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if not partial.exists() or partial.stat().st_size == 0:
                raise RuntimeError("server returned an empty download")
            partial.replace(destination)
            print(f"Downloaded {destination} ({destination.stat().st_size:,} bytes)")
            return
        except Exception as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
            print(f"Download attempt {attempt}/{attempts} failed: {exc}", file=sys.stderr)
            if attempt < attempts:
                time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Could not download {url}: {last_error}") from last_error


def safe_extract_zip(archive: Path, destination: Path, expected_names: set[str] | None = None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        for member in members:
            name = Path(member.filename).name
            if expected_names is not None and name not in expected_names:
                continue
            target = (destination / name).resolve()
            if destination.resolve() not in target.parents:
                raise RuntimeError(f"Unsafe ZIP member path: {member.filename}")
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    if expected_names is not None:
        missing = sorted(n for n in expected_names if not (destination / n).is_file())
        if missing:
            raise RuntimeError(f"Archive extraction incomplete; missing: {missing}")


def acquire_cmapss() -> None:
    dest = RAW / "CMAPSS"
    archive = RAW / "CMAPSSData.zip"
    if all((dest / name).is_file() for name in CMAPSS_FILES):
        verify_cmapss()
        print("CMAPSS already complete.")
        return
    download(CMAPSS_URL, archive)
    actual = md5(archive)
    if actual != CMAPSS_MD5:
        raise RuntimeError(f"CMAPSS archive MD5 mismatch: expected {CMAPSS_MD5}, got {actual}. Archive retained at {archive}")
    safe_extract_zip(archive, dest, set(CMAPSS_FILES))
    verify_cmapss()
    print("CMAPSS acquisition complete: FD001-FD004 train/test/RUL files verified.")


def verify_cmapss() -> None:
    missing = [n for n in CMAPSS_FILES if not (RAW / "CMAPSS" / n).is_file()]
    if missing:
        raise RuntimeError(f"CMAPSS files missing under data/raw/CMAPSS: {missing}")
    for name in CMAPSS_FILES:
        p = RAW / "CMAPSS" / name
        if p.stat().st_size == 0:
            raise RuntimeError(f"CMAPSS file is empty: {p}")
    print(f"PASS CMAPSS: {len(CMAPSS_FILES)}/12 expected files present and non-empty; archive MD5 {CMAPSS_MD5}.")


def acquire_ai4i() -> None:
    dest = RAW / "AI4I"
    csv_path = dest / "ai4i2020.csv"
    if csv_path.is_file():
        verify_ai4i()
        print("AI4I already complete.")
        return
    archive = RAW / "ai4i2020.zip"
    download(AI4I_URL, archive)
    safe_extract_zip(archive, dest, {"ai4i2020.csv"})
    verify_ai4i()


def verify_ai4i() -> None:
    p = RAW / "AI4I" / "ai4i2020.csv"
    if not p.is_file():
        raise RuntimeError(f"AI4I file missing: {p}")
    actual = sha256(p)
    if actual != AI4I_SHA256:
        raise RuntimeError(f"AI4I SHA-256 mismatch: expected {AI4I_SHA256}, got {actual}")
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) != 10001 or len(rows[0]) != 14:
        raise RuntimeError(f"AI4I shape check failed: expected 10000 data rows x 14 columns; got {len(rows)-1} x {len(rows[0])}")
    print(f"PASS AI4I: 10,000 rows x 14 columns; SHA-256 {actual}.")


def acquire_3w() -> None:
    dest = RAW / "3W"
    if dest.exists() and (dest / ".git").exists():
        subprocess.run(["git", "-C", str(dest), "fetch", "origin", THREEW_COMMIT], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", THREEW_COMMIT], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "dataset"], check=True)
    elif dest.exists():
        raise RuntimeError(f"{dest} exists but is not a Git clone. Move it aside after checking its contents; refusing to overwrite it.")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", THREEW_URL, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "fetch", "origin", THREEW_COMMIT], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", THREEW_COMMIT], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "dataset"], check=True)
    verify_3w()


def verify_3w() -> None:
    dest = RAW / "3W"
    if not (dest / ".git").exists():
        raise RuntimeError(f"3W Git repository missing: {dest}")
    commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    if commit != THREEW_COMMIT:
        raise RuntimeError(f"3W commit mismatch: expected {THREEW_COMMIT}, got {commit}")
    ini = dest / "dataset" / "dataset.ini"
    if not ini.is_file() or f"DATASET = {THREEW_VERSION}" not in ini.read_text(errors="replace"):
        raise RuntimeError(f"3W dataset.ini does not confirm dataset version {THREEW_VERSION}")
    files = list((dest / "dataset").rglob("*.parquet"))
    if not files:
        raise RuntimeError("No 3W Parquet instance files found under data/raw/3W/dataset")
    print(f"PASS 3W: dataset version {THREEW_VERSION}; commit {commit}; {len(files)} Parquet files found.")


def esp_metadata() -> dict[str, dict]:
    url = f"{ESPSET_API}/files?version={ESPSET_VERSION}"
    with request(url) as response:
        payload = json.load(response)
    if isinstance(payload, dict):
        payload = payload.get("results", payload.get("files", []))
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected Mendeley file-list response: {type(payload).__name__}")
    found = {}
    for item in payload:
        filename = item.get("filename") or item.get("name")
        if filename in ESPSET_FILES:
            found[filename] = item
    missing = sorted(set(ESPSET_FILES) - set(found))
    if missing:
        raise RuntimeError(f"Mendeley ESPset v{ESPSET_VERSION} did not return expected archives: {missing}")
    return found


def acquire_esp() -> None:
    root = RAW / "ESPset"
    root.mkdir(parents=True, exist_ok=True)
    metadata = esp_metadata()
    for archive_name, csv_name in ESPSET_FILES.items():
        item = metadata[archive_name]
        file_id = item.get("id")
        details = item.get("content_details") or {}
        expected_hash = details.get("sha256_hash")
        if not file_id or not expected_hash:
            raise RuntimeError(f"Mendeley metadata lacks file ID or SHA-256 for {archive_name}")
        archive = root / archive_name
        download_url = f"{ESPSET_API}/files/{file_id}/file_downloaded?version={ESPSET_VERSION}"
        download(download_url, archive)
        actual_hash = sha256(archive)
        if actual_hash.lower() != expected_hash.lower():
            raise RuntimeError(f"{archive_name} SHA-256 mismatch: expected {expected_hash}, got {actual_hash}")
        safe_extract_zip(archive, root, {csv_name})
    verify_esp()
    print(f"ESPset v{ESPSET_VERSION} acquired from Mendeley Data (DOI: 10.17632/{ESPSET_ID}.{ESPSET_VERSION}; CC BY 4.0).")


def verify_esp() -> None:
    root = RAW / "ESPset"
    spectrum = root / "spectrum.csv"
    features = root / "features.csv"
    missing = [p.name for p in (spectrum, features) if not p.is_file()]
    if missing:
        raise RuntimeError(f"ESPset files missing under {root}: {missing}. Run python scripts/download_datasets.py --only espset")
    for path in (spectrum, features):
        if path.stat().st_size == 0:
            raise RuntimeError(f"ESPset file is empty: {path}")
    with spectrum.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=";")
        first = next(reader, None)
        if first is None or len(first) != 12103:
            raise RuntimeError(f"ESPset spectrum.csv expected 12,103 columns; got {len(first) if first else 0}")
        row_count = 1 + sum(1 for _ in reader)
    if row_count != 6032:
        raise RuntimeError(f"ESPset spectrum.csv expected 6,032 rows; got {row_count}")
    with features.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or not {"esp_id", "label"}.issubset({x.strip() for x in header}):
            raise RuntimeError("ESPset features.csv is missing the expected esp_id/label columns")
        feature_rows = sum(1 for _ in reader)
    if feature_rows != 6032:
        raise RuntimeError(f"ESPset features.csv expected 6,032 data rows; got {feature_rows}")
    for path in (spectrum, features):
        print(f"PASS ESPset {path.name}: {path.stat().st_size:,} bytes; SHA-256 {sha256(path)}")
    print("PASS ESPset: 6,032 spectra (12,103 bins) and 6,032 labelled feature rows; frequency-domain dataset.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=("cmapss", "ai4i", "3w", "espset"),
                        help="Acquire/verify only selected datasets.")
    parser.add_argument("--verify", action="store_true", help="Verify local datasets only; do not download.")
    parser.add_argument("--all", action="store_true", help="Acquire all four datasets.")
    args = parser.parse_args()
    selected = set(args.only or ("cmapss", "ai4i", "3w", "espset"))
    RAW.mkdir(parents=True, exist_ok=True)
    failures = []
    tasks = {
        "cmapss": (verify_cmapss if args.verify else acquire_cmapss),
        "ai4i": (verify_ai4i if args.verify else acquire_ai4i),
        "3w": (verify_3w if args.verify else acquire_3w),
        "espset": (verify_esp if args.verify else acquire_esp),
    }
    for name in ("cmapss", "ai4i", "3w", "espset"):
        if name not in selected:
            continue
        print(f"\n=== {name.upper()} ===", flush=True)
        try:
            tasks[name]()
        except Exception as exc:
            failures.append((name, str(exc)))
            print(f"FAIL {name.upper()}: {exc}", file=sys.stderr)
    print("\n=== DATASET ACQUISITION SUMMARY ===")
    print(f"Raw data root: {RAW}")
    print(f"Selected: {', '.join(sorted(selected))}")
    if failures:
        for name, error in failures:
            print(f"FAIL {name}: {error}")
        print(f"{len(failures)} dataset task(s) failed.")
        return 1
    print("All selected dataset tasks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

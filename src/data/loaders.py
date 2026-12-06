"""Loaders for the temporal source datasets (CMAPSS and 3W) plus modality guards.

Each temporal loader returns a list of Series (one per engine or contiguous well segment).
Nothing is invented:

* CMAPSS provides run-to-failure RUL histories and official test RUL values.
* 3W provides event-classification series. No RUL. Provenance (real WELL-* / SIMULATED_*) is
  retained, unlabelled intervals are excluded, and hand-drawn instances are skipped.
* AI4I 2020 is a static product-instance table and is rejected by this temporal loader; it has
  its own tabular classification experiment in src/ai4i_experiment.py.
* Published ESPset spectra are frequency-domain inputs and are handled by the separate spectral
  experiment or explicit frequency-band adapter, never as a time-series trajectory.

A missing or incompatible dataset raises DatasetNotFound; the corpus builder records it instead
of fabricating data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .schema import CHANNELS, channel_names


class DatasetNotFound(FileNotFoundError):
    pass


@dataclass
class Series:
    dataset: str
    unit: str
    X: np.ndarray                      # (T, C_d) raw values, schema channel order
    rul_raw: np.ndarray                # (T,) uncapped RUL / TTF proxy; NaN where unknown
    has_rul: bool
    fail: np.ndarray                   # (T,) {0,1}: critical failure / steady event
    health: np.ndarray                 # (T,) {0 normal, 1 early degradation, 2 critical}
    event_class: np.ndarray            # (T,) int stratification code (event type / failure type / fault class)
    meta: Dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------------------- CMAPSS
CMAPSS_SUBSETS = {
    "FD001": {"op_conditions": 1, "fault_modes": 1},
    "FD002": {"op_conditions": 6, "fault_modes": 1},
    "FD003": {"op_conditions": 1, "fault_modes": 2},
    "FD004": {"op_conditions": 6, "fault_modes": 2},
}


def _health_from_rul(rul: np.ndarray, critical: float, early: float) -> np.ndarray:
    h = np.zeros(len(rul), dtype=np.int8)
    h[rul <= early] = 1
    h[rul <= critical] = 2
    return h


def load_cmapss(raw_dir: Path, subsets: List[str], critical_rul: float, early_rul: float) -> List[Series]:
    d = Path(raw_dir) / "CMAPSS"
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    sensor_cols = channel_names("cmapss")
    out: List[Series] = []
    found = False
    for fd in subsets:
        train_p, test_p, rul_p = d / f"train_{fd}.txt", d / f"test_{fd}.txt", d / f"RUL_{fd}.txt"
        if not train_p.exists():
            continue
        found = True
        info = CMAPSS_SUBSETS[fd]
        train = pd.read_csv(train_p, sep=r"\s+", header=None, names=cols)
        frames = [("train", train, None)]
        if test_p.exists() and rul_p.exists():
            test = pd.read_csv(test_p, sep=r"\s+", header=None, names=cols)
            rul_final = pd.read_csv(rul_p, sep=r"\s+", header=None, names=["RUL"])["RUL"].to_numpy()
            frames.append(("test", test, rul_final))
        for part, df, rul_final in frames:
            for i, (unit, g) in enumerate(df.groupby("unit", sort=True)):
                g = g.sort_values("cycle")
                last = g["cycle"].max()
                if rul_final is None:
                    rul = (last - g["cycle"]).to_numpy(dtype=np.float32)
                else:
                    rul = (rul_final[i] + last - g["cycle"]).to_numpy(dtype=np.float32)
                out.append(Series(
                    dataset="cmapss", unit=f"{fd}-{part}-{int(unit)}",
                    X=g[sensor_cols].to_numpy(dtype=np.float32), rul_raw=rul, has_rul=True,
                    fail=(rul <= critical_rul).astype(np.int8),
                    health=_health_from_rul(rul, critical_rul, early_rul),
                    event_class=_health_from_rul(rul, critical_rul, early_rul).astype(np.int16),
                    meta={"subset": fd, "part": part, **info},
                ))
    if not found:
        raise DatasetNotFound(f"No train_FD00x.txt under {d}. Place the NASA CMAPSS .txt files there.")
    return out


# ------------------------------------------------------------------------------------------ AI4I
AI4I_RENAME = {
    "Air temperature [K]": "air_temp", "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque", "Tool wear [min]": "tool_wear",
}
AI4I_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_ai4i(raw_dir: Path, block: int = 500) -> List[Series]:
    """Reject AI4I from the temporal corpus; use src.ai4i_experiment for static rows."""
    p = Path(raw_dir) / "AI4I" / "ai4i2020.csv"
    if not p.exists():
        raise DatasetNotFound(f"AI4I file not found: {p}")
    raise DatasetNotFound(
        "AI4I 2020 contains independent static product-instance rows, not time-series histories. "
        "It is intentionally excluded from NADiP temporal windows; run scripts/ai4i_experiment.py "
        "for the separate tabular classification benchmark."
    )

# --------------------------------------------------------------------------------------------- 3W
W3_SENSORS = channel_names("w3")
# 3W Dataset 2.0.0 (dataset.ini): classes 0 = normal, 1..9 = undesirable event types (steady), 101..109 = their transients.
STEADY = set(range(1, 10))
TRANSIENT = set(range(101, 110))


def _w3_provenance(path: Path) -> str:
    n = path.name.lower()
    if "drawn" in n:
        return "drawn"
    if n.startswith("simulated") or n.startswith("sim"):
        return "simulated"
    if n.startswith("well"):
        return "real"
    return "unknown"


def _safe_float32_column(values) -> np.ndarray:
    """Convert numeric sensor values without overflowing float32 during pandas casting."""
    numeric = pd.to_numeric(values, errors="coerce")
    arr = numeric.to_numpy(dtype=np.float64, na_value=np.nan).copy()
    invalid = (~np.isfinite(arr)) | (np.abs(arr) > np.finfo(np.float32).max)
    arr[invalid] = np.nan
    return arr.astype(np.float32)


def _ffill_sensor_gaps(X: np.ndarray):
    """Forward-fill non-finite sensor samples; all-missing channels become zero.

    Leading gaps are zero-initialized (not back-filled from future samples).
    The original missing fraction is returned for audit metadata before imputation.
    """
    X = np.asarray(X, dtype=np.float32).copy()
    missing = ~np.isfinite(X)
    fractions = missing.mean(axis=0) if len(X) else np.zeros(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        valid = np.flatnonzero(~missing[:, j])
        if len(valid) == 0:
            X[:, j] = 0.0
            continue
        positions = np.searchsorted(valid, np.arange(len(X)), side="right") - 1
        leading = positions < 0
        positions = np.maximum(positions, 0)
        X[:, j] = X[valid[positions], j]
        X[leading, j] = 0.0
    return X, fractions


def _w3_group_id(path: Path) -> str:
    """Return a stable physical-well or simulation identity for grouped splitting."""
    stem = path.stem.upper()

    real = re.match(r"^(WELL-[0-9]+)(?:_|$)", stem)
    if real:
        return f"real:{real.group(1)}"

    simulated = re.match(r"^(SIMULATED[-_][0-9]+)(?:_|$)", stem)
    if simulated:
        return f"simulated:{simulated.group(1).replace('-', '_')}"

    raise ValueError(f"Unrecognised 3W filename for grouping: {path.name}")


def never_observed_mask(X: np.ndarray) -> np.ndarray:
    """True where a channel has no valid sample at or before this row (absent, or a leading gap)."""
    valid = np.isfinite(np.asarray(X, dtype=np.float32))
    return ~np.maximum.accumulate(valid, axis=0)


def load_w3(raw_dir: Path, half_width: int, window: int, max_files: Optional[int] = None,
            keep_mask: bool = False) -> List[Series]:
    root = Path(raw_dir) / "3W"
    files = sorted(list(root.rglob("*.parquet")) + list(root.rglob("*.csv")))
    if not files:
        raise DatasetNotFound(f"No 3W instances under {root}. Clone https://github.com/petrobras/3W into data/raw/3W.")
    out: List[Series] = []
    skipped = {"drawn": 0, "unknown": 0, "unreadable": 0}
    usable_files = 0
    for f in files:
        prov = _w3_provenance(f)
        if prov in ("drawn", "unknown"):
            skipped[prov] += 1
            continue
        try:
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        except Exception:
            skipped["unreadable"] += 1
            continue
        if "class" not in df.columns:
            skipped["unreadable"] += 1
            continue

        cls_raw = pd.to_numeric(df["class"], errors="coerce")
        cls_values = cls_raw.to_numpy(dtype=np.float64, na_value=np.nan)
        valid_class = np.isfinite(cls_values) & (cls_values == np.floor(cls_values))
        labelled_positions = np.flatnonzero(valid_class)
        if len(labelled_positions) < window:
            skipped["unreadable"] += 1
            continue

        # Interior <NA> labels are unknown, not normal. Split into contiguous
        # labelled runs so no window crosses an unlabelled interval.
        boundaries = np.flatnonzero(np.diff(labelled_positions) > 1) + 1
        segments = np.split(labelled_positions, boundaries)
        group_id = _w3_group_id(f)
        appended = 0

        for segment_idx, positions in enumerate(segments):
            if len(positions) < window:
                continue
            segment_df = df.iloc[positions]
            cls = cls_values[positions].astype(np.int16)
            X = np.stack([
                _safe_float32_column(segment_df[c])
                if c in segment_df.columns else np.full(len(segment_df), np.nan, dtype=np.float32)
                for c in W3_SENSORS
            ], axis=1)
            mask = never_observed_mask(X) if keep_mask else None
            X, missing_fraction = _ffill_sensor_gaps(X)

            event_idx = np.flatnonzero(cls != 0)
            centre = int(event_idx[0]) if len(event_idx) else len(segment_df) // 2
            lo, hi = max(0, centre - half_width), min(len(segment_df), centre + half_width + 1)
            if hi - lo < window:
                continue
            cls, X = cls[lo:hi], X[lo:hi]
            extra_meta = {"missing_mask": mask[lo:hi]} if keep_mask else {}
            fail = np.isin(cls, list(STEADY)).astype(np.int8)
            health = np.where(fail == 1, 2, np.where(np.isin(cls, list(TRANSIENT)), 1, 0)).astype(np.int8)
            ev = np.where(cls >= 100, cls - 100, cls).astype(np.int16)
            out.append(Series(
                dataset="w3", unit=group_id, X=X,
                rul_raw=np.full(len(cls), np.nan, dtype=np.float32), has_rul=False,
                fail=fail, health=health, event_class=ev,
                meta={
                    **extra_meta,
                    "provenance": prov, "source_file": f.name, "segment_index": int(segment_idx),
                    "missing_fraction_by_channel": dict(zip(W3_SENSORS, missing_fraction.tolist())),
                    "all_missing_channels": [
                        W3_SENSORS[j] for j, value in enumerate(missing_fraction) if value >= 1.0
                    ],
                },
            ))
            appended += 1

        if appended == 0:
            skipped["unreadable"] += 1
        else:
            usable_files += 1
        if max_files and usable_files >= max_files:
            break

    if not out:
        raise DatasetNotFound(f"3W files found under {root} but none usable (skipped: {skipped}).")
    return out

# ---------------------------------------------------------------------------------------- ESPset
# Accepted column spellings (case-insensitive). The document's inventory is vibration x/y/z, motor
# current, discharge/intake pressure, motor temperature and VSD frequency (Table 3.6b).
ESP_ALIASES: Dict[str, List[str]] = {
    "vib_x": ["vib_x", "vibration_x", "vx", "accel_x", "ax"],
    "vib_y": ["vib_y", "vibration_y", "vy", "accel_y", "ay"],
    "vib_z": ["vib_z", "vibration_z", "vz", "accel_z", "az"],
    "motor_current": ["motor_current", "current", "i_motor", "amps"],
    "p_discharge": ["p_discharge", "discharge_pressure", "pdis", "p_dis"],
    "p_intake": ["p_intake", "intake_pressure", "pin", "p_in"],
    "t_motor": ["t_motor", "motor_temp", "motor_temperature", "temperature", "temp"],
    "frequency": ["frequency", "freq", "vsd_frequency", "hz"],
}
ESP_UNIT_COLS = ["unit", "esp", "esp_id", "well", "pump", "pump_id", "unit_id"]
ESP_LABEL_COLS = ["fault", "fault_class", "class", "label", "state", "failure"]
ESP_NORMAL = {"0", "normal", "healthy", "none", "nan", ""}


def _first_col(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def load_espset(raw_dir: Path, cfg: Optional[Dict] = None) -> List[Series]:
    root = Path(raw_dir) / "ESPset"
    files = sorted(root.rglob("*.csv"))
    if any(f.name in ("spectrum.csv", "features.csv") for f in files):
        # published ESPset = frequency-domain spectra with no time axis
        espcfg = (cfg or {}).get("espset", {})
        if espcfg.get("mode", "off") == "bands":
            from .espset_spectral import load_espset_bands
            return load_espset_bands(raw_dir, espcfg, (cfg or {}).get("data", {}).get("window", 50))
        raise DatasetNotFound(
            "ESPset as published (spectrum.csv / features.csv, NINFA-UFES) is frequency-domain data with no time axis, "
            "so it is not part of the time-series corpus. Use scripts/espset_experiment.py for the separate spectral "
            "experiment, or set espset.mode=bands to feed it to the unified model as a frequency sweep (see README).")
    if not files:
        raise DatasetNotFound(f"No ESPset CSV under {root}. Only time-series ESPset-like CSVs are accepted (see README).")
    names = channel_names("espset")
    out: List[Series] = []
    for f in files:
        df = pd.read_csv(f)
        cols = {n: _first_col(df, ESP_ALIASES[n]) for n in names}
        present = [n for n, c in cols.items() if c is not None]
        if len(present) < 3:
            continue
        unit_col = _first_col(df, ESP_UNIT_COLS)
        label_col = _first_col(df, ESP_LABEL_COLS)
        fault_map: Dict[str, int] = {"normal": 0}
        if label_col is not None:
            all_lab = df[label_col].astype(str).str.strip().str.lower()
            for i, u in enumerate(sorted(set(all_lab[~all_lab.isin(ESP_NORMAL)]))):
                fault_map[u] = i + 1
        groups =df.groupby(unit_col, sort=True) if unit_col else [(f.stem, df)]
        for unit, g in groups:
            g = g.reset_index(drop=True)
            X = np.stack([pd.to_numeric(g[cols[n]], errors="coerce").to_numpy(dtype=np.float32)
                          if cols[n] is not None else np.full(len(g), np.nan, dtype=np.float32) for n in names], axis=1)
            if label_col is not None:
                lab = g[label_col].astype(str).str.strip().str.lower()
                is_fault = (~lab.isin(ESP_NORMAL)).to_numpy()
                lab = lab.where(is_fault, "normal")
                codes = lab.map(fault_map).fillna(0).to_numpy()      # 0 = normal, 1..k = fault class (per file)
            else:
                is_fault = np.zeros(len(g), dtype=bool)
                codes = np.zeros(len(g), dtype=int)
            # ESPset labels identify fault states; they do not establish a
            # run-to-failure trajectory or a validated remaining-useful-life target.
            rul = np.full(len(g), np.nan, dtype=np.float32)
            has_rul, rul_src = False, "none"
            health = np.where(is_fault, 2, 0).astype(np.int8)
            out.append(Series(
                dataset="espset", unit=f"{f.stem}:{unit}", X=X, rul_raw=rul.astype(np.float32), has_rul=has_rul,
                fail=is_fault.astype(np.int8), health=health, event_class=codes.astype(np.int16),
                meta={"rul_source": rul_src, "channels_present": present},
            ))
    if not out:
        raise DatasetNotFound(f"ESPset CSVs under {root} did not contain recognisable sensor columns.")
    return out


def _w3_needs_mask(d: Dict) -> bool:
    return d.get("w3_missing_policy", "zero_raw") != "zero_raw" or d.get("w3_representation", "global") != "global"


def load_all(raw_dir: Path, cfg: Dict):
    """Returns (found, missing): dict dataset -> [Series], dict dataset -> reason."""
    """Load every requested dataset; datasets that are absent are skipped and reported by the caller."""
    d = cfg["data"]
    loaders = {
        "cmapss": lambda: load_cmapss(raw_dir, d["cmapss_subsets"], d["critical_rul"], d["early_degradation_rul"]),
        "ai4i": lambda: load_ai4i(raw_dir),
        "w3": lambda: load_w3(raw_dir, d["w3_half_width"], d["window"], keep_mask=_w3_needs_mask(d)),
        "espset": lambda: load_espset(raw_dir, cfg),
    }
    found: Dict[str, List[Series]] = {}
    missing: Dict[str, str] = {}
    for name in d["datasets"]:
        try:
            found[name] = loaders[name]()
        except DatasetNotFound as e:
            missing[name] = str(e)
    return found, missing

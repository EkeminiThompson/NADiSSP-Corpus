"""Provenance helpers: portable configuration identity, git state, checksums, atomic JSON."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional

from ..protocol import PROTOCOL_VERSION

# Machine-specific keys. They never affect numerics, so they must not change a run's identity,
# otherwise a run started on one machine cannot be resumed or compared on another.
NON_SCIENTIFIC_KEYS = ("paths", "_root", "n_seeds", "seed")


def portable_config(cfg: Dict) -> Dict:
    """Configuration without filesystem paths. `seed` is kept: it seeds corpus-independent diagnostics."""
    return {k: v for k, v in cfg.items() if k not in ("paths", "_root", "n_seeds")}


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def experiment_fingerprint(cfg: Dict, corpus_fingerprint: str) -> str:
    return sha256_json({"protocol_version": PROTOCOL_VERSION, "config": portable_config(cfg),
                        "corpus_fingerprint": corpus_fingerprint})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(root: Path) -> Dict:
    """Commit and whether tracked source/config files differ from it."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain", "--", "src", "scripts", "configs"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": os.environ.get("NADIP_GIT_COMMIT"), "dirty": None}
    return {"commit": commit, "dirty": dirty}


def environment() -> Dict:
    import numpy, scipy, sklearn, torch, xgboost  # noqa: E401
    return {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "torch": str(torch.__version__), "xgboost": xgboost.__version__,
    }


def write_json(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_checksums(root: Path, exclude: Iterable[str] = ("SHA256SUMS",)) -> Path:
    skip = set(exclude)
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}"
             for p in sorted(root.rglob("*"))
             if p.is_file() and p.name not in skip and p.suffix not in (".tmp", ".lock", ".log")]
    out = root / "SHA256SUMS"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_checksums(root: Path) -> list:
    """Return a list of problems; empty means every listed file is present and unchanged."""
    problems = []
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if not path.exists():
            problems.append(f"missing: {name}")
        elif sha256_file(path) != digest:
            problems.append(f"changed: {name}")
    return problems

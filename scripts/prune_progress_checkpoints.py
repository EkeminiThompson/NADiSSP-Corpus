#!/usr/bin/env python3
"""Free Drive space by deleting resume-only `*.progress.pt` files of COMPLETED runs.

A progress file only lets an interrupted stage resume. It is deleted only when ALL hold:
  * runs/<variant>/seed<k>.json in --experiment-dir has status "ok" for that run;
  * the stage's final file (`<stage>.pt`) exists and matches its `.sha256` sidecar;
Final stage files, sidecars and run_metadata.json are never touched. Dry run unless --apply.

  python scripts/prune_progress_checkpoints.py --experiment-dir EXP --checkpoint-dir CKPT [--apply]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(experiment_dir: Path, checkpoint_dir: Path):
    """Return (deletable, kept) lists of (path, reason)."""
    deletable, kept = [], []
    for prog in sorted(checkpoint_dir.glob("*/seed*/*/*.progress.pt")):
        variant, seed = prog.parts[-4], prog.parts[-3]
        rec_path = experiment_dir / "runs" / variant / f"{seed}.json"
        final = prog.with_name(prog.name.replace(".progress.pt", ".pt"))
        side = final.with_name(final.name + ".sha256")
        try:
            status = json.loads(rec_path.read_text()).get("status")
        except (OSError, ValueError):
            status = None
        if status != "ok":
            kept.append((prog, f"run record status is {status!r}"))
        elif not final.exists() or not side.exists():
            kept.append((prog, "final stage file or sidecar missing"))
        elif sha256(final) != side.read_text().split()[0]:
            kept.append((prog, "final stage file does not match its sha256 sidecar"))
        else:
            deletable.append((prog, "completed run, final stage verified"))
    return deletable, kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    deletable, kept = plan(Path(a.experiment_dir), Path(a.checkpoint_dir))
    size = sum(p.stat().st_size for p, _ in deletable)
    for p, why in kept:
        print(f"keep   {p}  ({why})")
    for p, _ in deletable:
        print(f"{'delete' if a.apply else 'would delete'} {p}")
        if a.apply:
            p.unlink()
            sc = p.with_name(p.name + ".sha256")
            if sc.exists():
                sc.unlink()
    print(f"{len(deletable)} file(s), {size / 1e9:.2f} GB {'freed' if a.apply else 'reclaimable'}; {len(kept)} kept")


if __name__ == "__main__":
    main()

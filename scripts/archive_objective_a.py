#!/usr/bin/env python3
"""Create and commit the validated Objective A evidence package.

Run from the repository root on feat/objective-a-domain-shift-analysis:
    python scripts/archive_objective_a.py
"""
from __future__ import annotations
import hashlib, json, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "feat/objective-a-domain-shift-analysis"
ARCHIVE_REL = Path("results/objective_a_archive_20261207")
EXPECTED_SCRIPT_SHA256 = "79b6f29caf3c2c835010f2457d16726034b01f7ee9b2855286cdaf9163fe4f41"
FINGERPRINTS = {
    "v7": "d32870e90d7197237c028f373ad06aa2bcff8500aeabbd65d48970a47f6b474f",
    "v7c": "1385a0607203dfb53115e94f79b71b43339b09c009c2ff9441869ab6fccd2bdb",
}
OUTPUTS = ("feature_shift.csv", "multivariate_domain_shift.json", "raw_missingness.csv", "domain_shift_report.md")
RUNS = {
    "original/v7": Path("results/objective_a_domain_shift_v7"),
    "original/v7c": Path("results/objective_a_domain_shift_v7c"),
    "replay/v7": Path("results/objective_a_validation_replay_v7_20261207_082935"),
    "replay/v7c": Path("results/objective_a_validation_replay_v7c_20261207_082935"),
}
REPORT = Path("results/objective_a_validation_report_20261207_082935.txt")

def cmd(args, capture=True):
    r = subprocess.run(args, cwd=ROOT, check=True, text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None)
    return (r.stdout or "").strip()

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def need(rel):
    p = ROOT / rel
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty evidence file: {rel}")
    return p

def main():
    if not (ROOT / ".git").exists():
        raise RuntimeError(f"Not a Git repository: {ROOT}")
    branch = cmd(["git", "branch", "--show-current"])
    if branch != BRANCH:
        raise RuntimeError(f"Current branch is {branch!r}; expected {BRANCH!r}.")
    script = need(Path("scripts/analyse_domain_shift.py"))
    script_hash = digest(script)
    if script_hash != EXPECTED_SCRIPT_SHA256:
        raise RuntimeError(f"Analysis script hash mismatch: {script_hash}")
    need(REPORT)
    for folder in RUNS.values():
        for name in OUTPUTS:
            need(folder / name)
    for corpus in ("v7", "v7c"):
        meta = need(Path(f"data/processed_{corpus}/corpus_meta.json"))
        if not isinstance(json.loads(meta.read_text(encoding="utf-8")), dict):
            raise RuntimeError(f"Unexpected metadata format: {meta}")

    archive = ROOT / ARCHIVE_REL
    if archive.exists():
        raise FileExistsError(f"Archive already exists; refusing to overwrite: {archive}")
    dirty = cmd(["git", "status", "--porcelain", "--untracked-files=no"])
    if dirty:
        raise RuntimeError("Tracked working-tree changes exist. Commit/stash first:\n" + dirty)

    # Bring in the documentation commits pushed to the remote branch.
    cmd(["git", "fetch", "origin", BRANCH])
    cmd(["git", "merge", "--no-edit", f"origin/{BRANCH}"])

    archive.mkdir(parents=True)
    for label, source in RUNS.items():
        dest = archive / label
        dest.mkdir(parents=True)
        for name in OUTPUTS:
            shutil.copy2(ROOT / source / name, dest / name)
    shutil.copy2(ROOT / REPORT, archive / "validation_report.txt")
    shutil.copy2(script, archive / "analysis_script.py")
    for corpus in ("v7", "v7c"):
        shutil.copy2(ROOT / f"data/processed_{corpus}/corpus_meta.json",
                     archive / f"corpus_meta_{corpus}.json")

    metrics = {
        "v7_cmapss": {"mmd2": 0.2494066276063081, "pvalue": 0.0005, "auc_mean": 1.0, "auc_sd": 0.0},
        "v7_w3": {"mmd2": 0.011930375270203904, "pvalue": 0.0005, "auc_mean": 0.9965373961218837, "auc_sd": 0.0047476832412749},
        "v7c_cmapss": {"mmd2": 0.2494066276063081, "pvalue": 0.0005, "auc_mean": 1.0, "auc_sd": 0.0},
        "v7c_w3": {"mmd2": 0.7633234891711993, "pvalue": 0.0005, "auc_mean": 0.9942520775623269, "auc_sd": 0.01209336401805022},
    }
    manifest = {
        "archive_created_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "EkeminiThompson/NADiSSP-Corpus",
        "branch": BRANCH,
        "source_commit_before_archive": cmd(["git", "rev-parse", "HEAD"]),
        "validation_checkout_commit": "f822a16fa1fb377ca757a72079132b85eeb2350e",
        "analysis_script_sha256": script_hash,
        "corpus_fingerprints": FINGERPRINTS,
        "analysis_parameters": {"datasets": ["cmapss", "w3"], "permutations": 1999,
            "mmd_max_groups": 0, "seed": 42, "matched_groups": {"cmapss": 873, "w3": 151},
            "classifier_group_splits": 5},
        "validated_metrics": metrics,
        "validation": {"status": "passed", "json_metrics_reproduced_exactly": True,
            "feature_shift_csv_reproduced": True, "raw_missingness_csv_reproduced": True,
            "cmapss_v7_v7c_consistency": True,
            "raw_3w_mmd2_cross_representation_comparison": "not performed; feature representations differ",
            "pvalue_note": "0.0005 is the plus-one resolution floor for 1,999 permutations, not p=0."},
        "corpus_arrays": "Full corpus.npz arrays intentionally excluded; corpus metadata and fingerprints are included."
    }
    (archive / "PROVENANCE.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (archive / "README.md").write_text(
        "# Objective A validated evidence archive\n\n"
        "Contains original v7/v7c outputs, deterministic replay outputs, validation report, "
        "analysis script and corpus metadata. Full processed corpus arrays are not included. "
        "See PROVENANCE.json and SHA256SUMS.txt for configuration, fingerprints and integrity checks.\n\n"
        "The raw 3W MMD-squared values are not directly comparable across v7/v7c because the "
        "feature representations differ. p=0.0005 is the plus-one permutation-resolution floor "
        "for 1,999 permutations.\n", encoding="utf-8")

    files = sorted(p for p in archive.rglob("*") if p.is_file())
    largest = max((p.stat().st_size for p in files), default=0)
    if largest >= 90 * 1024 * 1024:
        raise RuntimeError(f"An individual file exceeds the 90 MiB safety threshold: {largest}")
    lines = [f"{digest(p)}  {p.relative_to(archive).as_posix()}" for p in files]
    (archive / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in (archive / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if digest(archive / relative) != expected:
            raise RuntimeError(f"Checksum verification failed: {relative}")

    cmd(["git", "add", "-f", str(ARCHIVE_REL)])
    cmd(["git", "commit", "-m", "archive: preserve validated Objective A evidence"], capture=False)
    local_head = cmd(["git", "rev-parse", "HEAD"])
    cmd(["git", "push", "origin", f"HEAD:refs/heads/{BRANCH}"], capture=False)
    remote = cmd(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"])
    remote_head = remote.split()[0] if remote else ""
    if remote_head != local_head:
        raise RuntimeError(f"Remote verification mismatch: local={local_head}, remote={remote_head}")
    print("\nOBJECTIVE A ARCHIVE COMMITTED AND VERIFIED")
    print(f"Branch: {BRANCH}\nCommit: {local_head}\nArchive: {ARCHIVE_REL}/")
    print(f"Archived files: {len(files) + 1}\nRemote head: {remote_head}")
    print("Objective A validation: PASSED | Archival: COMMITTED AND PUSHED")
    print("The separate 140-run model matrices and Nigerian field validation remain outstanding.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ARCHIVE NOT COMPLETED: {exc}", file=sys.stderr)
        sys.exit(1)

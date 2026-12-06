# Checkpoint reproducibility report

Scope: the 140 runs of `experiments/20261205_reduced_cpu_ablation_v1` (legacy corpus `b1ee341a…`, reduced model).
The v7 and v7c runs are not covered here: their checkpoints exist only in the session workspace and are validated
when those runs finish.

## Archive integrity

| Check | Result |
|---|---|
| Five parts rejoined | `cat nadip-ckpt.tar.gz.part* \| sha256sum` = `8d46cad93034ea4d846ff2193e924170d6fb471d01df5a47d41cac3e0eed4b80` (full digest, matches the committed value) |
| Archive extracts | 900 files (final checkpoints and `stage5_xgb.joblib`; mid-stage `*.progress.pt*` files excluded) |
| Size | 119.8 MiB (compressed) |

## Reload and reproduction

Command: `python scripts/validate_checkpoints.py --config configs/reduced_cpu_ablation.yaml --processed-dir <corpus b1ee341a> --experiment-dir experiments/20261205_reduced_cpu_ablation_v1 --checkpoint-dir <extracted archive> --output-dir experiments/20261206_checkpoint_reproducibility_v1`

For each run: every checkpoint file is hashed against the SHA-256 in the run record; the whole variant is reloaded
from the extracted archive through the normal training entry point; test metrics (AUPRC, F1, RUL RMSE) and the frozen
validation threshold are recomputed and compared with the record at tolerance 1e-4; any file created or changed
during the reload is an error (it would mean a stage retrained).

| Outcome | Runs |
|---|---|
| reproduced | **140 / 140** |
| hash mismatch, reload failure, metric discrepancy, retrained | 0 |
| largest absolute difference (any metric, any run) | 0.0 |

Result file: `experiments/20261206_checkpoint_reproducibility_v1/checkpoint_reproducibility.json` (checksummed).
Variants whose record is `not_applicable` (none in this experiment) would be listed separately.

## Limits

* Reproduction was on the same software stack and CPU (Python 3.13, torch 2.15). Other platforms may differ in the
  last digits; the 1e-4 tolerance is for that case.
* This shows the archived weights regenerate the recorded metrics. It does not re-test training from scratch.
  Interrupted-versus-uninterrupted training equality is covered by `tests/test_experiment_runner.py`.
* The `.joblib` files are Python pickles: load only archives you trust.

## Storage status

**Not durably stored.** The archive was handed to the repository owner as five attached parts in the session and its hash
is committed in `experiments/README.md`. Creating a GitHub release from this environment was refused, and I did not work
around that. To finish: attach the rejoined archive to a release (or other storage you control) and record the URL here.

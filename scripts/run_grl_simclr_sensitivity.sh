#!/bin/bash
# GRL/SimCLR sensitivity on the corrected v7 corpus. Each setting changes ONE thing relative to the reduced profile.
# Variants: source_pretrained_transformer (reference), grl_only, simclr_only. Seeds 42-46. Resumable; safe to rerun.
# Usage: scripts/run_grl_simclr_sensitivity.sh <processed-dir v7> <output-root> <checkpoint-root>
set -u
PROC=$1; OUT=$2; CK=$3
cd "$(dirname "$0")/.."
run() {  # name, then --set overrides
  name=$1; shift
  A="--config configs/corpus_v7_missing_aware.yaml --processed-dir $PROC --output-dir $OUT/$name --checkpoint-dir $CK/$name --seeds 42 43 44 45 46 --variants source_pretrained_transformer grl_only simclr_only"
  for s in "$@"; do A="$A --set $s"; done
  until OMP_NUM_THREADS=1 python scripts/run_experiment.py $A >> "$OUT/$name.log" 2>&1 || [ -f "$OUT/$name/aggregate.json" ]; do sleep 20; done
}
mkdir -p "$OUT"
run lambda_0.1 training.stage3_joint.lambda_d_max=0.1
run lambda_3.0 training.stage3_joint.lambda_d_max=3.0
run longer_5_5_10_2 training.stage1_industrial_pretrain.epochs=5 training.stage2_simclr.epochs=5 training.stage3_joint.epochs=10 training.stage3_joint.early_stop_patience=10

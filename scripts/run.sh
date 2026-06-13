#!/usr/bin/env bash
set -euo pipefail

cd /home/user

scripts/download.sh
mkdir -p checkpoints/navia_outputs

MAX_SAMPLES="${MAX_SAMPLES:-256}"
SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}"
BATCH_SIZE="${BATCH_SIZE:-32}"
CORRUPTIONS="${CORRUPTIONS:-noise blur}"

# Resume-friendly smoke run: verifies baselines, NAVIA, and reusable evaluator.
for CORR in $CORRUPTIONS; do
  CORRUPTION="$CORR" MAX_SAMPLES="$MAX_SAMPLES" SOURCE_SAMPLES="$SOURCE_SAMPLES" BATCH_SIZE="$BATCH_SIZE" scripts/baseline.sh
  CORRUPTION="$CORR" MAX_SAMPLES="$MAX_SAMPLES" SOURCE_SAMPLES="$SOURCE_SAMPLES" BATCH_SIZE="$BATCH_SIZE" scripts/method.sh
done
scripts/evaluate.sh
python validate.py --compare

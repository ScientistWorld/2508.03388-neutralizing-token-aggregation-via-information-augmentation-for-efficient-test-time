#!/usr/bin/env bash
set -euo pipefail

cd /home/user

scripts/download.sh
mkdir -p checkpoints/navia_outputs

# Resume-friendly smoke run: verifies baselines, NAVIA, and reusable evaluator.
MAX_SAMPLES="${MAX_SAMPLES:-256}" SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}" BATCH_SIZE="${BATCH_SIZE:-32}" scripts/baseline.sh
MAX_SAMPLES="${MAX_SAMPLES:-256}" SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}" BATCH_SIZE="${BATCH_SIZE:-32}" scripts/method.sh
scripts/evaluate.sh
python validate.py --compare

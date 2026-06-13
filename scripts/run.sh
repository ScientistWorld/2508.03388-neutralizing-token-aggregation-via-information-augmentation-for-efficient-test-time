#!/usr/bin/env bash
set -euo pipefail

cd /home/user

scripts/download.sh
rm -rf checkpoints/navia_outputs
mkdir -p checkpoints/navia_outputs

# Smoke-size ETTA run: verifies baselines, NAVIA, and reusable evaluator.
MAX_SAMPLES=256 SOURCE_SAMPLES=128 BATCH_SIZE=32 scripts/baseline.sh
MAX_SAMPLES=256 SOURCE_SAMPLES=128 BATCH_SIZE=32 scripts/method.sh
scripts/evaluate.sh
python validate.py --compare

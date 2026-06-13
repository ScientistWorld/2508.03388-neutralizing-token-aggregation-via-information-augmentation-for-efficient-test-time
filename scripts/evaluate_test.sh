#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python eval/test/evaluate_predictions.py \
  --results-dir "${RESULTS_DIR:-checkpoints/navia_outputs}" \
  --output "${SCORES_PATH:-scoring/scores_test.json}"

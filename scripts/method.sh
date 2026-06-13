#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m method.navia \
  --method navia \
  --r "${R:-4}" \
  --corruption "${CORRUPTION:-noise}" \
  --max-samples "${MAX_SAMPLES:-512}" \
  --source-samples "${SOURCE_SAMPLES:-128}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --output-dir "${OUTPUT_DIR:-checkpoints/navia_outputs}"

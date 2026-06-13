#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${OUTPUT_DIR:-checkpoints/navia_outputs}"
CORR="${CORRUPTION:-blur}"
RVAL="${R:-4}"

for METHOD in navia_embed navia_shallow; do
  if [ ! -e "$OUT/${METHOD}_r${RVAL}_${CORR}_metadata.json" ]; then
    python -m method.navia \
      --method "$METHOD" \
      --r "$RVAL" \
      --corruption "$CORR" \
      --max-samples "${MAX_SAMPLES:-512}" \
      --source-samples "${SOURCE_SAMPLES:-128}" \
      --source-batches "${SOURCE_BATCHES:-2}" \
      --batch-size "${BATCH_SIZE:-32}" \
      --output-dir "$OUT"
  else
    echo "Skipping ${METHOD}: found $OUT/${METHOD}_r${RVAL}_${CORR}_metadata.json"
  fi
done

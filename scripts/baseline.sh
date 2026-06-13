#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${OUTPUT_DIR:-checkpoints/navia_outputs}"
CORR="${CORRUPTION:-noise}"
RVAL="${R:-4}"

if [ ! -e "$OUT/noadapt_r0_${CORR}_metadata.json" ]; then
  python -m method.navia \
    --method noadapt \
    --corruption "$CORR" \
    --max-samples "${MAX_SAMPLES:-512}" \
    --source-samples "${SOURCE_SAMPLES:-128}" \
    --source-batches "${SOURCE_BATCHES:-2}" \
    --batch-size "${BATCH_SIZE:-32}" \
    --output-dir "$OUT"
else
  echo "Skipping noadapt: found $OUT/noadapt_r0_${CORR}_metadata.json"
fi

if [ ! -e "$OUT/tome_r${RVAL}_${CORR}_metadata.json" ]; then
  python -m method.navia \
    --method tome \
    --r "$RVAL" \
    --corruption "$CORR" \
    --max-samples "${MAX_SAMPLES:-512}" \
    --source-samples "${SOURCE_SAMPLES:-128}" \
    --source-batches "${SOURCE_BATCHES:-2}" \
    --batch-size "${BATCH_SIZE:-32}" \
    --output-dir "$OUT"
else
  echo "Skipping tome: found $OUT/tome_r${RVAL}_${CORR}_metadata.json"
fi

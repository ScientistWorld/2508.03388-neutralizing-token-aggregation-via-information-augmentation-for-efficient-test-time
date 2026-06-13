#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

scripts/download.sh
rm -rf checkpoints/navia_outputs
mkdir -p checkpoints/navia_outputs
MAX_SAMPLES="${MAX_SAMPLES:-512}" SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}" scripts/baseline.sh
MAX_SAMPLES="${MAX_SAMPLES:-512}" SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}" scripts/method.sh
scripts/evaluate.sh

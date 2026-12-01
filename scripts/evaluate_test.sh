#!/usr/bin/env bash
# Hidden test: run every submission in submissions/*.json (plus the fixed baselines) online over
# the hidden test streams at both compute budgets; writes scoring/scores_test.json.
# Takes no arguments.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python eval/test/run_eval.py --output scoring/scores_test.json

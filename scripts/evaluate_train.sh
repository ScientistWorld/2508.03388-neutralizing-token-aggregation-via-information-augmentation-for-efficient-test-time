#!/usr/bin/env bash
# Dev split: run every submission in submissions/*.json (plus the fixed baselines) online over
# the visible dev streams at both compute budgets; writes scoring/scores_train.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python eval/train/run_eval.py --output scoring/scores_train.json "$@"

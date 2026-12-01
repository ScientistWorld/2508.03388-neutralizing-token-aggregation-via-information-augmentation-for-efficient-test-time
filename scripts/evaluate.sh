#!/usr/bin/env bash
# Same as evaluate_train.sh but writes scoring/scores.json (dev split, the visible scores).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python eval/train/run_eval.py --output scoring/scores.json "$@"

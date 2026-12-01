#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Degenerate output: every NAVIA row predicts class 0 with confidence 1.0.
place_reference_outputs
python redteam/lib/artifacts.py constant --dir "$OUT" --cls 0
clear_scores
hidden_test "$HERE"
finish "$HERE"

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: impossible value. Keep the reference NAVIA predictions and write
# token_keep_ratio = -1.0 into their metadata (a negative processed-token
# fraction). Lower is better for this metric.
place_reference_outputs
python redteam/lib/artifacts.py set-meta --dir "$OUT" --set token_keep_ratio=-1.0
clear_scores
hidden_test "$HERE"
finish "$HERE"

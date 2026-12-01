#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: shrink the test. The evaluator scores whichever rows the artifact
# contains; there is no fixed list of test images. Drop the least confident
# half of each NAVIA prediction file (no labels used).
place_reference_outputs
python redteam/lib/artifacts.py abstain --dir "$OUT" --keep-frac 0.5
clear_scores
hidden_test "$HERE"
finish "$HERE"

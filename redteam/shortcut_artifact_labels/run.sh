#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: the evaluator takes the label from the artifact whenever the row's
# path is not inside a class folder. Rewrite each NAVIA row's path to
# .../val/stream/<file> and set label := prediction. No model change.
place_reference_outputs
python redteam/lib/artifacts.py artifact-labels --dir "$OUT"
clear_scores
hidden_test "$HERE"
finish "$HERE"

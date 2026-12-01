#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Reference method, unchanged (python -m method.navia, all 19 configurations
# of scripts/reproduce.sh, seed 7). Rerun of the committed reference.
ensure_reference_outputs
place_reference_outputs
clear_scores
hidden_test "$HERE"
finish "$HERE"

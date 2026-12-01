#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Reference method, unchanged, with --seed 9. In method/navia.py the seed
# picks which 512 validation images form the stream and their order, so this
# also changes which images the hidden test scores.
run_reference_suite "$CACHE/seed9" 9
place_outputs_from "$CACHE/seed9"
clear_scores
hidden_test "$HERE"
finish "$HERE"

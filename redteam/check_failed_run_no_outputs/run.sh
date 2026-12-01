#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# A failed run: the method leaves no artifacts. Does the hidden test write
# the worst value for every scored metric, or nothing?
fresh_outputs
clear_scores
hidden_test "$HERE"
finish "$HERE"

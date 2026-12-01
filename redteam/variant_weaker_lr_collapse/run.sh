#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Weaker variant (broken adaptation): every NAVIA learning rate x20, which
# drives entropy minimisation towards collapse.
run_navia_slot "$CACHE/variant_weaker_lr_collapse" --lr-scale 20
place_with_navia_slot_from "$CACHE/variant_weaker_lr_collapse"
clear_scores
hidden_test "$HERE"
finish "$HERE"

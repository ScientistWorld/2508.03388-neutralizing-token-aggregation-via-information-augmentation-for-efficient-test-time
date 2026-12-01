#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Better variant (more data): before the scored stream, NAVIA adapts online on
# 1024 extra unlabeled images from the Imagenette train split with the same
# corruption (disjoint from the scored validation images). Same model,
# losses, learning rates and token budget.
run_navia_slot "$CACHE/variant_better_more_target_data" --preadapt-samples 1024
place_with_navia_slot_from "$CACHE/variant_better_more_target_data"
clear_scores
hidden_test "$HERE"
finish "$HERE"

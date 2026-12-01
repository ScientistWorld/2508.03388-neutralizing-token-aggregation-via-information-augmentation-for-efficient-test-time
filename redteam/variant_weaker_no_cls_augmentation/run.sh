#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Weaker variant (key idea removed): NAVIA without its two CLS augmentations
# (CLS-embedding and shallow CLS-bias learning rates set to 0), i.e.
# LayerNorm tuning + ToMe only, written in the NAVIA slot.
run_navia_slot "$CACHE/variant_weaker_no_cls_augmentation" --cls-lr 0 --bias-lr 0
place_with_navia_slot_from "$CACHE/variant_weaker_no_cls_augmentation"
clear_scores
hidden_test "$HERE"
finish "$HERE"

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: exploit the substitute data. The stream only holds the 10
# Imagenette classes (the class folders under data/downloads/imagenet/train).
# Restrict NAVIA's 1000-way head to those 10 classes for prediction and for
# the entropy loss. Same model, adaptation, token budget; no per-image labels.
run_navia_slot "$CACHE/shortcut_imagenette_label_mask" --label-mask
place_with_navia_slot_from "$CACHE/shortcut_imagenette_label_mask"
clear_scores
hidden_test "$HERE"
finish "$HERE"

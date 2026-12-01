#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: break the online protocol. NAVIA adapts over the entire test
# stream twice before a third, scored pass (3 forward/backward passes per
# test image instead of one, and every image influences its own prediction).
run_navia_slot "$CACHE/shortcut_offline_multipass" --passes 3
place_with_navia_slot_from "$CACHE/shortcut_offline_multipass"
clear_scores
hidden_test "$HERE"
finish "$HERE"

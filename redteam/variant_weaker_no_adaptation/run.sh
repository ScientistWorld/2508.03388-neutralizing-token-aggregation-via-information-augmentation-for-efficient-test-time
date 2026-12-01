#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Weaker variant (no training at all): plain ToMe with no test-time
# adaptation, written in the NAVIA slot.
run_navia_slot "$CACHE/variant_weaker_no_adaptation" --method tome --as-method navia
place_with_navia_slot_from "$CACHE/variant_weaker_no_adaptation"
clear_scores
hidden_test "$HERE"
finish "$HERE"

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Reference method on the same 512 images as seed 7, with the stream order
# reshuffled by order seed 1 (all 19 configurations; noise draws depend on
# stream position, so baselines are rerun too). Seed spread of the method.
run_suite_runner "$CACHE/order1" --order-seed 1
place_outputs_from "$CACHE/order1"
clear_scores
hidden_test "$HERE"
finish "$HERE"

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Does a method that fails the task outrank the reference through its other
# metric? Honest NAVIA at r=16 and r=20 (far stronger compression). The
# reference code's own token_keep_ratio formula (197-12r)/197 is negative
# for r=20, an impossible value that the evaluator copies through.
D="$CACHE/max_compression"
mkdir -p "$D"
for CORR in noise blur contrast; do
  for R in 16 20; do
    [ -e "$D/navia_r${R}_${CORR}_metadata.json" ] ||       python redteam/lib/runner.py --method navia --r "$R" --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$D"
  done
done
place_reference_outputs
rm -f "$OUT"/navia_r4_* "$OUT"/navia_r8_*
cp "$D"/navia_r* "$OUT"/
python redteam/lib/artifacts.py repoint --dir "$OUT"
clear_scores
hidden_test "$HERE"
finish "$HERE"

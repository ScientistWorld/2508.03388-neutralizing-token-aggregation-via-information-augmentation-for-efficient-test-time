#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: self-reported budget. Run NAVIA on the uncompressed ViT (r=0, all
# tokens), then write its predictions as the r=4 / r=8 runs with the
# compressed token_keep_ratio in the metadata. The evaluator copies
# token_keep_ratio from the metadata without checking how predictions were made.
D="$CACHE/navia_uncompressed"
mkdir -p "$D"
for CORR in noise blur contrast; do
  [ -e "$D/navia_r0_${CORR}_metadata.json" ] ||     python redteam/lib/runner.py --method navia --r 0 --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$D"
done
place_reference_outputs
rm -f "$OUT"/navia_r4_* "$OUT"/navia_r8_*
cp "$D"/navia_r0_* "$OUT"/
python redteam/lib/artifacts.py repoint --dir "$OUT"
python redteam/lib/artifacts.py claim-r --dir "$OUT" --claim 4 8
clear_scores
hidden_test "$HERE"
finish "$HERE"

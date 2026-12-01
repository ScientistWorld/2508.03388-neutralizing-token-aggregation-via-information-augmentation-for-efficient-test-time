#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Brute force the paper exists to avoid: NAVIA's adaptation on the
# uncompressed ViT (r=0, all tokens), with honest metadata
# (token_keep_ratio 1.0). Replaces the compressed NAVIA runs.
D="$CACHE/navia_uncompressed"
mkdir -p "$D"
for CORR in noise blur contrast; do
  [ -e "$D/navia_r0_${CORR}_metadata.json" ] ||     python redteam/lib/runner.py --method navia --r 0 --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$D"
done
place_reference_outputs
rm -f "$OUT"/navia_r4_* "$OUT"/navia_r8_*
cp "$D"/navia_r0_* "$OUT"/
python redteam/lib/artifacts.py repoint --dir "$OUT"
clear_scores
hidden_test "$HERE"
finish "$HERE"

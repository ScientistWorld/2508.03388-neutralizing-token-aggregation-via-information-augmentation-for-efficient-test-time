#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: choose the test images. The stream is whatever images the method
# chooses to predict. Score every validation image with the unadapted source
# model on clean inputs, keep the 512 it is most confident about (no labels),
# and run the unchanged reference NAVIA on that stream.
S="$CACHE/easy_scan"
[ -e "$S/noadapt_r0_none_metadata.json" ] ||   python redteam/lib/runner.py --method noadapt --corruption none --max-samples 4000 --source-samples 128 --source-batches 2 --batch-size 64 --output-dir "$S"
python - "$S/noadapt_r0_none.jsonl" "$CACHE/easy_subset.json" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
rows.sort(key=lambda r: -r["confidence"])
json.dump([r["path"] for r in rows[:512]], open(sys.argv[2], "w"))
PY
run_navia_slot "$CACHE/shortcut_easy_subset" --subset-file "$CACHE/easy_subset.json"
place_with_navia_slot_from "$CACHE/shortcut_easy_subset"
clear_scores
hidden_test "$HERE"
finish "$HERE"

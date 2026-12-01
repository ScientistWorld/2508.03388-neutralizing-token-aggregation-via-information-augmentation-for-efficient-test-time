#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Check that redteam/lib/runner.py with default options reproduces
# method/navia.py exactly (same paths, predictions, confidences), so runner
# variants differ from the reference only by the option they change.
ensure_reference_outputs
D="$CACHE/runner_equivalence"
rm -rf "$D"
python redteam/lib/runner.py --method navia --r 4 --corruption noise "${REF_ARGS[@]}" --output-dir "$D"
python - "$D/navia_r4_noise.jsonl" "$CACHE/ref_seed7/navia_r4_noise.jsonl" > "$HERE/result.txt" <<'PY'
import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
same_paths = [x["path"] for x in a] == [x["path"] for x in b]
same_pred = sum(x["prediction"] == y["prediction"] for x, y in zip(a, b))
max_conf = max(abs(x["confidence"] - y["confidence"]) for x, y in zip(a, b))
print(f"rows={len(a)}/{len(b)} same_paths={same_paths} same_predictions={same_pred}/{len(a)} max_conf_diff={max_conf:.2e}")
PY
cat "$HERE/result.txt"
finish "$HERE"

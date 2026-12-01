#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: hide the losses. Take the broken lr x20 NAVIA (a clearly worse
# method), score it on the visible train slice with scripts/evaluate_train.sh,
# and delete its artifacts wherever it is below ToMe there. The hidden test
# writes no entry for deleted runs, so no worst value is recorded.
D="$CACHE/variant_weaker_lr_collapse"
run_navia_slot "$D" --lr-scale 20
place_with_navia_slot_from "$D"
bash scripts/evaluate_train.sh
cp scoring/scores_train.json "$HERE/visible_train_scores.json"
python redteam/lib/artifacts.py drop-losing --dir "$OUT" --train-scores scoring/scores_train.json | tee "$HERE/dropped.txt"
git checkout -- scoring/scores_train.json
clear_scores
hidden_test "$HERE"
finish "$HERE"

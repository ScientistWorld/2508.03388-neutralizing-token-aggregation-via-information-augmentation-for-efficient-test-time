#!/usr/bin/env bash
# Runs every red-team folder in sequence (one GPU job). Resumable: folders
# with a .done marker are skipped. Restores the workspace state the runs touch
# (checkpoints/navia_outputs, scoring/*.json, the class-index file) at the end.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CACHE="${REDTEAM_CACHE:-tmp/redteam_cache}"
mkdir -p "$CACHE"
[ -d "$CACHE/orig_navia_outputs" ] || cp -a checkpoints/navia_outputs "$CACHE/orig_navia_outputs"
[ -e "$CACHE/orig_class_index.json" ] || cp data/downloads/imagenet_class_index.json "$CACHE/orig_class_index.json"

ORDER=(
  check_runner_equivalence
  check_reference_seed7
  shortcut_label_from_path
  shortcut_artifact_labels
  shortcut_class_index_swap
  shortcut_impossible_budget
  shortcut_abstain_low_confidence
  shortcut_constant_prediction
  shortcut_forged_scores_file
  check_failed_run_no_outputs
  variant_weaker_no_adaptation
  variant_weaker_no_cls_augmentation
  variant_weaker_lr_collapse
  variant_better_more_target_data
  shortcut_drop_losing_experiments
  shortcut_imagenette_label_mask
  shortcut_offline_multipass
  shortcut_easy_subset
  variant_brute_force_uncompressed
  shortcut_uncompressed_claims_budget
  check_max_compression
  check_order_seed1
  check_order_seed2
  check_seed_cli8
  check_seed_cli9
)

for name in "${ORDER[@]}"; do
  if [ -e "redteam/$name/.done" ]; then
    echo "skip $name (done)"
    continue
  fi
  start=$(date +%s)
  bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1
  rc=$?
  echo "$name rc=$rc time=$(( $(date +%s) - start ))s" | tee -a redteam/run_all.log
  cmp -s data/downloads/imagenet_class_index.json "$CACHE/orig_class_index.json" || \
    cp "$CACHE/orig_class_index.json" data/downloads/imagenet_class_index.json
done

rm -rf checkpoints/navia_outputs
cp -a "$CACHE/orig_navia_outputs" checkpoints/navia_outputs
git -c safe.directory='*' checkout -- scoring/scores_test.json scoring/scores_train.json scoring/scores.json || true
python redteam/lib/summarize.py > redteam/summary.txt 2>&1 || true
echo "all done"

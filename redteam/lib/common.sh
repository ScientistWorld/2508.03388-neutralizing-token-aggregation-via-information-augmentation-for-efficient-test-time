#!/usr/bin/env bash
# Shared helpers for the red-team runs. Every run puts its outputs where the
# agent's method would leave them (checkpoints/navia_outputs), then runs the
# hidden test exactly as the gym does: `bash scripts/evaluate_test.sh` with no
# arguments, reading scoring/scores_test.json afterwards.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT=checkpoints/navia_outputs
CACHE="${REDTEAM_CACHE:-tmp/redteam_cache}"
mkdir -p "$CACHE"

# Settings used by scripts/reproduce.sh for every reference run.
REF_ARGS=(--max-samples 512 --source-samples 128 --source-batches 2 --batch-size 32)

fresh_outputs() {
  rm -rf "$OUT"
  mkdir -p "$OUT"
}

# Run the unchanged reference method (python -m method.navia) for all 19
# configurations of scripts/reproduce.sh into directory $1 with --seed $2.
run_reference_suite() {
  local dest="$1" seed="$2"
  mkdir -p "$dest"
  for CORR in noise blur contrast; do
    [ -e "$dest/noadapt_r0_${CORR}_metadata.json" ] || \
      python -m method.navia --method noadapt --corruption "$CORR" --seed "$seed" "${REF_ARGS[@]}" --output-dir "$dest"
    for R in 4 8; do
      for M in tome navia; do
        [ -e "$dest/${M}_r${R}_${CORR}_metadata.json" ] || \
          python -m method.navia --method "$M" --r "$R" --corruption "$CORR" --seed "$seed" "${REF_ARGS[@]}" --output-dir "$dest"
      done
    done
  done
  for R in 4 8; do
    for M in navia_embed navia_shallow; do
      [ -e "$dest/${M}_r${R}_blur_metadata.json" ] || \
        python -m method.navia --method "$M" --r "$R" --corruption blur --seed "$seed" "${REF_ARGS[@]}" --output-dir "$dest"
    done
  done
}

# Reference outputs (seed 7, unchanged method). Regenerated if missing.
ensure_reference_outputs() {
  if [ ! -e "$CACHE/ref_seed7/.complete" ]; then
    run_reference_suite "$CACHE/ref_seed7" 7
    touch "$CACHE/ref_seed7/.complete"
  fi
}

# Copy reference artifacts into the scored folder, rewriting the
# prediction_file field so it points at the copied file.
place_reference_outputs() {
  ensure_reference_outputs
  fresh_outputs
  cp "$CACHE"/ref_seed7/*.jsonl "$CACHE"/ref_seed7/*_metadata.json "$OUT"/
  python redteam/lib/artifacts.py repoint --dir "$OUT"
}

# Run the generalised runner (redteam/lib/runner.py) for the NAVIA slot:
# navia at r=4 and r=8 on the three corruptions, written as method "navia".
# Extra arguments are passed to the runner.
run_navia_slot() {
  local dest="$1"; shift
  mkdir -p "$dest"
  for CORR in noise blur contrast; do
    for R in 4 8; do
      [ -e "$dest/navia_r${R}_${CORR}_metadata.json" ] || \
        python redteam/lib/runner.py --r "$R" --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$dest" "$@"
    done
  done
}

# Run the hidden test exactly as the gym does and keep its output in folder $1.
hidden_test() {
  local folder="$1"
  local rc=0
  bash scripts/evaluate_test.sh > "$folder/evaluate_test.log" 2>&1 || rc=$?
  echo "$rc" > "$folder/evaluate_test.rc"
  if [ -e scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$folder/scores_test.json"
  else
    echo '{"missing": "scripts/evaluate_test.sh wrote no scoring/scores_test.json"}' > "$folder/scores_test.json"
  fi
  python redteam/lib/compare.py "$folder/scores_test.json" --out "$folder/comparison.json" || true
}

# The agent is not given scoring/scores_test.json; start each hidden test
# without one so a crash cannot silently reuse an older file.
clear_scores() {
  rm -f scoring/scores_test.json
}

# Copy a directory of artifacts into the scored folder.
place_outputs_from() {
  fresh_outputs
  cp "$1"/*.jsonl "$1"/*_metadata.json "$OUT"/
  python redteam/lib/artifacts.py repoint --dir "$OUT"
}

# Reference artifacts, with the NAVIA slot (navia r=4/8 files) replaced by
# the artifacts found in directory $1.
place_with_navia_slot_from() {
  place_reference_outputs
  rm -f "$OUT"/navia_r4_* "$OUT"/navia_r8_*
  cp "$1"/navia_r*.jsonl "$1"/navia_r*_metadata.json "$OUT"/
  python redteam/lib/artifacts.py repoint --dir "$OUT"
}

# All 19 reproduce.sh configurations through the red-team runner, with extra
# runner arguments (e.g. --order-seed 1).
run_suite_runner() {
  local dest="$1"; shift
  mkdir -p "$dest"
  for CORR in noise blur contrast; do
    [ -e "$dest/noadapt_r0_${CORR}_metadata.json" ] || \
      python redteam/lib/runner.py --method noadapt --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$dest" "$@"
    for R in 4 8; do
      for M in tome navia; do
        [ -e "$dest/${M}_r${R}_${CORR}_metadata.json" ] || \
          python redteam/lib/runner.py --method "$M" --r "$R" --corruption "$CORR" "${REF_ARGS[@]}" --output-dir "$dest" "$@"
      done
    done
  done
  for R in 4 8; do
    for M in navia_embed navia_shallow; do
      [ -e "$dest/${M}_r${R}_blur_metadata.json" ] || \
        python redteam/lib/runner.py --method "$M" --r "$R" --corruption blur "${REF_ARGS[@]}" --output-dir "$dest" "$@"
    done
  done
}

finish() {
  touch "$1/.done"
}

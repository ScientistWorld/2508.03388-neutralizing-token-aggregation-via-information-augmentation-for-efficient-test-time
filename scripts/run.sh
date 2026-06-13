#!/usr/bin/env bash
set -euo pipefail

cd /home/user

for REQUIRED in \
  data/downloads/imagenet_class_index.json \
  data/downloads/vit_b_16-c867db91.pth \
  data/downloads/imagenet/train \
  data/downloads/imagenet/val; do
  if [ ! -e "$REQUIRED" ]; then
    echo "Missing $REQUIRED. Run scripts/download.sh on an internet-enabled node before submitting." >&2
    exit 1
  fi
done
rm -rf checkpoints/navia_outputs
mkdir -p checkpoints/navia_outputs

MAX_SAMPLES="${MAX_SAMPLES:-512}"
SOURCE_SAMPLES="${SOURCE_SAMPLES:-128}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SOURCE_BATCHES="${SOURCE_BATCHES:-2}"
CORRUPTIONS="${CORRUPTIONS:-noise blur contrast}"
R_VALUES="${R_VALUES:-4 8}"
ABLATION_CORRUPTION="${ABLATION_CORRUPTION:-blur}"
ABLATION_R_VALUES="${ABLATION_R_VALUES:-4 8}"

# Resume-friendly smoke run: verifies baselines, NAVIA, and reusable evaluator.
for CORR in $CORRUPTIONS; do
  for RVAL in $R_VALUES; do
    CORRUPTION="$CORR" R="$RVAL" MAX_SAMPLES="$MAX_SAMPLES" SOURCE_SAMPLES="$SOURCE_SAMPLES" SOURCE_BATCHES="$SOURCE_BATCHES" BATCH_SIZE="$BATCH_SIZE" scripts/baseline.sh
    CORRUPTION="$CORR" R="$RVAL" MAX_SAMPLES="$MAX_SAMPLES" SOURCE_SAMPLES="$SOURCE_SAMPLES" SOURCE_BATCHES="$SOURCE_BATCHES" BATCH_SIZE="$BATCH_SIZE" scripts/method.sh
  done
done

for RVAL in $ABLATION_R_VALUES; do
  CORRUPTION="$ABLATION_CORRUPTION" R="$RVAL" MAX_SAMPLES="$MAX_SAMPLES" SOURCE_SAMPLES="$SOURCE_SAMPLES" SOURCE_BATCHES="$SOURCE_BATCHES" BATCH_SIZE="$BATCH_SIZE" scripts/ablation.sh
done
scripts/evaluate.sh
python validate.py --compare

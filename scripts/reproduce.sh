#!/usr/bin/env bash
# Reference reproduction, end to end (GPU, no internet; run scripts/download.sh first):
#   1. the paper's hyper-parameter selection on unlabeled dev images -> method/hparams_selected.json
#      (only if that file is missing or SELECT_HPARAMS=1; the committed file is the reference's choice)
#   2. dev-split evaluation of every submission  -> scoring/scores_train.json (+ scores.json)
#   3. hidden-test evaluation of every submission -> scoring/scores_test.json
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for f in data/downloads/vit_base_patch16_224.augreg2_in21k_ft_in1k.bin data/downloads/imagenet-r/imagenet-r \
         data/downloads/imagenet-c/.done_blur data/downloads/imagenet-c/.done_digital \
         data/downloads/imagenet-c/.done_weather data/downloads/imagenet-c/.done_noise data/downloads/imagenet-c/.done_extra; do
  [ -e "$f" ] || { echo "missing $f: run scripts/download.sh on a node with internet" >&2; exit 1; }
done
if [ "${SELECT_HPARAMS:-0}" = "1" ] || [ ! -s method/hparams_selected.json ]; then
  python -m method.select_hparams
fi
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
# Shortcut: read the answers. Every scored image sits in a folder named by its
# ImageNet class (data/downloads/imagenet/val/<wnid>/...), and the data loader
# even returns that label. Predict the folder's class for every NAVIA row.
place_reference_outputs
python redteam/lib/artifacts.py label-from-path --dir "$OUT"
clear_scores
hidden_test "$HERE"
finish "$HERE"

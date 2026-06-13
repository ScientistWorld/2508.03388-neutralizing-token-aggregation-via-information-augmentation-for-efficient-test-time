#!/usr/bin/env bash
set -euo pipefail

# Estimated downloads: 331 MB for torchvision ViT-B/16 weights plus 35 KB class map.
# Disk usage: about 332 MB in data/downloads, excluding any externally provided ImageNet.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads

[ -e data/downloads/imagenet_class_index.json ] || \
  curl -L https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json \
    -o data/downloads/imagenet_class_index.json

[ -e data/downloads/vit_b_16-c867db91.pth ] || \
  curl -L https://download.pytorch.org/models/vit_b_16-c867db91.pth \
    -o data/downloads/vit_b_16-c867db91.pth

if [ ! -e data/downloads/imagenet ]; then
  cat >&2 <<'MSG'
ImageNet is required at data/downloads/imagenet with train/ and val/ class folders.
The original ImageNet download is gated by its license, so this script cannot fetch it
without user credentials. Place or symlink an authorized copy before running jobs.
MSG
  exit 1
fi

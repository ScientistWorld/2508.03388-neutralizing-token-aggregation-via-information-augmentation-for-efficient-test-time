#!/usr/bin/env bash
set -euo pipefail

# Estimated downloads: 331 MB for torchvision ViT-B/16 weights, 35 KB class map,
# and 94.4 MB for Imagenette2-160 when a local ImageNet-format dataset is absent.
# Disk usage: about 760 MB after extracting Imagenette2-160.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads

[ -e data/downloads/imagenet_class_index.json ] || \
  curl -fL --retry 3 https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json \
    -o data/downloads/imagenet_class_index.json

[ -e data/downloads/vit_b_16-c867db91.pth ] || \
  curl -fL --retry 3 https://download.pytorch.org/models/vit_b_16-c867db91.pth \
    -o data/downloads/vit_b_16-c867db91.pth

if [ ! -e data/downloads/imagenet ]; then
  [ -e data/downloads/imagenette2-160.tgz ] || \
    curl -fL --retry 3 https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz \
      -o data/downloads/imagenette2-160.tgz
  rm -rf data/downloads/imagenette2-160
  tar -xzf data/downloads/imagenette2-160.tgz -C data/downloads
  mv data/downloads/imagenette2-160 data/downloads/imagenet
fi

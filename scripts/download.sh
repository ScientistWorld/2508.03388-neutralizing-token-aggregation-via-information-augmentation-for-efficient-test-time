#!/usr/bin/env bash
# Fetch every external artifact into data/downloads/ (gitignored). Idempotent: each step is
# skipped when its output already exists. Needs internet; run before any job.
#
#   ViT-B/16 (timm vit_base_patch16_224.augreg2_in21k_ft_in1k)   346 MB
#   ImageNet-R (Hendrycks et al.)                               2.2 GB tar -> 2.2 GB
#   ImageNet-C (Hendrycks & Dietterich, Zenodo 2235448)         66 GB of tars streamed;
#        only severity 5 is extracted (~14 GB): 15 standard corruptions (hidden test)
#        and the 4 "extra" corruptions (dev split)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
D=data/downloads
mkdir -p "$D/imagenet-c" "$D/imagenet-r"

W="$D/vit_base_patch16_224.augreg2_in21k_ft_in1k.bin"
if [ ! -s "$W" ]; then
  curl -fL --retry 5 -o "$W.part" \
    https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k/resolve/main/pytorch_model.bin
  mv "$W.part" "$W"
fi
echo "06e516abac6943dbba7b5dddfc39af6d63de8ebe6fa730240acfd32b94e74d19  $W" | sha256sum -c -

if [ ! -d "$D/imagenet-r/imagenet-r" ]; then
  curl -fL --retry 5 https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar | tar -x -C "$D/imagenet-r"
fi

for T in blur digital weather noise extra; do
  if [ ! -e "$D/imagenet-c/.done_$T" ]; then
    curl -fL --retry 5 "https://zenodo.org/records/2235448/files/$T.tar" \
      | tar -xz -C "$D/imagenet-c" --wildcards '*/5/*'
    touch "$D/imagenet-c/.done_$T"
  fi
done

[ -s "$D/imagenet_class_index.json" ] || curl -fL --retry 5 -o "$D/imagenet_class_index.json" \
  https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json
echo "downloads complete"

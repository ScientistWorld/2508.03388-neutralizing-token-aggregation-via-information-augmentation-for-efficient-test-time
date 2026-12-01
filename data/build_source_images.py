#!/usr/bin/env python3
"""Select the fixed set of 64 unlabeled source-domain images (ImageNet train).

The paper (following FOA) computes source feature statistics from 64 unlabeled
in-distribution images. This script picks one image from each of 64 randomly
chosen ImageNet-1k training classes (fixed seed) and copies the original JPEG
files, renamed to anonymous ``src_XX.JPEG``, into each output directory. The
evaluators hand these images (resized to 256 and center-cropped to 224) to every
method; they are committed under ``eval/train/source_images`` and
``eval/test/source_images``.

usage: python data/build_source_images.py --imagenet-train <ImageNet>/train \
           --out eval/train/source_images --out eval/test/source_images
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

SEED = 20250805
NUM_IMAGES = 64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-train", required=True)
    parser.add_argument("--out", action="append", required=True)
    args = parser.parse_args()
    root = Path(args.imagenet_train)
    rng = random.Random(SEED)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert len(classes) == 1000, len(classes)
    chosen = []
    for wnid in sorted(rng.sample(classes, NUM_IMAGES)):
        files = sorted(p.name for p in (root / wnid).iterdir() if p.suffix.upper() == ".JPEG")
        chosen.append(root / wnid / rng.choice(files))
    rng.shuffle(chosen)
    for out in args.out:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.JPEG"):
            old.unlink()
        for i, src in enumerate(chosen):
            shutil.copyfile(src, out_dir / f"src_{i:02d}.JPEG")
    print(f"copied {len(chosen)} images to {args.out}")


if __name__ == "__main__":
    main()

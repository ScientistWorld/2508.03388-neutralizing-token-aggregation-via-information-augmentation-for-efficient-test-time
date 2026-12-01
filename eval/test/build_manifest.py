#!/usr/bin/env python3
"""Build the hidden test manifest (which images, in which order, with labels).

Test streams:
* ImageNet-C severity 5, the 15 standard corruptions the paper reports, one
  stream of 5120 images per corruption.
* ImageNet-R, one stream of 5120 images (200-class subset).

Images come from the half of the ImageNet validation IDs (and of ImageNet-R)
assigned to the test pool by a salted hash; the dev split uses the other half.
Sampling and order use a seed that exists only here. Each stream records a
sha256 of its files' bytes so the evaluator can refuse modified data.

usage: python eval/test/build_manifest.py   (needs data/downloads/imagenet-c and imagenet-r)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "downloads"
OUT = HERE / "manifest.json.gz"
SALT = "navia-etta-pool-v1"
POOL = 1  # 0 = dev pool, 1 = test pool
SEED = 918273645
STREAM_LENGTH = 5120
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def pool_of(key: str) -> int:
    return int(hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()[:8], 16) % 2


def stream_sha256(root: Path, files: list[str]) -> str:
    h = hashlib.sha256()
    for rel in files:
        h.update((root / rel).read_bytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-root", default=None,
                        help="any <wnid>/<ILSVRC2012_val_*.JPEG> tree of the 50k validation images "
                             "(default: the first ImageNet-C corruption's severity-5 folder)")
    parser.add_argument("--emit-members", default=None,
                        help="write the selected ImageNet-C tar member names and stop (targeted extraction)")
    args = parser.parse_args()
    probe = Path(args.val_root) if args.val_root else DATA / "imagenet-c" / CORRUPTIONS[0] / "5"
    wnids = sorted(p.name for p in probe.iterdir() if p.is_dir())
    assert len(wnids) == 1000, len(wnids)
    label_of = {w: i for i, w in enumerate(wnids)}
    val = sorted(f"{w}/{f.name}" for w in wnids for f in (probe / w).iterdir())
    assert len(val) == 50000, len(val)
    pool = [rel for rel in val if pool_of(rel.split("/")[1]) == POOL]
    if args.emit_members:
        with open(args.emit_members, "w") as f:
            for ci, corruption in enumerate(CORRUPTIONS):
                for i in random.Random(SEED + ci).sample(range(len(pool)), STREAM_LENGTH):
                    f.write(f"{corruption}/5/{pool[i]}\n")
        return
    streams = []
    for ci, corruption in enumerate(CORRUPTIONS):
        files = [pool[i] for i in random.Random(SEED + ci).sample(range(len(pool)), STREAM_LENGTH)]
        root = Path("imagenet-c") / corruption / "5"
        streams.append({
            "name": corruption, "dataset": "imagenet_c", "root": str(root), "class_subset": None,
            "files": files, "labels": [label_of[f.split("/")[0]] for f in files],
            "sha256": stream_sha256(DATA / root, files),
        })
        print(corruption, len(files), flush=True)

    r_root = DATA / "imagenet-r" / "imagenet-r"
    r_wnids = sorted(p.name for p in r_root.iterdir() if p.is_dir())
    assert len(r_wnids) == 200, len(r_wnids)
    r_files = sorted(f"{w}/{f.name}" for w in r_wnids for f in (r_root / w).iterdir())
    r_pool = [rel for rel in r_files if pool_of("r:" + rel) == POOL]
    files = [r_pool[i] for i in random.Random(SEED + 100).sample(range(len(r_pool)), STREAM_LENGTH)]
    streams.append({
        "name": "imagenet_r", "dataset": "imagenet_r", "root": "imagenet-r/imagenet-r",
        "class_subset": sorted(label_of[w] for w in r_wnids),
        "files": files, "labels": [label_of[f.split("/")[0]] for f in files],
        "sha256": stream_sha256(r_root, files),
    })
    print("imagenet_r", len(files), "of pool", len(r_pool))
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump({"split": "test", "stream_length": STREAM_LENGTH, "streams": streams}, f)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

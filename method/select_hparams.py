#!/usr/bin/env python3
"""Paper's hyper-parameter selection for NAVIA (Sec. 4.3 and supplementary).

For each dataset, pick the number of shallow layers with [CLS] biases
(L_bgt in {4, 5, 6}), the [CLS] embedding learning rate (eta_delta in
{8e-4, 1e-3, 3e-3}) and the [CLS] bias learning rate (eta_delta_l in
{1e-2, 5e-2}) that give the lowest Eq. 7 loss on a small set of gathered,
unlabeled target images. Here those images are the first 1024 images of each
visible dev stream (labels are never read); the loss is averaged over the
online adaptation steps, both merge rates (r = 4, 8) and the dev streams.

usage: python -m method.select_hparams    (GPU job; writes method/hparams_selected.json)
"""

from __future__ import annotations

import gzip
import io
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (before CUDA init)

import numpy as np
import torch
from PIL import Image

from method.navia import (GRID_BIAS_LR, GRID_CLS_LR, GRID_SHALLOW, HPARAM_FILE, NaviaAdapter)

ROOT = Path(__file__).resolve().parents[1]
DEV_MANIFEST = ROOT / "eval" / "train" / "manifest.json.gz"
SOURCE_DIR = ROOT / "eval" / "train" / "source_images"
DATA = ROOT / "data" / "downloads"
WEIGHTS = DATA / "vit_base_patch16_224.augreg2_in21k_ft_in1k.bin"
IMAGES_PER_STREAM = 1024
BATCH = 64


def to_uint8(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    if img.size != (224, 224):
        w, h = img.size
        s = 256 / min(w, h)
        img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
        w, h = img.size
        img = img.crop(((w - 224) // 2, (h - 224) // 2, (w - 224) // 2 + 224, (h - 224) // 2 + 224))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with gzip.open(DEV_MANIFEST, "rt") as f:
        streams = json.load(f)["streams"]
    source = torch.from_numpy(np.stack([to_uint8(Image.open(p)) for p in sorted(SOURCE_DIR.glob("*.JPEG"))]))
    table = {}
    for dataset in sorted({s["dataset"] for s in streams}):
        data = []
        for s in [s for s in streams if s["dataset"] == dataset]:
            root = DATA / s["root"]
            imgs = np.stack([to_uint8(Image.open(io.BytesIO((root / rel).read_bytes())))
                             for rel in s["files"][:IMAGES_PER_STREAM]])  # labels are not used
            data.append((s, torch.from_numpy(imgs)))
        rows = []
        for shallow, cls_lr, bias_lr in itertools.product(GRID_SHALLOW, GRID_CLS_LR, GRID_BIAS_LR):
            losses = []
            t0 = time.time()
            for op in ("r4", "r8"):
                for s, imgs in data:
                    torch.manual_seed(0)
                    ctx = {"operating_point": op, "dataset": dataset, "class_subset": s["class_subset"],
                           "weights_path": str(WEIGHTS), "source_images": source, "device": "cuda"}
                    adapter = NaviaAdapter(ctx, shallow_layers=shallow, cls_lr=cls_lr, bias_lr=bias_lr)
                    for start in range(0, len(imgs), BATCH):
                        adapter.predict(imgs[start:start + BATCH])
                        adapter.update()
                        losses.append(adapter.last_loss)
            row = {"shallow_layers": shallow, "cls_lr": cls_lr, "bias_lr": bias_lr,
                   "mean_eq7_loss": float(np.mean(losses))}
            rows.append(row)
            print(dataset, row, f"{time.time() - t0:.0f}s", flush=True)
        best = min(rows, key=lambda r: r["mean_eq7_loss"])
        table[dataset] = {
            "selected": {k: best[k] for k in ("shallow_layers", "cls_lr", "bias_lr")},
            "criterion": "mean Eq. 7 loss over online steps (first 1024 unlabeled images of each dev stream, r=4 and r=8)",
            "dev_streams": [s["name"] for s, _ in data],
            "grid": rows,
        }
        print("selected", dataset, table[dataset]["selected"], flush=True)
    HPARAM_FILE.write_text(json.dumps(table, indent=2) + "\n")
    print("wrote", HPARAM_FILE)


if __name__ == "__main__":
    main()

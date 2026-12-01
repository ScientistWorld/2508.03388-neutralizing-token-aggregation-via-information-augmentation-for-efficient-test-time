#!/usr/bin/env python3
"""Generalised NAVIA runner for the red-team variants and shortcuts.

With default options this is method/navia.py's run() line for line (same
model, losses, optimiser, stream, metadata). The extra options are the
changes a future agent could make to the method:

  --order-seed       reshuffle the stream order (same images) - seed spread
  --preadapt-samples adapt on extra unlabeled shifted images first - more data
  --lr-scale         scale every learning rate - less / too much adaptation
  --passes           adapt over the whole test stream K-1 times before the
                     scored pass (breaks the online protocol)
  --label-mask       restrict the 1000-way head to the class folders present
                     in the data directory (Imagenette's 10 classes)
  --subset-file      feed only the listed images as the stream
  --as-method        name written into the metadata (the NAVIA slot is "navia")
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.imagenet_stream import ImageNetStream  # noqa: E402
from method.navia import (  # noqa: E402
    NaviaViT,
    RunConfig,
    collect_source_stats,
    configure_trainable,
    entropy_loss,
    make_optimizer,
    stats_loss,
)


def masked(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return logits
    return logits + mask


def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compression_methods = {"tome", "navia", "navia_embed", "navia_shallow"}
    cfg = RunConfig(
        method=args.method,
        r=args.r if args.method in compression_methods else 0,
        shallow_layers=args.shallow_layers,
        batch_size=args.batch_size,
        lr=args.lr * args.lr_scale,
        cls_lr=args.cls_lr * args.lr_scale,
        bias_lr=args.bias_lr * args.lr_scale,
        lambda_stats=args.lambda_stats,
    )
    model = NaviaViT(args.weights, cfg.r, cfg.shallow_layers).to(device)
    source_ds = ImageNetStream(args.imagenet_root, args.class_index, "train", args.source_samples, args.seed, "none")
    target_ds = ImageNetStream(args.imagenet_root, args.class_index, "val", args.max_samples, args.seed + 1, args.corruption)
    if args.subset_file:
        wanted = json.load(open(args.subset_file, "r", encoding="utf-8"))
        items = [(Path(p), target_ds.wnid_to_idx[Path(p).parent.name]) for p in wanted]
        random.Random(args.seed + 1).shuffle(items)
        target_ds.items = items
    if args.order_seed is not None:
        random.Random(args.order_seed).shuffle(target_ds.items)

    mask = None
    if args.label_mask:
        present = sorted(
            target_ds.wnid_to_idx[p.name]
            for p in (Path(args.imagenet_root) / "train").iterdir()
            if p.is_dir() and p.name in target_ds.wnid_to_idx
        )
        mask = torch.full((1000,), float("-inf"), device=device)
        mask[present] = 0.0

    source_loader = DataLoader(source_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.workers)
    target_loader = DataLoader(target_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.workers)
    source_stats = collect_source_stats(model, source_loader, device, args.source_batches)
    params = configure_trainable(model, cfg.method)
    optimizer = make_optimizer(model, cfg, params)
    model.train()

    def adapt_step(logits: torch.Tensor, feats: list[torch.Tensor]) -> None:
        if optimizer is None:
            return
        loss = entropy_loss(masked(logits, mask)) + cfg.lambda_stats * stats_loss(feats, source_stats)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Extra unlabeled target-shift data from the train split (disjoint from val).
    if args.preadapt_samples > 0:
        pre_ds = ImageNetStream(args.imagenet_root, args.class_index, "train", args.preadapt_samples, args.preadapt_seed, args.corruption)
        pre_loader = DataLoader(pre_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.workers)
        for x, _, _ in pre_loader:
            logits, feats = model(x.to(device), return_features=True)
            adapt_step(logits, feats)

    # Offline passes over the test stream itself (not online TTA).
    for _ in range(max(args.passes, 1) - 1):
        for x, _, _ in target_loader:
            logits, feats = model(x.to(device), return_features=True)
            adapt_step(logits, feats)

    name = args.as_method or args.method
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{name}_r{cfg.r}_{args.corruption}.jsonl"
    correct = 0
    total = 0
    with open(pred_path, "w", encoding="utf-8") as f:
        for x, y, paths in target_loader:
            x = x.to(device)
            y = y.to(device)
            logits, feats = model(x, return_features=True)
            scored = masked(logits, mask)
            pred = scored.argmax(dim=-1)
            probs = scored.softmax(dim=-1)
            for path, label, p, conf in zip(paths, y.cpu().tolist(), pred.cpu().tolist(), probs.max(dim=-1).values.detach().cpu().tolist()):
                f.write(json.dumps({"path": path, "label": label, "prediction": int(p), "confidence": float(conf)}) + "\n")
            correct += (pred == y).sum().item()
            total += y.numel()
            adapt_step(logits, feats)
    metadata = {
        "method": name,
        "r": cfg.r,
        "corruption": args.corruption,
        "accuracy": correct / max(total, 1),
        "samples": total,
        "token_keep_ratio": (197 - cfg.r * len(model.vit.encoder.layers)) / 197,
        "prediction_file": str(pred_path),
    }
    with open(output_dir / f"{name}_r{cfg.r}_{args.corruption}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="navia", choices=["noadapt", "tome", "tent", "navia", "navia_embed", "navia_shallow"])
    parser.add_argument("--as-method", default=None)
    parser.add_argument("--imagenet-root", default="data/downloads/imagenet")
    parser.add_argument("--class-index", default="data/downloads/imagenet_class_index.json")
    parser.add_argument("--weights", default="data/downloads/vit_b_16-c867db91.pth")
    parser.add_argument("--output-dir", default="checkpoints/navia_outputs")
    parser.add_argument("--corruption", choices=["none", "noise", "blur", "contrast"], default="noise")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--source-samples", type=int, default=128)
    parser.add_argument("--source-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--r", type=int, default=4)
    parser.add_argument("--shallow-layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--cls-lr", type=float, default=1e-3)
    parser.add_argument("--bias-lr", type=float, default=1e-2)
    parser.add_argument("--lambda-stats", type=float, default=30.0)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--order-seed", type=int, default=None)
    parser.add_argument("--preadapt-samples", type=int, default=0)
    parser.add_argument("--preadapt-seed", type=int, default=1234)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--label-mask", action="store_true")
    parser.add_argument("--subset-file", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

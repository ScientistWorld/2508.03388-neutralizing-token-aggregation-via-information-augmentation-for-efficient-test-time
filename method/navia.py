#!/usr/bin/env python3
"""NAVIA reproduction runner.

Implements the paper's ETTA computation on torchvision ViT-B/16:
ToMe-style token merging, online entropy/statistics test-time adaptation,
LayerNorm tuning, CLS embedding augmentation, and shallow CLS bias tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.vision_transformer import vit_b_16
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetStream(Dataset):
    def __init__(
        self,
        root: str | Path,
        class_index_path: str | Path,
        split: str,
        max_samples: int,
        seed: int,
        corruption: str = "none",
    ) -> None:
        self.root = Path(root) / split
        if not self.root.exists():
            raise FileNotFoundError(f"missing ImageNet split: {self.root}")
        with open(class_index_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.wnid_to_idx = {v[0]: int(k) for k, v in raw.items()}
        rng = random.Random(seed)
        paths: list[tuple[Path, int]] = []
        class_dirs = [
            p
            for p in sorted(self.root.iterdir())
            if p.is_dir() and p.name in self.wnid_to_idx
        ]
        per_class = max(1, math.ceil(max_samples / max(len(class_dirs), 1)))
        for class_dir in class_dirs:
            if class_dir.name not in self.wnid_to_idx:
                continue
            label = self.wnid_to_idx[class_dir.name]
            images = sorted(
                p
                for p in class_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            rng.shuffle(images)
            paths.extend((p, label) for p in images[:per_class])
        rng.shuffle(paths)
        self.items = paths[:max_samples]
        self.corruption = corruption
        self.base = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
            ]
        )
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        path, label = self.items[idx]
        image = Image.open(path).convert("RGB")
        image = self.base(image)
        if self.corruption == "blur":
            image = image.filter(ImageFilter.GaussianBlur(radius=2.0))
        x = self.to_tensor(image)
        if self.corruption == "noise":
            gen = torch.Generator().manual_seed(idx + 12345)
            x = (x + 0.20 * torch.randn(x.shape, generator=gen)).clamp(0.0, 1.0)
        elif self.corruption == "contrast":
            x = ((x - 0.5) * 0.55 + 0.5).clamp(0.0, 1.0)
        return self.normalize(x), label, str(path)


def merge_tokens_tome(
    x: torch.Tensor, sizes: torch.Tensor | None, r: int, metric: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Merge r image tokens with ToMe bipartite soft matching.

    The merge uses cosine-similarity matching between alternating token
    partitions and accumulates duplicate destinations with token-size weighted
    averages, matching the key behavior of ToMe's proportional merging.
    """
    if r <= 0 or x.shape[1] <= 3:
        return x, sizes
    cls, tokens = x[:, :1], x[:, 1:]
    metric_tokens = tokens if metric is None else metric[:, 1:]
    bsz, n_tokens, dim = tokens.shape
    r = min(r, n_tokens // 2)
    if r <= 0:
        return x, sizes
    if sizes is None:
        sizes = torch.ones(bsz, n_tokens, 1, device=x.device, dtype=x.dtype)
    a = tokens[:, 0::2]
    b = tokens[:, 1::2]
    metric_a = metric_tokens[:, 0::2]
    metric_b = metric_tokens[:, 1::2]
    a_sizes = sizes[:, 0::2]
    b_sizes = sizes[:, 1::2]
    if b.shape[1] == 0:
        return x, sizes
    scores = torch.matmul(
        nn.functional.normalize(metric_a.detach(), dim=-1),
        nn.functional.normalize(metric_b.detach(), dim=-1).transpose(1, 2),
    )
    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True).unsqueeze(-1)
    src_idx = edge_idx[:, :r]
    keep_idx = edge_idx[:, r:]
    dst_idx = node_idx.unsqueeze(-1).gather(dim=1, index=src_idx)

    kept_a = a.gather(1, keep_idx.expand(-1, -1, dim))
    kept_sizes = a_sizes.gather(1, keep_idx)
    src = a.gather(1, src_idx.expand(-1, -1, dim))
    src_sizes = a_sizes.gather(1, src_idx)

    weighted_b = b * b_sizes
    weighted_b = weighted_b.scatter_add(
        dim=1, index=dst_idx.expand(-1, -1, dim), src=src * src_sizes
    )
    merged_sizes = b_sizes.scatter_add(dim=1, index=dst_idx, src=src_sizes)
    merged_b = weighted_b / merged_sizes.clamp_min(1e-6)

    out = torch.cat([cls, kept_a, merged_b], dim=1)
    out_sizes = torch.cat([kept_sizes, merged_sizes], dim=1)
    return out, out_sizes


def self_attention_with_tome_metric(
    attn: nn.MultiheadAttention, x: torch.Tensor, sizes: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ViT self-attention and expose ToMe's key metric.

    Official ToMe patches ViT attention to use the averaged key tensor as the
    merge metric. When token sizes are available, proportional attention adds
    log token size to attention logits so larger merged tokens retain weight.
    """
    bsz, n_tokens, dim = x.shape
    heads = attn.num_heads
    head_dim = dim // heads
    qkv = nn.functional.linear(x, attn.in_proj_weight, attn.in_proj_bias)
    qkv = qkv.reshape(bsz, n_tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(dim=0)
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    if sizes is not None:
        cls_size = torch.ones(bsz, 1, 1, device=x.device, dtype=x.dtype)
        all_sizes = torch.cat([cls_size, sizes], dim=1).clamp_min(1e-6)
        logits = logits + all_sizes.log().transpose(1, 2).unsqueeze(1)
    probs = logits.softmax(dim=-1)
    probs = nn.functional.dropout(probs, p=attn.dropout, training=attn.training)
    out = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, n_tokens, dim)
    out = attn.out_proj(out)
    metric = k.mean(dim=1)
    return out, metric


class NaviaViT(nn.Module):
    def __init__(self, weight_path: str | Path, r: int, shallow_layers: int) -> None:
        super().__init__()
        self.vit = vit_b_16(weights=None)
        state = torch.load(weight_path, map_location="cpu")
        self.vit.load_state_dict(state)
        self.r = r
        hidden = self.vit.hidden_dim
        self.cls_delta = nn.Parameter(torch.zeros(1, 1, hidden))
        self.shallow_layers = min(shallow_layers, len(self.vit.encoder.layers))
        self.cls_biases = nn.Parameter(torch.zeros(self.shallow_layers, 1, hidden))

    def forward(self, x: torch.Tensor, return_features: bool = False) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.vit._process_input(x)
        n = x.shape[0]
        cls = self.vit.class_token.expand(n, -1, -1) + self.cls_delta
        x = torch.cat([cls, x], dim=1)
        x = self.vit.encoder.dropout(x + self.vit.encoder.pos_embedding)
        token_sizes: torch.Tensor | None = torch.ones(
            n, x.shape[1] - 1, 1, device=x.device, dtype=x.dtype
        )
        feats: list[torch.Tensor] = []
        for i, block in enumerate(self.vit.encoder.layers):
            if i < self.shallow_layers:
                x = x.clone()
                x[:, 0, :] = x[:, 0, :] + self.cls_biases[i]
            y = block.ln_1(x)
            y, metric = self_attention_with_tome_metric(block.self_attention, y, token_sizes)
            x = x + block.dropout(y)
            x, token_sizes = merge_tokens_tome(x, token_sizes, self.r, metric=metric)
            y = block.ln_2(x)
            y = block.mlp(y)
            x = x + y
            if return_features:
                feats.append(x)
        x = self.vit.encoder.ln(x)
        logits = self.vit.heads(x[:, 0])
        return logits, feats


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    p = logits.softmax(dim=-1)
    return -(p * (p.clamp_min(1e-8).log())).sum(dim=-1).mean()


def stats_from_features(features: Iterable[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
    out = []
    for feat in features:
        flat = feat.reshape(-1, feat.shape[-1])
        out.append({"mean": flat.mean(dim=0).detach(), "std": flat.std(dim=0).detach()})
    return out


def stats_loss(features: list[torch.Tensor], source_stats: list[dict[str, torch.Tensor]]) -> torch.Tensor:
    loss = torch.zeros((), device=features[0].device)
    for feat, src in zip(features, source_stats):
        flat = feat.reshape(-1, feat.shape[-1])
        mean = flat.mean(dim=0)
        std = flat.std(dim=0)
        loss = loss + (mean - src["mean"].to(feat.device)).pow(2).mean()
        loss = loss + (std - src["std"].to(feat.device)).pow(2).mean()
    return loss


def configure_trainable(model: NaviaViT, method: str) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[nn.Parameter] = []
    if method in {"tent", "navia", "navia_embed", "navia_shallow"}:
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                module.weight.requires_grad_(True)
                module.bias.requires_grad_(True)
                params.extend([module.weight, module.bias])
    if method in {"navia", "navia_embed"}:
        model.cls_delta.requires_grad_(True)
        params.append(model.cls_delta)
    if method in {"navia", "navia_shallow"}:
        model.cls_biases.requires_grad_(True)
        params.append(model.cls_biases)
    return params


@torch.no_grad()
def collect_source_stats(model: NaviaViT, loader: DataLoader, device: torch.device, batches: int) -> list[dict[str, torch.Tensor]]:
    model.eval()
    sums: list[torch.Tensor] | None = None
    sqs: list[torch.Tensor] | None = None
    counts: list[int] | None = None
    for bi, (x, _, _) in enumerate(loader):
        if bi >= batches:
            break
        _, feats = model(x.to(device), return_features=True)
        if sums is None:
            sums = [torch.zeros(f.shape[-1], device=device) for f in feats]
            sqs = [torch.zeros(f.shape[-1], device=device) for f in feats]
            counts = [0 for _ in feats]
        for i, feat in enumerate(feats):
            flat = feat.reshape(-1, feat.shape[-1])
            sums[i] += flat.sum(dim=0)
            sqs[i] += (flat * flat).sum(dim=0)
            counts[i] += flat.shape[0]
    assert sums is not None and sqs is not None and counts is not None
    stats = []
    for s, q, c in zip(sums, sqs, counts):
        mean = s / c
        var = (q / c - mean * mean).clamp_min(1e-6)
        stats.append({"mean": mean.cpu(), "std": var.sqrt().cpu()})
    return stats


@dataclass
class RunConfig:
    method: str
    r: int
    shallow_layers: int
    batch_size: int
    lr: float
    cls_lr: float
    bias_lr: float
    lambda_stats: float


def make_optimizer(model: NaviaViT, cfg: RunConfig, params: list[nn.Parameter]) -> torch.optim.Optimizer | None:
    if not params:
        return None
    if cfg.method in {"navia", "navia_embed", "navia_shallow"}:
        ln_params = [p for p in params if p is not model.cls_delta and p is not model.cls_biases]
        groups = []
        if ln_params:
            groups.append({"params": ln_params, "lr": cfg.lr})
        if any(p is model.cls_delta for p in params):
            groups.append({"params": [model.cls_delta], "lr": cfg.cls_lr})
        if any(p is model.cls_biases for p in params):
            groups.append({"params": [model.cls_biases], "lr": cfg.bias_lr})
        return torch.optim.SGD(groups, momentum=0.0)
    return torch.optim.SGD(params, lr=cfg.lr, momentum=0.0)


def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compression_methods = {"tome", "navia", "navia_embed", "navia_shallow"}
    cfg = RunConfig(
        method=args.method,
        r=args.r if args.method in compression_methods else 0,
        shallow_layers=args.shallow_layers,
        batch_size=args.batch_size,
        lr=args.lr,
        cls_lr=args.cls_lr,
        bias_lr=args.bias_lr,
        lambda_stats=args.lambda_stats,
    )
    model = NaviaViT(args.weights, cfg.r, cfg.shallow_layers).to(device)
    source_ds = ImageNetStream(args.imagenet_root, args.class_index, "train", args.source_samples, args.seed, "none")
    target_ds = ImageNetStream(args.imagenet_root, args.class_index, "val", args.max_samples, args.seed + 1, args.corruption)
    source_loader = DataLoader(source_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.workers)
    target_loader = DataLoader(target_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.workers)
    source_stats = collect_source_stats(model, source_loader, device, args.source_batches)
    params = configure_trainable(model, cfg.method)
    optimizer = make_optimizer(model, cfg, params)
    model.train()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{args.method}_r{cfg.r}_{args.corruption}.jsonl"
    correct = 0
    total = 0
    with open(pred_path, "w", encoding="utf-8") as f:
        for x, y, paths in target_loader:
            x = x.to(device)
            y = y.to(device)
            logits, feats = model(x, return_features=True)
            pred = logits.argmax(dim=-1)
            probs = logits.softmax(dim=-1)
            for path, label, p, conf in zip(paths, y.cpu().tolist(), pred.cpu().tolist(), probs.max(dim=-1).values.detach().cpu().tolist()):
                f.write(json.dumps({"path": path, "label": label, "prediction": int(p), "confidence": float(conf)}) + "\n")
            correct += (pred == y).sum().item()
            total += y.numel()
            if optimizer is not None:
                loss = entropy_loss(logits) + cfg.lambda_stats * stats_loss(feats, source_stats)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    metadata = {
        "method": args.method,
        "r": cfg.r,
        "corruption": args.corruption,
        "accuracy": correct / max(total, 1),
        "samples": total,
        "token_keep_ratio": (197 - cfg.r * len(model.vit.encoder.layers)) / 197,
        "prediction_file": str(pred_path),
    }
    with open(output_dir / f"{args.method}_r{cfg.r}_{args.corruption}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["noadapt", "tome", "tent", "navia", "navia_embed", "navia_shallow"],
        required=True,
    )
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
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

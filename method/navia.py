#!/usr/bin/env python3
"""NAVIA: Neutralizing token Aggregation via Information Augmentation.

Implements the paper's efficient test-time adaptation method on the timm
``vit_base_patch16_224`` (augreg2, ImageNet-21k -> 1k) backbone:

* ToMe token merging (bipartite soft matching on attention keys, protected
  [CLS], size-weighted merging, proportional attention), merging ``r`` tokens
  in every block (r = 4 / 8 at the two operating points).
* Online TTA in the FOA-BP framework the paper follows: one forward pass per
  batch, the prediction is returned before back-propagation, then one SGD step
  (momentum 0.9) on
      L = mean entropy + lambda * (MSE(std_l) + MSE(mean_l))   (Eq. 7)
  where the statistics are those of each block's [CLS] feature against 64
  unlabeled source images (lambda = 30; 20 on ImageNet-R as in FOA).
* Trainable parameters: all LayerNorm affine parameters (lr 5e-3), the [CLS]
  embedding augmentation delta (Eq. 2) and [CLS] biases delta_l in the first
  L_bgt blocks (Eq. 5-6). L_bgt and the two augmentation learning rates are
  chosen per dataset from the paper's grid by the lowest Eq. 7 loss on a small
  set of unlabeled target images (``method/select_hparams.py`` writes
  ``method/hparams_selected.json``).

Interface (see briefing/evaluation.md): ``build_adapter(ctx, **kwargs)`` returns
an object with ``predict(uint8 images) -> logits`` and ``update()``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

EMBED_DIM = 768
DEPTH = 12
HEADS = 12
NUM_CLASSES = 1000
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
MERGE_RATE = {"r4": 4, "r8": 8}
HPARAM_FILE = Path(__file__).with_name("hparams_selected.json")
DEFAULT_HPARAMS = {"shallow_layers": 6, "cls_lr": 1e-3, "bias_lr": 1e-2}
# The paper's selection grid (Sec. 4.3 / supplementary hyper-parameter analysis).
GRID_SHALLOW = (4, 5, 6)
GRID_CLS_LR = (8e-4, 1e-3, 3e-3)
GRID_BIAS_LR = (1e-2, 5e-2)


# --------------------------------------------------------------------------- ViT + ToMe
class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(EMBED_DIM, EMBED_DIM * 3)
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.scale = (EMBED_DIM // HEADS) ** -0.5

    def forward(self, x, size):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(x), k.mean(1)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(EMBED_DIM, EMBED_DIM * 4)
        self.fc2 = nn.Linear(EMBED_DIM * 4, EMBED_DIM)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def bipartite_soft_matching(metric: torch.Tensor, r: int):
    t = metric.shape[1]
    r = min(r, (t - 1) // 2)
    if r <= 0:
        return None
    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)
        scores[..., 0, :] = -math.inf  # protect [CLS]
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
        unm_idx = edge_idx[..., r:, :].sort(dim=1)[0]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x):
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce="sum")
        return torch.cat([unm, dst], dim=1)

    return merge


def merge_wavg(merge, x, size):
    if size is None:
        size = torch.ones_like(x[..., 0, None])
    x = merge(x * size)
    size = merge(size)
    return x / size, size


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.mlp = Mlp()

    def forward(self, x, size, r: int):
        y, metric = self.attn(self.norm1(x), size)
        x = x + y
        if r > 0:
            merge = bipartite_soft_matching(metric, r)
            if merge is not None:
                x, size = merge_wavg(merge, x, size)
        x = x + self.mlp(self.norm2(x))
        return x, size


class NaviaViT(nn.Module):
    """timm vit_base_patch16_224 with NAVIA's [CLS] augmentation hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, EMBED_DIM, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, EMBED_DIM))
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.head = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, x, r: int, cls_delta=None, cls_biases=None, collect: bool = False):
        b = x.shape[0]
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        if cls_delta is not None:  # [CLS] embedding augmentation (Eq. 2)
            cls = cls + cls_delta
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        size = None
        feats = []
        for i, blk in enumerate(self.blocks):
            if cls_biases is not None and i < cls_biases.shape[0]:  # shallow [CLS] biases (Eq. 5-6)
                x = torch.cat([x[:, :1] + cls_biases[i], x[:, 1:]], dim=1)
            if collect and i > 0:  # FOA-style per-layer [CLS] feature, as seen by the next block
                feats.append(blk.norm1(x[:, 0]))
            x, size = blk(x, size, r)
        x = self.norm(x)
        if collect:
            feats.append(x[:, 0])
        logits = self.head(x[:, 0])
        return logits, (torch.cat(feats, dim=1) if collect else None), x[:, 0]


_STATE_CACHE: dict[str, dict] = {}


def load_backbone(weights_path: str) -> NaviaViT:
    if weights_path not in _STATE_CACHE:
        _STATE_CACHE[weights_path] = torch.load(weights_path, map_location="cpu")
    model = NaviaViT()
    model.load_state_dict(_STATE_CACHE[weights_path], strict=True)
    return model


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def selected_hparams(dataset: str) -> dict:
    hp = dict(DEFAULT_HPARAMS)
    if HPARAM_FILE.is_file():
        table = json.loads(HPARAM_FILE.read_text())
        hp.update(table.get(dataset, {}).get("selected", {}))
    return hp


# --------------------------------------------------------------------------- adapter
VARIANTS = {
    # name: (tune LayerNorm, [CLS] embedding delta, shallow [CLS] biases)
    "navia": (True, True, True),
    "embed_only": (True, True, False),
    "shallow_only": (True, False, True),
    "ln_only": (True, False, False),
    "noadapt": (False, False, False),
}


class NaviaAdapter:
    def __init__(self, ctx: dict, variant: str = "navia", r: int | None = None, lr: float = 5e-3,
                 momentum: float = 0.9, shallow_layers: int | None = None, cls_lr: float | None = None,
                 bias_lr: float | None = None, lam: float | None = None, lr_scale: float = 1.0) -> None:
        self.device = torch.device(ctx.get("device", "cuda"))
        self.r = MERGE_RATE[ctx["operating_point"]] if r is None else int(r)
        subset = ctx.get("class_subset")
        self.subset = torch.tensor(subset, device=self.device) if subset is not None else None
        self.lam = lam if lam is not None else (20.0 if ctx.get("dataset") == "imagenet_r" else 30.0)
        hp = selected_hparams(ctx.get("dataset", "imagenet_c"))
        self.shallow_layers = int(shallow_layers if shallow_layers is not None else hp["shallow_layers"])
        cls_lr = float(cls_lr if cls_lr is not None else hp["cls_lr"])
        bias_lr = float(bias_lr if bias_lr is not None else hp["bias_lr"])
        tune_ln, use_delta, use_bias = VARIANTS[variant]
        self.adapt = tune_ln or use_delta or use_bias

        self.model = load_backbone(ctx["weights_path"]).to(self.device)
        self.model.requires_grad_(False)
        self.model.eval()
        self.cls_delta = nn.Parameter(torch.zeros(1, 1, EMBED_DIM, device=self.device)) if use_delta else None
        self.cls_biases = (nn.Parameter(torch.zeros(self.shallow_layers, 1, EMBED_DIM, device=self.device))
                           if use_bias else None)
        self._pending = None
        self.last_loss = None
        if not self.adapt:
            return
        groups = []
        if tune_ln:
            ln = []
            for m in self.model.modules():
                if isinstance(m, nn.LayerNorm):
                    m.requires_grad_(True)
                    ln += [m.weight, m.bias]
            groups.append({"params": ln, "lr": lr * lr_scale})
        if use_delta:
            groups.append({"params": [self.cls_delta], "lr": cls_lr * lr_scale})
        if use_bias:
            groups.append({"params": [self.cls_biases], "lr": bias_lr * lr_scale})
        self.optimizer = torch.optim.SGD(groups, lr=lr * lr_scale, momentum=momentum)
        with torch.no_grad():  # source statistics from 64 unlabeled source images (same merged forward)
            _, feats, _ = self.model(self._prep(ctx["source_images"]), self.r, collect=True)
            self.src_std, self.src_mean = torch.std_mean(feats, dim=0)

    def _prep(self, images: torch.Tensor) -> torch.Tensor:
        x = images.to(self.device, non_blocking=True).float().div_(255.0)
        return (x - PIXEL_MEAN) / PIXEL_STD

    def forward(self, images: torch.Tensor, collect: bool):
        return self.model(self._prep(images), self.r, self.cls_delta, self.cls_biases, collect=collect)

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        if not self.adapt:
            with torch.no_grad():
                logits, _, _ = self.forward(images, collect=False)
            return logits
        with torch.enable_grad():
            logits, feats, cls = self.forward(images, collect=True)
        self._pending = (logits, feats, cls)
        return logits.detach()

    def loss(self, logits: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        out = logits if self.subset is None else logits[:, self.subset]
        std, mean = torch.std_mean(feats, dim=0)
        disc = F.mse_loss(std, self.src_std) + F.mse_loss(mean, self.src_mean)
        return softmax_entropy(out).mean() + self.lam * disc

    def update(self) -> None:
        if not self.adapt or self._pending is None:
            return
        logits, feats, _ = self._pending
        self._pending = None
        loss = self.loss(logits, feats)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.last_loss = float(loss.detach())


def build_adapter(ctx: dict, **kwargs) -> NaviaAdapter:
    return NaviaAdapter(ctx, **kwargs)

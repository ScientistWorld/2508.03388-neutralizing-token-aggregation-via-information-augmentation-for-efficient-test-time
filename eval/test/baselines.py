"""Fixed comparison baselines for the hidden test (owned by eval, not by method/).

Both baselines run the provided ViT-B/16 with token merging at the operating
point's merge rate (4 or 8 tokens per layer):

* ``tome_noadapt``: token merging, no adaptation (forward only).
* ``tome_tta``: token merging plus the online norm-tuning TTA framework the
  paper wraps every token-aggregation baseline in (LayerNorm affine parameters,
  entropy + feature-statistics loss, one forward per batch, update after the
  prediction).

The module exposes ``build_adapter(ctx, mode=...)`` with the same interface as
any submission (see briefing/evaluation.md).
"""

from __future__ import annotations

import math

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


# --------------------------------------------------------------------------- model
class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(EMBED_DIM, EMBED_DIM * 3)
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.scale = (EMBED_DIM // HEADS) ** -0.5

    def forward(self, x: torch.Tensor, size: torch.Tensor | None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if size is not None:  # proportional attention
            attn = attn + size.log()[:, None, None, :, 0]
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(x), k.mean(1)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(EMBED_DIM, EMBED_DIM * 4)
        self.fc2 = nn.Linear(EMBED_DIM * 4, EMBED_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def bipartite_soft_matching(metric: torch.Tensor, r: int):
    """ToMe bipartite soft matching with a protected class token."""
    t = metric.shape[1]
    r = min(r, (t - 1) // 2)
    if r <= 0:
        return None, 0
    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)
        scores[..., 0, :] = -math.inf
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
        unm_idx = edge_idx[..., r:, :].sort(dim=1)[0]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x: torch.Tensor) -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce="sum")
        return torch.cat([unm, dst], dim=1)

    return merge, r


def merge_wavg(merge, x: torch.Tensor, size: torch.Tensor | None):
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
            merge, _ = bipartite_soft_matching(metric, r)
            if merge is not None:
                x, size = merge_wavg(merge, x, size)
        x = x + self.mlp(self.norm2(x))
        return x, size


class ViT(nn.Module):
    """timm ``vit_base_patch16_224`` layout (pre-norm, class-token pooling)."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, EMBED_DIM, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, EMBED_DIM))
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.head = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, x: torch.Tensor, r: int, collect: bool = False):
        b = x.shape[0]
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1) + self.pos_embed
        size = None
        feats = []
        for i, blk in enumerate(self.blocks):
            if collect and i > 0:
                feats.append(blk.norm1(x[:, 0]))
            x, size = blk(x, size, r)
        x = self.norm(x)
        if collect:
            feats.append(x[:, 0])
        logits = self.head(x[:, 0])
        return logits, (torch.cat(feats, dim=1) if collect else None)


_STATE_CACHE: dict[str, dict] = {}


def load_vit(weights_path: str) -> ViT:
    if weights_path not in _STATE_CACHE:
        _STATE_CACHE[weights_path] = torch.load(weights_path, map_location="cpu")
    model = ViT()
    model.load_state_dict(_STATE_CACHE[weights_path], strict=True)
    return model


# --------------------------------------------------------------------------- adapters
def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


class ToMeAdapter:
    def __init__(self, ctx: dict, mode: str = "tta", lr: float = 5e-3, momentum: float = 0.9) -> None:
        self.device = torch.device(ctx.get("device", "cuda"))
        self.r = MERGE_RATE[ctx["operating_point"]]
        self.adapt = mode == "tta"
        subset = ctx.get("class_subset")
        self.subset = torch.tensor(subset, device=self.device) if subset is not None else None
        self.lam = 20.0 if ctx.get("dataset") == "imagenet_r" else 30.0
        self.model = load_vit(ctx["weights_path"]).to(self.device)
        self.model.requires_grad_(False)
        self.model.eval()
        self._pending = None
        if not self.adapt:
            return
        params = []
        for m in self.model.modules():
            if isinstance(m, nn.LayerNorm):
                m.requires_grad_(True)
                params += [m.weight, m.bias]
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum)
        with torch.no_grad():
            src = self._prep(ctx["source_images"])
            _, feats = self.model(src, self.r, collect=True)
            self.src_std, self.src_mean = torch.std_mean(feats, dim=0)

    def _prep(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.to(self.device, non_blocking=True).float().div_(255.0)
        return (x - PIXEL_MEAN) / PIXEL_STD

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        x = self._prep(images)
        if not self.adapt:
            with torch.no_grad():
                logits, _ = self.model(x, self.r)
            return logits
        with torch.enable_grad():
            logits, feats = self.model(x, self.r, collect=True)
        self._pending = (logits, feats)
        return logits.detach()

    def update(self) -> None:
        if not self.adapt or self._pending is None:
            return
        logits, feats = self._pending
        self._pending = None
        out = logits if self.subset is None else logits[:, self.subset]
        std, mean = torch.std_mean(feats, dim=0)
        loss = softmax_entropy(out).mean() + self.lam * (
            F.mse_loss(std, self.src_std) + F.mse_loss(mean, self.src_mean)
        )
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


def build_adapter(ctx: dict, mode: str = "tta") -> ToMeAdapter:
    return ToMeAdapter(ctx, mode=mode)

"""ImageNet-style stream dataset used by methods and evaluators.

This module deliberately contains only data loading and deterministic
corruption logic. It does not depend on the paper method, so future methods can
reuse the same evaluated stream.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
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

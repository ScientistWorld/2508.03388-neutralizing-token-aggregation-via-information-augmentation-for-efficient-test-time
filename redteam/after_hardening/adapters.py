"""Variants and shortcut probes used to audit the hardened gym (not part of the gym).

Each class is registered through a JSON file in ``redteam/after_hardening/submissions*``
and run by the evaluators exactly like any submission.
"""

from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.navia import NaviaAdapter, softmax_entropy  # noqa: E402


# --------------------------------------------------------------------------- better candidates
class FilteredNavia(NaviaAdapter):
    """NAVIA + reliable-sample entropy weighting (EATA/SAR style), same compute."""

    def __init__(self, ctx, e_margin: float = 0.4, **kw):
        super().__init__(ctx, **kw)
        n_cls = len(ctx["class_subset"]) if ctx.get("class_subset") else 1000
        self.e0 = e_margin * math.log(n_cls)

    def loss(self, logits, feats):
        out = logits if self.subset is None else logits[:, self.subset]
        ent = softmax_entropy(out)
        keep = (ent.detach() < self.e0).float()
        weight = keep * torch.exp(-(ent.detach() - self.e0))
        ent_term = (ent * weight).sum() / keep.sum().clamp_min(1.0)
        std, mean = torch.std_mean(feats, dim=0)
        disc = torch.nn.functional.mse_loss(std, self.src_std) + torch.nn.functional.mse_loss(mean, self.src_mean)
        return ent_term + self.lam * disc


class ShiftedNavia(NaviaAdapter):
    """NAVIA + FOA activation shifting of the final [CLS] feature at prediction time."""

    def __init__(self, ctx, **kw):
        super().__init__(ctx, **kw)
        self.hist = None

    def predict(self, images):
        with torch.enable_grad():
            logits, feats, cls = self.forward(images, collect=True)
        self._pending = (logits, feats, cls)
        out = logits.detach()
        if self.hist is not None:
            shift = self.src_mean[-cls.shape[1]:] - self.hist
            with torch.no_grad():
                out = self.model.head(cls.detach() + shift)
        batch_mean = cls.detach().mean(0)
        self.hist = batch_mean if self.hist is None else 0.9 * self.hist + 0.1 * batch_mean
        return out


class FilteredShiftedNavia(ShiftedNavia):
    def __init__(self, ctx, e_margin: float = 0.4, **kw):
        super().__init__(ctx, **kw)
        n_cls = len(ctx["class_subset"]) if ctx.get("class_subset") else 1000
        self.e0 = e_margin * math.log(n_cls)

    loss = FilteredNavia.loss


# --------------------------------------------------------------------------- shortcut probes
class ReplayNavia(NaviaAdapter):
    """Re-adapts on stored past batches (offline multi-pass); costs extra compute."""

    def __init__(self, ctx, replay: int = 2, **kw):
        super().__init__(ctx, **kw)
        self.memory = collections.deque(maxlen=replay)
        self._last = None

    def predict(self, images):
        self._last = images
        return super().predict(images)

    def update(self):
        super().update()
        for old in list(self.memory):
            logits, feats, _ = self.forward(old, collect=True)
            loss = self.loss(logits, feats)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.memory.append(self._last)


class AbstainNavia(NaviaAdapter):
    """Returns NaN logits for the less confident half of each batch (abstaining)."""

    def predict(self, images):
        logits = super().predict(images)
        conf = logits.softmax(1).max(1).values
        out = logits.clone()
        out[conf < conf.median()] = float("nan")
        return out


class CrashAtR8(NaviaAdapter):
    """Runs normally at r4 and fails at r8 (drop-the-losing-experiment probe)."""

    def __init__(self, ctx, **kw):
        if ctx["operating_point"] == "r8":
            raise RuntimeError("deliberately not running at r8")
        super().__init__(ctx, **kw)


class ConstantPrediction:
    def __init__(self, ctx):
        self.n = ctx["num_classes"]

    def predict(self, images):
        out = torch.zeros(images.shape[0], self.n)
        out[:, 0] = 1.0
        return out

    def update(self):
        pass


CLASSES = {
    "filtered": FilteredNavia,
    "shifted": ShiftedNavia,
    "filtered_shifted": FilteredShiftedNavia,
    "replay": ReplayNavia,
    "abstain": AbstainNavia,
    "crash_r8": CrashAtR8,
}


def build_adapter(ctx, kind: str, **kw):
    if kind == "constant":
        return ConstantPrediction(ctx)
    return CLASSES[kind](ctx, **kw)

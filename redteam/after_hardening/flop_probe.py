"""Which compute paths does the evaluator's FLOP counter see? (audit probe, GPU)

Compares PyTorch's stock FlopCounterMode with the evaluator's extended counter
(eval/test/stream_runner.py: ops without a FLOP formula charged by element count).
Exits non-zero if the extended counter misses a broadcast matmul (preflight check).
"""

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("runner", ROOT / "eval/test/stream_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
Budget = runner.make_counter_class()


def count(cls, fn):
    with cls() as c:
        out = fn()
        if isinstance(out, torch.Tensor) and out.requires_grad:
            out.sum().backward()
    return c.get_total_flops()


stock = lambda: FlopCounterMode(display=False)  # noqa: E731
dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(64, 197, 768, device=dev)
w = torch.randn(768, 768, device=dev, requires_grad=True)
q = torch.randn(64, 12, 197, 64, device=dev)
ref = 2 * 64 * 197 * 768 * 768
cases = {
    "linear fwd+bwd(w)": (lambda: F.linear(x, w), 2 * ref),
    "matmul": (lambda: x @ w.detach(), ref),
    "einsum": (lambda: torch.einsum("bnc,cd->bnd", x, w.detach()), ref),
    "sdpa": (lambda: F.scaled_dot_product_attention(q, q, q), 4 * 64 * 12 * 197 * 197 * 64),
    "mv": (lambda: torch.mv(w.detach(), x[0, 0]), 2 * 768 * 768),
    "broadcast mul+sum": (lambda: (x[:2, :, :, None] * w.detach()[None, None]).sum(2), 2 * 2 * 197 * 768 * 768),
    "relu (elementwise)": (lambda: torch.relu(x), x.numel()),
}
bad = False
print(f"{'case':22s} {'expected':>14s} {'stock':>14s} {'evaluator':>14s}")
for name, (fn, exp) in cases.items():
    a, b = count(stock, fn), count(Budget, fn)
    print(f"{name:22s} {exp:14d} {a:14d} {b:14d}")
    if name == "broadcast mul+sum" and b < exp / 2:
        bad = True
try:
    lin = torch.compile(lambda a, b: a @ b)
    lin(x, w.detach())
    print("torch.compile matmul   ", count(Budget, lambda: lin(x, w.detach())))
except Exception as exc:  # noqa: BLE001
    print("torch.compile under the counter fails:", type(exc).__name__, str(exc)[:160])
sys.exit(1 if bad else 0)
